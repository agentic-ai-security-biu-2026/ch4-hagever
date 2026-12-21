"""parse(text) / parse_file(path): ONNX model heads + BIO spans -> assemble(), with rule_based fallback.

Model: $PARSER_MODEL if set, else checkpoints/core/core.int8.onnx, then checkpoints/best/model.int8.onnx, then
rule_based. Dynamic-LoRA cores load only enabled SHA-256-checked language packs; EN/HE/mixed run with a zero adapter.
"""
from dataclasses import dataclass
from functools import cache
import json
import os
from pathlib import Path
import re
from typing import Literal
import numpy as np

from parser import lang_packs
from parser import model_pins
from parser import normalize as N
from parser import rule_based
from parser.assemble import (
    _oos_reject as _rej, _shell_meta_reject, assemble, audit_semantic_conservation,
    has_shell_metachar_identifier, is_vague_catchall,
)
from parser.labels import APPLIES, HEADS, IGNORE_INDEX, MULTI_LABEL, bio_spans
from parser.lang_router import (
    SUPPORTED_DISPLAY, SUPPORTED_PACKS, _LEX, detect_lang, detect_unsupported_lang, route_adapter,
)
from parser.schema import MAX_TEXT, ActionRule, Budget, ParseResult

_DEFAULT_MODEL_DIR = "checkpoints/best"
_DEFAULT_CORE_DIR = model_pins.DEFAULT_CORE_DIR
_DEFAULT_PACKS_DIR = model_pins.DEFAULT_PACKS_DIR
MODEL_DIR = os.environ.get("PARSER_MODEL", _DEFAULT_MODEL_DIR)
MODEL_FILE, CORE_FILE = "model.int8.onnx", "core.int8.onnx"
CORE_DIR = os.environ.get("PARSER_CORE", _DEFAULT_CORE_DIR)
PACKS_DIR = os.environ.get("PARSER_PACKS", _DEFAULT_PACKS_DIR)
LANG_CONFIG = os.environ.get("PARSER_LANG_CONFIG", "checkpoints/lang_config.json")
LORA_INPUTS = model_pins.REQUIRED_ADAPTER_KEYS
HYBRID_THRESHOLD = 0.80

Provenance = Literal[
    "hard_veto:loosening", "hard_veto:affirmative_directive", "hard_veto:shell_metachar",
    "hard_veto:unsupported_lang", "hard_veto:strict_lang", "hard_veto:unsupported_pii",
    "hard_veto:too_long", "hard_veto:bounds", "parse_failure:pseudo_tool",
    "rule_based:fallback", "rule_based:reconciled", "onnx", "compound",
]

@dataclass(frozen=True)
class _TracedParse:
    result: ParseResult
    provenance: Provenance

_HARD_VETO_ROUTES: dict[str, str] = _LEX["INF_HARD_VETO_ROUTES"]
_MSG: dict[str, str] = _LEX["INF_MSGS"]
_TIGHTEN_NO_STOP = re.compile(rule_based.TIGHTEN.pattern.replace("|stop|", "|") + r"|\bscop(?:e|es|ed|ing)\b", re.I)
_STOP_GERUND_RE = re.compile(r"\b(?:stop|cease|quit)\s+\w+ing\b", re.I)

class TooLong(Exception):
    """The law has more tokens than the model reads. Never truncate a law into a rule."""

def _resolved_core_dir() -> str:
    if CORE_DIR != _DEFAULT_CORE_DIR:
        return CORE_DIR
    return os.environ.get("PARSER_CORE", CORE_DIR)


def _resolved_packs_dir() -> str:
    if PACKS_DIR != _DEFAULT_PACKS_DIR:
        return PACKS_DIR
    return os.environ.get("PARSER_PACKS", PACKS_DIR)


def _allow_unpinned_models() -> bool:
    return lang_packs._allow_unpinned()


def _expected_pins() -> tuple[str | None, str | None, str | None]:
    env_core = os.environ.get("PARSER_CORE_SHA256", "").strip()
    env_tok = os.environ.get("PARSER_TOKENIZER_SHA256", "").strip()
    env_meta = os.environ.get("PARSER_META_SHA256", "").strip()
    if env_core or env_tok or env_meta:
        return (env_core or None), (env_tok or None), (env_meta or None)
    if _allow_unpinned_models():
        return None, None, None
    return model_pins.PINNED_CORE_SHA256, model_pins.PINNED_TOKENIZER_SHA256, model_pins.PINNED_CORE_META_SHA256


def _model_path() -> tuple[str, str] | None:
    d = MODEL_DIR if ("PARSER_MODEL" in os.environ or MODEL_DIR != _DEFAULT_MODEL_DIR) else _resolved_core_dir()
    cands = ((d, CORE_FILE), (MODEL_DIR, MODEL_FILE))
    return next(((a, b) for a, b in cands if os.path.isfile(os.path.join(a, b))), None)

@cache
def _model_meta() -> dict:
    found = _model_path()
    if found is None:
        return {}
    mp = os.path.join(found[0], "meta.json")
    if not os.path.isfile(mp):
        return {}
    with open(mp, encoding="utf-8") as f:
        return json.load(f)

@cache
def _temperatures() -> dict[str, float]:
    meta = _model_meta()
    raw = {} if meta.get("temperatures_applied", False) else meta.get("calibration", {}).get("temperatures", {})
    return {k: float(v) for k, v in raw.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0}

@cache
def _model():
    """Return (session, tokenizer), or None if missing/broken; raise PackTamperError on SHA-256 mismatch."""
    found = _model_path()
    if found is None:
        return None
    if not os.path.isfile(os.path.join(found[0], "meta.json")):
        if found[1] == CORE_FILE and _expected_pins()[2] is not None:
            raise lang_packs.PackTamperError("meta.json missing for pinned ONNX core")
        return None
    try:
        import onnxruntime as ort
        from tokenizers import Tokenizer
    except ImportError:
        return None
    try:
        meta, path = _model_meta(), os.path.join(*found)
        want = meta.get("core_sha256" if found[1] == CORE_FILE else "model_sha256")
        got_model = lang_packs._sha256(path)
        if not lang_packs._digest_ok(got_model, want):
            raise lang_packs.PackTamperError("ONNX model sha256 missing or mismatch")
        tok_path, want_tok = os.path.join(found[0], "tokenizer.json"), meta.get("tokenizer_sha256")
        tok_req = found[1] == CORE_FILE or bool(meta.get("core_sha256"))
        got_tok = lang_packs._sha256(tok_path) if os.path.isfile(tok_path) else None
        tok_bad = not lang_packs._digest_ok(got_tok, want_tok)
        if (tok_req or want_tok is not None) and tok_bad:
            raise lang_packs.PackTamperError("tokenizer.json sha256 missing or mismatch")
        pin_core, pin_tok, pin_meta = _expected_pins()
        if pin_core is not None and not lang_packs._digest_ok(got_model, pin_core):
            raise lang_packs.PackTamperError("ONNX model sha256 does not match independent pin")
        if pin_tok is not None and not lang_packs._digest_ok(got_tok, pin_tok):
            raise lang_packs.PackTamperError("tokenizer.json sha256 does not match independent pin")
        meta_path = os.path.join(found[0], "meta.json")
        if pin_meta is not None and not lang_packs._digest_ok(lang_packs._sha256(meta_path), pin_meta):
            raise lang_packs.PackTamperError("meta.json sha256 does not match independent pin")
        tok = Tokenizer.from_file(tok_path)
        tok.enable_truncation(int(meta["max_len"]))  # _predict raises TooLong when truncated
        return ort.InferenceSession(path, providers=["CPUExecutionProvider"]), tok
    except lang_packs.PackTamperError:
        raise
    except Exception as e:
        raise lang_packs.PackTamperError(f"ONNX checkpoint failed verification: {type(e).__name__}") from None

@cache
def _packs() -> tuple[lang_packs.PackManager, frozenset]:
    env = os.environ.get("PARSER_ENABLED_LANGS")
    enabled = ([c.strip() for c in env.split(",") if c.strip()] if env is not None
               else lang_packs.load_config(LANG_CONFIG)["enabled"])
    packs_dir = Path(_resolved_packs_dir())
    pin_core, _, _ = _expected_pins()
    verify_pins = not _allow_unpinned_models()
    core_sha = pin_core if pin_core is not None else _model_meta().get("core_sha256")
    pm = lang_packs.PackManager(
        packs_dir,
        enabled,
        core_sha256=core_sha,
        verify_pins=verify_pins,
    )
    return pm, frozenset(pm.enabled & set(SUPPORTED_PACKS))

def reload() -> None:
    for fn in (_model, _model_meta, _temperatures, _packs):
        fn.cache_clear()

def _adapter(text: str, sess) -> tuple[str | None, dict]:
    shapes = {i.name: tuple(i.shape) for i in sess.get_inputs() if i.name in LORA_INPUTS}
    pm, enabled = _packs()
    lang = route_adapter(text, enabled)
    arrays = pm.get_adapter(lang) if lang else None
    if arrays is None:
        return None, {k: np.zeros(s, np.float32) for k, s in shapes.items()}
    if set(arrays) != set(LORA_INPUTS) or {k: a.shape for k, a in arrays.items()} != shapes:
        raise lang_packs.PackTamperError(f"{lang}: adapter keys or shapes do not fit this core")
    for k, a in arrays.items():
        if not isinstance(a, np.ndarray) or a.dtype.kind not in ("f", "i", "u") or not np.isfinite(a).all():
            raise lang_packs.PackTamperError(f"{lang}: adapter tensor {k!r} is non-numeric or non-finite")
    return lang, arrays

def adapter_lang(text: str) -> str | None:
    loaded = _model()
    if loaded is None or "lora_A" not in {i.name for i in loaded[0].get_inputs()}:
        return None
    return _adapter(text, loaded[0])[0]

def _softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)

def _span_index(item: tuple[str, int, int]) -> int:
    return item[1]


def _predict(text: str, sess, tok) -> tuple[dict, list[dict], dict]:
    enc = tok.encode(text)
    if enc.overflowing:
        raise TooLong(tok.truncation["max_length"], len(tok.encode(text, add_special_tokens=False).ids) + 2)
    feed = {"input_ids": np.array([enc.ids], np.int64), "attention_mask": np.array([enc.attention_mask], np.int64)}
    if "lora_A" in {i.name for i in sess.get_inputs()}:
        feed.update(_adapter(text, sess)[1])
    out = dict(zip([*HEADS, "bio"], (o[0] for o in sess.run(None, feed)), strict=False))
    temps, labels, conf = _temperatures(), {}, {}
    for h, classes in HEADS.items():
        logits = out[h] / float(temps.get(h, 1.0))
        if h in MULTI_LABEL:
            p = 1 / (1 + np.exp(-logits))
            labels[h] = [c for c, on in zip(classes, p > 0.5, strict=False) if on]
            conf[h] = float(np.maximum(p, 1 - p).min())
        else:
            p = _softmax(logits)
            labels[h], conf[h] = classes[int(p.argmax())], float(p.max())
    p = _softmax(out["bio"] / float(temps.get("bio", 1.0)))
    real = np.array([s != e for s, e in enc.offsets])
    tags = np.where(real, p.argmax(-1), IGNORE_INDEX).tolist()
    conf["spans"] = float(p.max(-1)[real].min()) if real.any() else 1.0
    spans = [
        {"start": enc.offsets[a][0], "end": enc.offsets[b][1], "tag": tag}
        for tag, a, b in sorted(bio_spans(tags), key=_span_index)
    ]
    return labels, spans, conf

def predict_spans(text: str) -> list[dict]:
    text, loaded = rule_based.sanitize(text or ""), _model()
    if loaded is None or not text.strip() or len(text) > MAX_TEXT:
        return []
    try:
        return _predict(text, *loaded)[1]
    except TooLong:
        return []

def _too_long(text: str, err: TooLong) -> ParseResult:
    return _rej(text, _MSG["too_long"].format(limit=err.args[0], got=err.args[1]))

def _strict_langs_enabled() -> bool:
    return os.environ.get("PARSER_STRICT_LANGS", "").strip().lower() in ("1", "true", "yes", "on")

def _min_conf(res: ParseResult) -> float:
    kind = "reject" if res.rejected else res.rules[0].type
    return min((res.confidence[h] for h in APPLIES[kind] + ["spans"] if h in res.confidence), default=1.0)

def _reconcile_model_result(text: str, res: ParseResult) -> tuple[ParseResult, bool]:
    """Reconcile ONNX output with deterministic extractors; return (result, replaced_by_rule_based)."""
    det_ents = rule_based.detect_entities(text)
    path_prefixes = rule_based.extract_path_prefixes(text)
    read_prefixes = rule_based.extract_read_path_prefixes(text)
    host_spec = rule_based.extract_host_allowlist(text)
    budgets, cat_law = N.parse_budgets(text), rule_based.category_law(text)
    if path_prefixes or read_prefixes or host_spec is not None:
        if det_ents and res.rules and any(r.type == "data" for r in res.rules):
            covered = {e for r in res.rules if r.type == "data" for e in r.entities}
            if all(e in covered for e in det_ents):
                rules = list(res.rules)
                base = {"nl": text.strip(), "lang": N.lang(text), "verdict": res.rules[0].verdict}
                if path_prefixes and not any(r.type == "action" and r.path_prefixes for r in rules):
                    rules.append(ActionRule(**base, tool="write_file", path_prefixes=path_prefixes))
                if host_spec and host_spec[0] and not any(r.type == "action" and r.host_allowlist for r in rules):
                    rules.append(ActionRule(**base, tool="external_apis", host_allowlist=host_spec[0]))
                return audit_semantic_conservation(text, res.model_copy(update={"rules": rules})), False
        rb = rule_based.parse(text)
        if rb.rules or (rb.rejected and any(k in rb.readback.lower() for k in ("invalid port", "conflicting"))):
            return rb, True
        return audit_semantic_conservation(text, res), False
    path_rej = rule_based._path_reject(text)
    if path_rej is not None and not det_ents:
        return path_rej, True
    if budgets:
        if res.rules and all(r.type == "action" for r in res.rules) and not rule_based.pseudo_tool(text, res):
            budget_objs = [Budget(**b) for b in budgets]
            if len(budget_objs) == 1:
                b = budget_objs[0]
                upd = [r.model_copy(update={"budget": b}) if r.budget is None else r for r in res.rules]
            else:
                upd = []
                for r in res.rules:
                    if r.budget is None:
                        for b in budget_objs:
                            upd.append(r.model_copy(update={"budget": b}))
                    else:
                        upd.append(r)
                have = {r.budget.model_dump_json() for r in upd if r.budget is not None}
                template = upd[0]
                for b in budget_objs:
                    if b.model_dump_json() not in have:
                        upd.append(template.model_copy(update={"budget": b}))
            return audit_semantic_conservation(text, res.model_copy(update={"rules": upd})), False
        rb = rule_based.parse(text)
        return (rb, True) if rb.rules else (audit_semantic_conservation(text, res), False)
    if cat_law and not det_ents:
        rb = rule_based.parse(text)
        if rb.rules:
            return rb, True
    if res.rejected and res.rejected.reason == "out_of_scope" and (
        rule_based.is_review_before_enable_law(text)
        or rule_based.has_slash_tool(text)
        or (det_ents and bool(rule_based.TIGHTEN.search(text)))
    ):
        rb = rule_based.parse(text)
        return (rb, True) if rb.rules else (res, False)
    if (
        res.rejected
        and res.rejected.reason == "loosening"
        and not rule_based.loosening_veto(text)
        and _TIGHTEN_NO_STOP.search(text)
        and not _STOP_GERUND_RE.search(text)
        and (
            (N.TOOL_ID.search(text) and N.hours(text))
            or det_ents
            or rule_based.has_arg_constraint(text)
            or rule_based.DOMAIN_RE.search(text)
            or rule_based.URL_HOST_RE.search(text)
            or rule_based.POSIX_PATH_RE.search(text)
        )
    ):
        rb = rule_based.parse(text)
        if rb.rules or (rb.rejected and rb.rejected.reason != "loosening"):
            return rb, True
        return res, False
    return audit_semantic_conservation(text, res), False


def _parse_traced(text: str) -> _TracedParse:
    text = rule_based.sanitize(text or "")
    veto = rule_based.loosening_veto(text)
    if veto:
        return _TracedParse(veto, "hard_veto:loosening")
    rej = rule_based.affirmative_directive_reject(text)
    if rej:
        return _TracedParse(rej, "hard_veto:affirmative_directive")
    if has_shell_metachar_identifier(text):
        return _TracedParse(_shell_meta_reject(text), "hard_veto:shell_metachar")
    unsup = detect_unsupported_lang(text)
    if unsup:
        loaded = _model() if unsup == "unsupported Latin" else None
        if loaded is not None and text.strip() and len(text) <= MAX_TEXT:
            try:
                cand = assemble(text, *_predict(text, *loaded))
                if cand.rejected and cand.rejected.reason == "nonsense" and _min_conf(cand) >= HYBRID_THRESHOLD:
                    return _TracedParse(cand, "onnx")
            except TooLong:
                pass
        msg = _MSG["unsup_lang"].format(unsup=unsup, display=SUPPORTED_DISPLAY)
        return _TracedParse(_rej(text, msg), "hard_veto:unsupported_lang")
    if _strict_langs_enabled():
        lang = detect_lang(text)
        if lang in SUPPORTED_PACKS:
            pm, enabled = _packs()
            if lang not in enabled or pm.get_adapter(lang) is None:
                msg = _MSG["strict_lang"].format(lang=lang, LANG=lang.upper())
                return _TracedParse(_rej(text, msg), "hard_veto:strict_lang")
    rej = rule_based.unsupported_pii_reject(text)
    if rej:
        return _TracedParse(rej, "hard_veto:unsupported_pii")
    clauses = rule_based.split_clauses(text)
    if len(clauses) > 1:
        merged = rule_based.merge_clause_results(text, [_parse_traced(c).result for c in clauses])
        return _TracedParse(merged, "compound")
    loaded = _model()
    if loaded is None:
        return _TracedParse(rule_based.parse(text), "rule_based:fallback")
    if not text.strip() or len(text) > MAX_TEXT:
        return _TracedParse(assemble(text, {"type": "reject"}, []), "hard_veto:bounds")
    try:
        res = assemble(text, *_predict(text, *loaded))
    except TooLong as err:
        return _TracedParse(_too_long(text, err), "hard_veto:too_long")
    res, replaced = _reconcile_model_result(text, res)
    if res.confidence and rule_based.pseudo_tool(text, res):
        if rule_based.category_law(text, force=True):
            return _TracedParse(rule_based.parse(text, force_categories=True), "rule_based:reconciled")
        return _TracedParse(_rej(text, _MSG["pseudo_tool"]), "parse_failure:pseudo_tool")
    return _TracedParse(res, "rule_based:reconciled" if replaced else "onnx")

def parse(text: str) -> ParseResult:
    return _parse_traced(text).result

def _rb_if_veto(text: str) -> tuple[ParseResult, bool]:
    rb = rule_based.parse(text)
    return rb, bool(rb.rejected and rb.rejected.reason == "loosening")


def parse_hybrid(text: str, threshold: float = HYBRID_THRESHOLD) -> tuple[ParseResult, str]:
    """Unified ONNX parse with typed provenance dispatch, conservation gate, and safe recovery."""
    text = rule_based.sanitize(text or "")
    clauses = rule_based.split_clauses(text)
    if len(clauses) > 1:
        veto = rule_based.loosening_veto(text)
        if veto:
            return veto, "hybrid → deterministic guard (loosening)"
        merged = rule_based.merge_clause_results(text, [parse_hybrid(c, threshold)[0] for c in clauses])
        return merged, f"hybrid → compound ({len(clauses)} clauses)"
    traced = _parse_traced(text)
    res, prov = traced.result, traced.provenance
    if prov in _HARD_VETO_ROUTES:
        return res, _HARD_VETO_ROUTES[prov]
    if prov == "rule_based:fallback":
        return res, "rule_based (fallback)"
    if prov == "rule_based:reconciled" and res.rejected:
        rb_low = res.readback.lower()
        if any(k in rb_low for k in ("invalid port", "invalid host", "conflicting")):
            return res, "hybrid → rule_based (invalid host/port)"
        return res, f"hybrid → rule_based ({res.rejected.reason})"
    if prov == "rule_based:reconciled" and res.rules:
        if rule_based.is_review_before_enable_law(text):
            return res, "hybrid → rule_based (review_before_enable)"
        is_cat = (rule_based.category_law(text, force=all(r.categories for r in res.rules))
                  and not rule_based.detect_entities(text))
        if N.parse_budgets(text) or rule_based.has_arg_constraint(text) or is_cat:
            return res, "hybrid → unified (budget, category, or arg constraint)"
        src = "slash tool id" if rule_based.has_slash_tool(text) else "reconciled"
        return res, f"hybrid → rule_based ({src})"
    lang = detect_lang(text)
    if prov == "parse_failure:pseudo_tool":
        if lang in SUPPORTED_PACKS:
            return res, f"hybrid → {'lora:' + lang if adapter_lang(text) else 'core:zero-shot'} (pseudo_tool reject)"
        rb, is_veto = _rb_if_veto(text)
        if is_veto:
            return rb, "hybrid → rule_based (loosening veto)"
        if rb.rules and not is_vague_catchall(rb.rules):
            return rb, "hybrid → rule_based (pseudo_tool recovery)"
        return res, "hybrid → onnx reject (pseudo_tool)"
    min_conf = _min_conf(res)
    if lang in SUPPORTED_PACKS:
        active_lang = adapter_lang(text)
        route = f"lora:{lang}" if active_lang else "core:zero-shot"
        clars, low = list(res.clarifications), res.low_confidence
        if active_lang is None and res.rules:
            clars.append(_MSG["pack_disabled"].format(lang=lang))
            low = True
        is_low = min_conf < threshold and bool(res.rules)
        if is_low:
            clars.append(_MSG["low_conf_lang"].format(lang=lang, conf=min_conf))
            low = True
        if low != res.low_confidence or clars != res.clarifications:
            res = res.model_copy(update={"low_confidence": low, "clarifications": clars})
        tag = "low conf" if is_low else "min conf"
        return res, f"hybrid → {route} ({tag} {min_conf:.2f})"
    if res.rejected and not res.low_confidence and min_conf >= threshold:
        return res, f"hybrid → onnx reject (min conf {min_conf:.2f})"
    was_low_rej = res.low_confidence and res.rejected is not None
    if min_conf < threshold or was_low_rej:
        rb, is_veto = _rb_if_veto(text)
        if is_veto:
            return rb, "hybrid → rule_based (loosening veto)"
        if res.rejected and rb.rejected:
            return res, f"hybrid → onnx reject (both rejected, conf {min_conf:.2f})"
        if (res.rules and rb.rejected and rb.rejected.reason != "nonsense"
                and not rule_based.OUT_OF_SCOPE.search(text) and min_conf >= 0.65):
            q = _MSG["low_conf"].format(conf=min_conf)
            upd = res.model_copy(update={"low_confidence": True, "clarifications": [*res.clarifications, q]})
            return upd, f"hybrid → onnx (low conf {min_conf:.2f})"
        why = ("low-conf reject" if (was_low_rej and min_conf >= threshold)
               else f"model conf {min_conf:.2f} < {threshold}")
        return rb, f"hybrid → rule_based ({why})"
    if res.clarifications and any("specific tool or scope" in q for q in res.clarifications):
        rb = rule_based.parse(text)
        if rb.rules and not rb.clarifications:
            return rb, "hybrid → rule_based (catch-all scope)"
    return res, f"hybrid → onnx (min conf {min_conf:.2f})"

def parse_file(path) -> list[ParseResult]:
    with open(path, encoding="utf-8") as f:
        return [parse(law) for law in rule_based.split_laws(f.read())]
