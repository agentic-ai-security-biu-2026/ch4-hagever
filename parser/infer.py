"""parse(text) / parse_file(path): ONNX model heads + BIO spans -> assemble(), with rule_based fallback.

Model: $PARSER_MODEL if set, else checkpoints/core/core.int8.onnx, then checkpoints/best/model.int8.onnx, then
rule_based. Dynamic-LoRA cores load only enabled SHA-256-checked language packs; EN/HE/mixed run with a zero adapter.
"""
from dataclasses import dataclass
from functools import cache
import json
import os
import re
from typing import Literal
import numpy as np

from parser import lang_packs, normalize as N, rule_based
from parser.assemble import _shell_meta_reject, assemble, audit_semantic_conservation, has_shell_metachar_identifier, is_vague_catchall
from parser.labels import APPLIES, HEADS, IGNORE_INDEX, MULTI_LABEL, bio_spans
from parser.lang_router import SUPPORTED_DISPLAY, SUPPORTED_PACKS, detect_lang, detect_unsupported_lang, route_adapter
from parser.schema import MAX_TEXT, ActionRule, Budget, ParseResult, Reject

_DEFAULT_MODEL_DIR = "checkpoints/best"
MODEL_DIR = os.environ.get("PARSER_MODEL", _DEFAULT_MODEL_DIR)
MODEL_FILE, CORE_FILE = "model.int8.onnx", "core.int8.onnx"
CORE_DIR = os.environ.get("PARSER_CORE", "checkpoints/core")
PACKS_DIR = os.environ.get("PARSER_PACKS", "checkpoints/packs")
LANG_CONFIG = os.environ.get("PARSER_LANG_CONFIG", "checkpoints/lang_config.json")
LORA_INPUTS = ("lora_A", "lora_B", "heads_delta", "bio_delta")
HYBRID_THRESHOLD = 0.80

Provenance = Literal[
    "hard_veto:loosening", "hard_veto:affirmative_directive", "hard_veto:shell_metachar", "hard_veto:unsupported_lang",
    "hard_veto:strict_lang", "hard_veto:unsupported_pii", "hard_veto:too_long",
    "hard_veto:bounds", "parse_failure:pseudo_tool", "rule_based:fallback",
    "rule_based:reconciled", "onnx", "compound",
]

@dataclass(frozen=True)
class _TracedParse:
    result: ParseResult
    provenance: Provenance

_HARD_VETO_ROUTES: dict[str, str] = {
    "hard_veto:loosening": "hybrid → deterministic guard (loosening)",
    "hard_veto:affirmative_directive": "hybrid → deterministic guard (affirmative_directive)",
    "hard_veto:shell_metachar": "hybrid → conservation gate (shell metacharacters)",
    "hard_veto:unsupported_lang": "hybrid → unsupported_lang",
    "hard_veto:strict_lang": "hybrid → strict_lang_refusal",
    "hard_veto:unsupported_pii": "hybrid → deterministic guard (out_of_scope)",
    "hard_veto:too_long": "hybrid → onnx (too_long)",
    "hard_veto:bounds": "hybrid → deterministic guard (reject)",
}
_TIGHTEN_NO_STOP = re.compile(rule_based.TIGHTEN.pattern.replace("|stop|", "|"), re.I)
_STOP_GERUND_RE = re.compile(r"\b(?:stop|cease|quit)\s+\w+ing\b", re.I)

class TooLong(Exception):
    """The law has more tokens than the model reads. Never truncate a law into a rule."""

def _model_path() -> tuple[str, str] | None:
    explicit = "PARSER_MODEL" in os.environ or MODEL_DIR != _DEFAULT_MODEL_DIR
    order = [(MODEL_DIR, CORE_FILE), (MODEL_DIR, MODEL_FILE)] if explicit else [(CORE_DIR, CORE_FILE), (MODEL_DIR, MODEL_FILE)]
    return next(((d, f) for d, f in order if os.path.isfile(os.path.join(d, f))), None)

@cache
def _model_meta() -> dict:
    found = _model_path()
    if found is None or not os.path.isfile(mp := os.path.join(found[0], "meta.json")):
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
    if found is None or not os.path.isfile(os.path.join(found[0], "meta.json")):
        return None
    try:
        import onnxruntime as ort
        from tokenizers import Tokenizer
    except ImportError:
        return None
    try:
        meta, path = _model_meta(), os.path.join(*found)
        want = meta.get("core_sha256" if found[1] == CORE_FILE else "model_sha256")
        if not isinstance(want, str) or not want.strip() or lang_packs._sha256(path) != want:
            raise lang_packs.PackTamperError("ONNX model sha256 missing or mismatch")
        tok_path, want_tok = os.path.join(found[0], "tokenizer.json"), meta.get("tokenizer_sha256")
        if want_tok and (not os.path.isfile(tok_path) or lang_packs._sha256(tok_path) != want_tok):
            raise lang_packs.PackTamperError("tokenizer.json sha256 mismatch")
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
    enabled = [c.strip() for c in env.split(",") if c.strip()] if env is not None else lang_packs.load_config(LANG_CONFIG)["enabled"]
    pm = lang_packs.PackManager(PACKS_DIR, enabled, core_sha256=_model_meta().get("core_sha256"))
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
    if {k: a.shape for k, a in arrays.items()} != shapes:
        raise lang_packs.PackTamperError(f"{lang}: adapter shapes do not fit this core")
    return lang, arrays

def adapter_lang(text: str) -> str | None:
    loaded = _model()
    if loaded is None or "lora_A" not in {i.name for i in loaded[0].get_inputs()}:
        return None
    return _adapter(text, loaded[0])[0]

def _softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)

def _predict(text: str, sess, tok) -> tuple[dict, list[dict], dict]:
    enc = tok.encode(text)
    if enc.overflowing:
        raise TooLong(tok.truncation["max_length"], len(tok.encode(text, add_special_tokens=False).ids) + 2)
    feed = {"input_ids": np.array([enc.ids], np.int64), "attention_mask": np.array([enc.attention_mask], np.int64)}
    if "lora_A" in {i.name for i in sess.get_inputs()}:
        feed.update(_adapter(text, sess)[1])
    out = dict(zip([*HEADS, "bio"], (o[0] for o in sess.run(None, feed))))
    temps, labels, conf = _temperatures(), {}, {}
    for h, classes in HEADS.items():
        logits = out[h] / float(temps.get(h, 1.0))
        if h in MULTI_LABEL:
            p = 1 / (1 + np.exp(-logits))
            labels[h] = [c for c, on in zip(classes, p > 0.5) if on]
            conf[h] = float(np.maximum(p, 1 - p).min())
        else:
            p = _softmax(logits)
            labels[h], conf[h] = classes[int(p.argmax())], float(p.max())
    p = _softmax(out["bio"] / float(temps.get("bio", 1.0)))
    real = np.array([s != e for s, e in enc.offsets])
    tags = np.where(real, p.argmax(-1), IGNORE_INDEX).tolist()
    conf["spans"] = float(p.max(-1)[real].min()) if real.any() else 1.0
    spans = [{"start": enc.offsets[a][0], "end": enc.offsets[b][1], "tag": tag}
             for tag, a, b in sorted(bio_spans(tags), key=lambda s: s[1])]
    return labels, spans, conf

def predict_spans(text: str) -> list[dict]:
    text, loaded = rule_based.sanitize(text or ""), _model()
    if loaded is None or not text.strip() or len(text) > MAX_TEXT:
        return []
    try:
        return _predict(text, *loaded)[1]
    except TooLong:
        return []

def _rej(text: str, msg: str, reason: str = "out_of_scope", low: bool = True) -> ParseResult:
    return ParseResult(rejected=Reject(reason=reason, nl=(text.strip() or "<empty>")[:MAX_TEXT]), low_confidence=low, readback=msg)

def _too_long(text: str, err: TooLong) -> ParseResult:
    return _rej(text, f"Rejected: input exceeds the {err.args[0]}-token limit ({err.args[1]} tokens); split into shorter rules.")

def _strict_langs_enabled() -> bool:
    return os.environ.get("PARSER_STRICT_LANGS", "").strip().lower() in ("1", "true", "yes", "on")

def _min_conf(res: ParseResult) -> float:
    kind = "reject" if res.rejected else res.rules[0].type
    return min((res.confidence[h] for h in APPLIES[kind] + ["spans"] if h in res.confidence), default=1.0)

def _reconcile_model_result(text: str, res: ParseResult) -> tuple[ParseResult, bool]:
    """Reconcile ONNX output with deterministic extractors; return (result, replaced_by_rule_based)."""
    det_ents = rule_based.detect_entities(text)
    path_prefixes, host_spec = rule_based.extract_path_prefixes(text), rule_based.extract_host_allowlist(text)
    budget, cat_law = N.parse_budget(text), rule_based.category_law(text)
    if path_prefixes or host_spec is not None:
        if det_ents and res.rules and any(r.type == "data" for r in res.rules):
            covered = {e for r in res.rules if r.type == "data" for e in r.entities}
            if all(e in covered for e in det_ents):
                rules, base = list(res.rules), {"nl": text.strip(), "lang": N.lang(text), "verdict": res.rules[0].verdict}
                if path_prefixes and not any(r.type == "action" and r.path_prefixes for r in rules):
                    rules.append(ActionRule(**base, tool="write_file", path_prefixes=path_prefixes))
                if host_spec and host_spec[0] and not any(r.type == "action" and r.host_allowlist for r in rules):
                    rules.append(ActionRule(**base, tool="external_apis", host_allowlist=host_spec[0]))
                return audit_semantic_conservation(text, res.model_copy(update={"rules": rules})), False
        rb = rule_based.parse(text)
        if rb.rules or (rb.rejected and any(k in rb.readback.lower() for k in ("invalid port", "conflicting"))):
            return rb, True
        return audit_semantic_conservation(text, res), False
    if budget is not None:
        if res.rules and all(r.type == "action" for r in res.rules) and not rule_based.pseudo_tool(text, res):
            b = Budget(**budget)
            upd = [r.model_copy(update={"budget": b}) if r.budget is None else r for r in res.rules]
            return audit_semantic_conservation(text, res.model_copy(update={"rules": upd})), False
        return (rb, True) if (rb := rule_based.parse(text)).rules else (audit_semantic_conservation(text, res), False)
    if cat_law and not det_ents and (rb := rule_based.parse(text)).rules:
        return rb, True
    if res.rejected and res.rejected.reason == "out_of_scope" and (
        rule_based.is_review_before_enable_law(text) or rule_based.has_slash_tool(text)
        or (det_ents and bool(rule_based.TIGHTEN.search(text)))
    ):
        return (rb, True) if (rb := rule_based.parse(text)).rules else (res, False)
    if (res.rejected and res.rejected.reason == "loosening" and not rule_based.loosening_veto(text)
            and _TIGHTEN_NO_STOP.search(text) and not _STOP_GERUND_RE.search(text)
            and ((N.TOOL_ID.search(text) and N.hours(text)) or det_ents)):
        return (rb, True) if (rb := rule_based.parse(text)).rules else (res, False)
    return audit_semantic_conservation(text, res), False

def _parse_traced(text: str) -> _TracedParse:
    text = rule_based.sanitize(text or "")
    if veto := rule_based.loosening_veto(text):
        return _TracedParse(veto, "hard_veto:loosening")
    if rej := rule_based.affirmative_directive_reject(text):
        return _TracedParse(rej, "hard_veto:affirmative_directive")
    if has_shell_metachar_identifier(text):
        return _TracedParse(_shell_meta_reject(text), "hard_veto:shell_metachar")
    if unsup := detect_unsupported_lang(text):
        if unsup == "unsupported Latin" and (loaded := _model()) is not None and text.strip() and len(text) <= MAX_TEXT:
            try:
                cand = assemble(text, *_predict(text, *loaded))
                if cand.rejected and cand.rejected.reason == "nonsense" and _min_conf(cand) >= HYBRID_THRESHOLD:
                    return _TracedParse(cand, "onnx")
            except TooLong:
                pass
        msg = (f"Rejected: unsupported language ({unsup}); "
               f"supported languages are {SUPPORTED_DISPLAY}.")
        return _TracedParse(_rej(text, msg), "hard_veto:unsupported_lang")
    if _strict_langs_enabled() and (lang := detect_lang(text)) in SUPPORTED_PACKS:
        pm, enabled = _packs()
        if lang not in enabled or pm.get_adapter(lang) is None:
            msg = (f"Rejected: language pack '{lang}' is not enabled; "
                   f"enable the '{lang}' pack to compile {lang.upper()} laws.")
            return _TracedParse(_rej(text, msg), "hard_veto:strict_lang")
    if rej := rule_based.unsupported_pii_reject(text):
        return _TracedParse(rej, "hard_veto:unsupported_pii")
    if len(clauses := rule_based.split_clauses(text)) > 1:
        return _TracedParse(rule_based.merge_clause_results(text, [_parse_traced(c).result for c in clauses]), "compound")
    if (loaded := _model()) is None:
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
        msg = ("Rejected: unclear which tools this law covers. Name the tool exactly "
               "(e.g. `wire_transfer`) or its risk category (e.g. financial), then compile again.")
        return _TracedParse(_rej(text, msg), "parse_failure:pseudo_tool")
    return _TracedParse(res, "rule_based:reconciled" if replaced else "onnx")

def parse(text: str) -> ParseResult:
    return _parse_traced(text).result

def parse_hybrid(text: str, threshold: float = HYBRID_THRESHOLD) -> tuple[ParseResult, str]:
    """Unified ONNX parse with typed provenance dispatch, conservation gate, and safe recovery."""
    text = rule_based.sanitize(text or "")
    if len(clauses := rule_based.split_clauses(text)) > 1:
        if veto := rule_based.loosening_veto(text):
            return veto, "hybrid → deterministic guard (loosening)"
        return rule_based.merge_clause_results(text, [parse_hybrid(c, threshold)[0] for c in clauses]), f"hybrid → compound ({len(clauses)} clauses)"
    traced = _parse_traced(text)
    res, prov = traced.result, traced.provenance
    if prov in _HARD_VETO_ROUTES:
        return res, _HARD_VETO_ROUTES[prov]
    if prov == "rule_based:fallback":
        return res, "rule_based (fallback)"
    if prov == "rule_based:reconciled" and res.rejected:
        return res, "hybrid → rule_based (invalid host/port)"
    if prov == "rule_based:reconciled" and res.rules:
        if rule_based.is_review_before_enable_law(text):
            return res, "hybrid → rule_based (review_before_enable)"
        if (N.parse_budget(text) is not None or rule_based.has_arg_constraint(text)
                or (rule_based.category_law(text, force=all(r.categories for r in res.rules)) and not rule_based.detect_entities(text))):
            return res, "hybrid → unified (budget, category, or arg constraint)"
        return res, "hybrid → rule_based (slash tool id)" if rule_based.has_slash_tool(text) else "hybrid → rule_based (reconciled)"
    lang = detect_lang(text)
    if prov == "parse_failure:pseudo_tool":
        if lang in SUPPORTED_PACKS:
            return res, f"hybrid → {'lora:' + lang if adapter_lang(text) else 'core:zero-shot'} (pseudo_tool reject)"
        rb = rule_based.parse(text)
        if rb.rejected and rb.rejected.reason == "loosening":
            return rb, "hybrid → rule_based (loosening veto)"
        if rb.rules and not is_vague_catchall(rb.rules):
            return rb, "hybrid → rule_based (pseudo_tool recovery)"
        return res, "hybrid → onnx reject (pseudo_tool)"
    min_conf = _min_conf(res)
    if lang in SUPPORTED_PACKS:
        active_lang = adapter_lang(text)
        route, clars, low = (f"lora:{lang}" if active_lang else "core:zero-shot"), list(res.clarifications), res.low_confidence
        if active_lang is None and res.rules:
            clars.append(f"The {lang} language pack is disabled (running zero-shot). "
                         f"Enable {lang} via PARSER_ENABLED_LANGS or lang_config.json for full accuracy.")
            low = True
        if min_conf < threshold and res.rules:
            clars.append(f"The model is unsure about this {lang} law (confidence {min_conf:.2f}). Check the rule before confirming.")
            return res.model_copy(update={"low_confidence": True, "clarifications": clars}), f"hybrid → {route} (low conf {min_conf:.2f})"
        if low != res.low_confidence or clars != res.clarifications:
            res = res.model_copy(update={"low_confidence": low, "clarifications": clars})
        return res, f"hybrid → {route} (min conf {min_conf:.2f})"
    if res.rejected and not res.low_confidence and min_conf >= threshold:
        return res, f"hybrid → onnx reject (min conf {min_conf:.2f})"
    was_low_rej = res.low_confidence and res.rejected is not None
    if min_conf < threshold or was_low_rej:
        rb = rule_based.parse(text)
        if rb.rejected and rb.rejected.reason == "loosening":
            return rb, "hybrid → rule_based (loosening veto)"
        if res.rejected and rb.rejected:
            return res, f"hybrid → onnx reject (both rejected, conf {min_conf:.2f})"
        if res.rules and rb.rejected and rb.rejected.reason != "nonsense" and not rule_based.OUT_OF_SCOPE.search(text) and min_conf >= 0.65:
            q = f"The model is unsure about this law (confidence {min_conf:.2f}). Check the rule before confirming."
            return res.model_copy(update={"low_confidence": True, "clarifications": [*res.clarifications, q]}), f"hybrid → onnx (low conf {min_conf:.2f})"
        why = "low-conf reject" if (was_low_rej and min_conf >= threshold) else f"model conf {min_conf:.2f} < {threshold}"
        return rb, f"hybrid → rule_based ({why})"
    if res.clarifications and any("specific tool or scope" in q for q in res.clarifications):
        rb = rule_based.parse(text)
        if rb.rules and not rb.clarifications:
            return rb, "hybrid → rule_based (catch-all scope)"
    return res, f"hybrid → onnx (min conf {min_conf:.2f})"

def parse_file(path) -> list[ParseResult]:
    with open(path, encoding="utf-8") as f:
        return [parse(law) for law in rule_based.split_laws(f.read())]
