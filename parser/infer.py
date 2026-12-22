"""parse(text) / parse_file(path): ONNX model heads + BIO spans -> assemble(), with rule_based fallback.

Model: $PARSER_MODEL if set, else checkpoints/core/core.int8.onnx, then checkpoints/best/model.int8.onnx, then
rule_based. Dynamic-LoRA cores load only enabled SHA-256-checked language packs; EN/HE/mixed run with a zero adapter.
"""
from functools import cache
import json
import os
from pathlib import Path
import re
import numpy as np

from parser import lang_packs
from parser import model_pins
from parser import normalize as N
from parser import rule_based
from parser.assemble import assemble, is_vague_catchall
from parser.clauses import compile_law, split_laws
from parser.guards import _oos_reject as _rej, has_shell_metachar_identifier
from parser.labels import APPLIES, HEADS, IGNORE_INDEX, MULTI_LABEL, bio_spans
from parser.lang_router import (
    SUPPORTED_DISPLAY, SUPPORTED_PACKS, detect_lang, detect_unsupported_lang, route_adapter,
)
from parser.lexicon import LEXICON
from parser.mentions import DOMAIN_RE, detect_entities
from parser.predicate import missing_control, orders_block, without_names
from parser.schema import MAX_TEXT, ParseResult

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

_ROUTE: dict[str, str] = LEXICON["routes"]
_MSG: dict[str, str] = LEXICON["model_messages"]


_TIGHTENS = re.compile(rule_based.TIGHTEN.pattern.replace("|stop|", "|") + r"|\bscop(?:e|es|ed|ing)\b", re.I)
_STOP_GERUND = re.compile(r"\b(?:stop|cease|quit)\s+\w+ing\b", re.I)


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


def _check_pins(got_model: str, got_tok: str | None, meta_path: str) -> None:
    """Compare the files with the digests that the code pins, because meta.json could be changed with the files."""
    pin_core, pin_tok, pin_meta = _expected_pins()
    if pin_core is not None and not lang_packs._digest_ok(got_model, pin_core):
        raise lang_packs.PackTamperError("ONNX model sha256 does not match independent pin")
    if pin_tok is not None and not lang_packs._digest_ok(got_tok, pin_tok):
        raise lang_packs.PackTamperError("tokenizer.json sha256 does not match independent pin")
    if pin_meta is not None and not lang_packs._digest_ok(lang_packs._sha256(meta_path), pin_meta):
        raise lang_packs.PackTamperError("meta.json sha256 does not match independent pin")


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
        _check_pins(got_model, got_tok, os.path.join(found[0], "meta.json"))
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


def _too_long(text: str, err: TooLong) -> ParseResult:
    return _rej(text, _MSG["too_long"].format(limit=err.args[0], got=err.args[1]))

def _strict_langs_enabled() -> bool:
    return os.environ.get("PARSER_STRICT_LANGS", "").strip().lower() in ("1", "true", "yes", "on")

def _min_conf(res: ParseResult) -> float:
    kind = "reject" if res.rejected else res.rules[0].type
    return min((res.confidence[h] for h in APPLIES[kind] + ["spans"] if h in res.confidence), default=1.0)

def _refuse(clause: str) -> tuple[ParseResult, str] | None:
    """Clauses that no proposer may read: unreadable, unsafe, or in a language or data type that is not supported."""
    if not clause.strip() or len(clause) > MAX_TEXT:
        return assemble(clause, {"type": "reject"}, []), _ROUTE["bounds"]
    unsupported, lang = detect_unsupported_lang(clause), detect_lang(clause)
    if unsupported:
        if unsupported == "unsupported Latin" and _is_confident_nonsense(clause):
            return assemble(clause, {"type": "reject", "reject_reason": "nonsense"}, []), "hybrid → onnx reject"
        message = _MSG["unsup_lang"].format(unsup=unsupported, display=SUPPORTED_DISPLAY)
        return _rej(clause, message), _ROUTE["unsupported_lang"]
    if _strict_langs_enabled() and lang in SUPPORTED_PACKS:
        packs, enabled = _packs()
        if lang not in enabled or packs.get_adapter(lang) is None:
            return _rej(clause, _MSG["strict_lang"].format(lang=lang, LANG=lang.upper())), _ROUTE["strict_lang"]
    refusal = rule_based.unsupported_pii_reject(clause)
    return (refusal, _ROUTE["unsupported_pii"]) if refusal else None


def _is_confident_nonsense(clause: str) -> bool:
    """Random letters are nonsense, not a foreign language, when the model is sure of it."""
    loaded = _model()
    if loaded is None:
        return False
    try:
        labels, _, conf = _predict(clause, *loaded)
    except TooLong:
        return False
    return (labels["type"], labels["reject_reason"]) == ("reject", "nonsense") and min(
        conf[h] for h in APPLIES["reject"] + ["spans"]) >= HYBRID_THRESHOLD


def _cue_route(result: ParseResult) -> str:
    if result.rejected and any(k in result.readback.lower() for k in ("invalid port", "conflicting")):
        return "hybrid → rule_based (invalid host/port)"
    return f"hybrid → rule_based ({result.rejected.reason if result.rejected else 'typed slots'})"


def _missed_by_model(clause: str, reason: str) -> bool:
    """Forms the model was not trained on and answers with a refusal, while the words name the control exactly."""
    if reason == "loosening":  # the deterministic veto has already passed this clause
        names_a_tool = any("_" in match[0] for match in N.TOOL_ID.finditer(clause))
        has_order = orders_block(without_names(clause)) or rule_based.only_asks_control(clause)
        if names_a_tool and has_order and missing_control(clause) is None:
            return True  # "Bloquea shell_exec.", "require approval for shell_exec"
        exact = detect_entities(clause) or DOMAIN_RE.search(clause) or (
            N.TOOL_ID.search(clause) and N.hours(clause))
        return bool(exact and _TIGHTENS.search(clause) and not _STOP_GERUND.search(clause))
    return reason == "out_of_scope" and bool(
        rule_based.is_review_before_enable_law(clause) or rule_based.has_slash_tool(clause)
        or (detect_entities(clause) and rule_based.TIGHTEN.search(clause)))


def _pack_result(clause: str, result: ParseResult, conf: float, threshold: float) -> tuple[ParseResult, str]:
    """Languages with a pack: keep the model's reading and ask when the pack is off or the model is unsure."""
    active = adapter_lang(clause)
    lang, route = detect_lang(clause), f"lora:{active}" if active else "core:zero-shot"
    if rule_based.pseudo_tool(clause, result):
        return _rej(clause, _MSG["pseudo_tool"]), f"hybrid → {route} (pseudo_tool reject)"
    questions = list(result.clarifications)
    unsure = bool(result.rules) and conf < threshold
    if result.rules and active is None:
        questions.append(_MSG["pack_disabled"].format(lang=lang))
    if unsure:
        questions.append(_MSG["low_conf_lang"].format(lang=lang, conf=conf))
    result = result.model_copy(update={"clarifications": questions,
                                       "low_confidence": result.low_confidence or bool(questions)})
    return result, f"hybrid → {route} ({'low conf' if unsure else 'min conf'} {conf:.2f})"


def _compile_clause(clause: str, threshold: float) -> tuple[ParseResult, str]:
    """One proposer per clause. The cue rules read clauses with typed slots (limits, paths, hosts, tool lists, risk
    categories), which the model has no labels for, and the ones it cannot read. The model reads all others."""
    refusal = _refuse(clause)
    if refusal:
        return refusal
    loaded = _model()
    if loaded is None:
        return rule_based.compile_clause(clause), "rule_based (fallback)"
    if rule_based.has_typed_slot(clause):
        cue = rule_based.compile_clause(clause)
        if cue.rules or cue.clarifications:
            return cue, _cue_route(cue)
    try:
        result = assemble(clause, *_predict(clause, *loaded))
    except TooLong as err:
        return _too_long(clause, err), _ROUTE["too_long"]
    conf, is_pseudo = _min_conf(result), rule_based.pseudo_tool(clause, result)
    if is_pseudo and rule_based.category_law(clause, force=True):
        return rule_based.compile_clause(clause, force_categories=True), "hybrid → rule_based (risk category)"
    if result.rejected and _missed_by_model(clause, result.rejected.reason):
        cue = rule_based.compile_clause(clause)
        return (result if cue.rejected else cue), _cue_route(cue)
    if detect_lang(clause) in SUPPORTED_PACKS:
        return _pack_result(clause, result, conf, threshold)
    if conf < threshold or is_pseudo or (result.rejected and result.low_confidence):
        return _unsure_reading(clause, result, rule_based.compile_clause(clause), conf, is_pseudo)
    return _sure_reading(clause, result, conf)


def _sure_reading(clause: str, result: ParseResult, conf: float) -> tuple[ParseResult, str]:
    """The model is sure. When it found the control but not what it covers, the cue rules may know what it covers."""
    if result.rules and is_vague_catchall(result.rules):
        cue = rule_based.compile_clause(clause)
        if cue.rules and not cue.clarifications:
            return cue, "hybrid → rule_based (catch-all scope)"
    return result, f"hybrid → onnx{' reject' if result.rejected else ''} (min conf {conf:.2f})"


def _unsure_reading(clause: str, result: ParseResult, cue: ParseResult, conf: float,
                    is_pseudo: bool) -> tuple[ParseResult, str]:
    """The model is unsure or named a tool that the law does not name: use the cue rules, or ask, or refuse."""
    if is_pseudo and (cue.rejected or is_vague_catchall(cue.rules)):
        return _rej(clause, _MSG["pseudo_tool"]), "hybrid → onnx reject (pseudo_tool)"
    if cue.rules:
        return cue, f"hybrid → rule_based ({'pseudo_tool recovery' if is_pseudo else f'model conf {conf:.2f}'})"
    if result.rejected:
        return result, f"hybrid → onnx reject (both rejected, conf {conf:.2f})"
    if cue.rejected.reason == "nonsense" or conf < 0.65:
        return cue, f"hybrid → rule_based (model conf {conf:.2f})"
    questions = [*result.clarifications, _MSG["low_conf"].format(conf=conf)]
    result = result.model_copy(update={"clarifications": questions, "low_confidence": True})
    return result, f"hybrid → onnx (low conf {conf:.2f})"


def parse_hybrid(text: str, threshold: float = HYBRID_THRESHOLD) -> tuple[ParseResult, str]:
    """(result, route): the rules of a law, and which proposer read it."""
    routes: list[str] = []

    def compile_clause(clause: str) -> ParseResult:
        result, route = _compile_clause(clause, threshold)
        routes.append(route)
        return result

    result = compile_law(text, compile_clause)
    if not routes:
        is_shell = has_shell_metachar_identifier(N.sanitize(text or ""))
        return result, _ROUTE["loosening" if result.rejected.reason == "loosening"
                              else "shell_metachar" if is_shell else "affirmative_directive"]
    return result, routes[0] if len(routes) == 1 else f"hybrid → compound ({len(routes)} clauses)"


def parse(text: str) -> ParseResult:
    return parse_hybrid(text)[0]


def parse_file(path) -> list[ParseResult]:
    with open(path, encoding="utf-8") as f:
        return [parse(law) for law in split_laws(f.read())]
