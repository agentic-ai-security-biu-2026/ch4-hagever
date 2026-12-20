"""parse(text) / parse_file(path): ONNX model heads + BIO spans -> assemble(). Falls back to rule_based.

Model: $PARSER_MODEL if set (core.int8.onnx or model.int8.onnx there). Otherwise checkpoints/core/core.int8.onnx,
then checkpoints/best/model.int8.onnx, then rule_based. A core with lora_* inputs takes a language pack per law:
only enabled packs are ever read ($PARSER_ENABLED_LANGS, else lang_config.json), each one SHA-256 checked.
EN/HE/mixed laws run with an all-zero adapter, which gives exactly the frozen core's output.
Runtime needs onnxruntime + tokenizers only: no torch, no transformers (transformers imports torch).
"""
import json
import os
from functools import cache

import numpy as np

from parser import lang_packs, normalize as N, rule_based
from parser.assemble import assemble
from parser.lang_router import (
    SUPPORTED_DISPLAY,
    SUPPORTED_PACKS,
    detect_lang,
    detect_unsupported_lang,
    route_adapter,
)
from parser.labels import APPLIES, HEADS, IGNORE_INDEX, MULTI_LABEL, bio_spans
from parser.schema import MAX_TEXT, ParseResult, Reject

_DEFAULT_MODEL_DIR = "checkpoints/best"
MODEL_DIR = os.environ.get("PARSER_MODEL", _DEFAULT_MODEL_DIR)
MODEL_FILE = "model.int8.onnx"
CORE_DIR = os.environ.get("PARSER_CORE", "checkpoints/core")
CORE_FILE = "core.int8.onnx"
PACKS_DIR = os.environ.get("PARSER_PACKS", "checkpoints/packs")
LANG_CONFIG = os.environ.get("PARSER_LANG_CONFIG", "checkpoints/lang_config.json")
LORA_INPUTS = ("lora_A", "lora_B", "heads_delta", "bio_delta")


class TooLong(Exception):
    """The law has more tokens than the model reads. Never truncate a law into a rule."""


def _model_path() -> tuple[str, str] | None:
    explicit = "PARSER_MODEL" in os.environ or MODEL_DIR != _DEFAULT_MODEL_DIR  # env or a test's monkeypatch
    order = [(MODEL_DIR, CORE_FILE), (MODEL_DIR, MODEL_FILE)] if explicit else [(CORE_DIR, CORE_FILE), (MODEL_DIR, MODEL_FILE)]
    return next(((d, f) for d, f in order if os.path.isfile(os.path.join(d, f))), None)


@cache
def _model():
    """(session, tokenizer), or None when the model is missing or broken (then rule_based runs).
    Raises PackTamperError when meta.json pins a SHA-256 the ONNX file does not have."""
    found = _model_path()
    if found is None:
        return None
    model_dir, path = found[0], os.path.join(*found)
    meta_path = os.path.join(model_dir, "meta.json")
    if not os.path.isfile(meta_path):
        return None
    try:
        import onnxruntime as ort
        from tokenizers import Tokenizer
    except ImportError:
        return None
    try:
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        sha_key = "core_sha256" if found[1] == CORE_FILE else "model_sha256"
        want = meta.get(sha_key)
        if not isinstance(want, str) or not want.strip() or lang_packs._sha256(path) != want:
            raise lang_packs.PackTamperError("ONNX model sha256 missing or mismatch")
        tok_path = os.path.join(model_dir, "tokenizer.json")
        want_tok = meta.get("tokenizer_sha256")
        if want_tok and (not os.path.isfile(tok_path) or lang_packs._sha256(tok_path) != want_tok):
            raise lang_packs.PackTamperError("tokenizer.json sha256 mismatch")
        tok = Tokenizer.from_file(tok_path)  # same ids/offsets as AutoTokenizer
        tok.enable_truncation(int(meta["max_len"]))  # _predict raises TooLong when anything is cut off
        return ort.InferenceSession(path, providers=["CPUExecutionProvider"]), tok
    except lang_packs.PackTamperError:
        raise
    except Exception as e:
        raise lang_packs.PackTamperError(f"ONNX checkpoint failed verification: {type(e).__name__}") from None


@cache
def _packs() -> tuple[lang_packs.PackManager, frozenset]:
    """The pack manager and the enabled packs. Nothing is read from a pack until a law needs it."""
    env = os.environ.get("PARSER_ENABLED_LANGS")
    enabled = [c.strip() for c in env.split(",") if c.strip()] if env is not None else lang_packs.load_config(LANG_CONFIG)["enabled"]
    found = _model_path()
    core_sha = None
    if found and os.path.isfile(os.path.join(found[0], "meta.json")):
        with open(os.path.join(found[0], "meta.json"), encoding="utf-8") as f:
            core_sha = json.load(f).get("core_sha256")
    pm = lang_packs.PackManager(PACKS_DIR, enabled, core_sha256=core_sha)
    return pm, frozenset(pm.enabled & set(SUPPORTED_PACKS))


def reload() -> None:
    """Forget the loaded model, packs, and language config (for reload after updating lang_config.json)."""
    _model.cache_clear()
    _packs.cache_clear()


def _adapter(text: str, sess) -> tuple[str | None, dict]:
    """(pack language or None, adapter arrays) for a dynamic-LoRA session. Raises PackTamperError."""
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
    """The pack that parse() uses for this law, or None (core only)."""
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
    offsets = enc.offsets
    feed = {"input_ids": np.array([enc.ids], np.int64), "attention_mask": np.array([enc.attention_mask], np.int64)}
    if "lora_A" in {i.name for i in sess.get_inputs()}:
        feed.update(_adapter(text, sess)[1])
    outs = sess.run(None, feed)
    out = dict(zip([*HEADS, "bio"], (o[0] for o in outs)))  # parser.export_onnx.OUTPUTS order
    labels, conf = {}, {}
    for h, classes in HEADS.items():
        if h in MULTI_LABEL:
            p = 1 / (1 + np.exp(-out[h]))
            labels[h] = [c for c, on in zip(classes, p > 0.5) if on]
            conf[h] = float(np.maximum(p, 1 - p).min())
        else:
            p = _softmax(out[h])
            labels[h], conf[h] = classes[int(p.argmax())], float(p.max())
    p = _softmax(out["bio"])
    real = np.array([s != e for s, e in offsets])  # special tokens have offset (0, 0)
    tags = np.where(real, p.argmax(-1), IGNORE_INDEX).tolist()
    conf["spans"] = float(p.max(-1)[real].min()) if real.any() else 1.0
    found = sorted(bio_spans(tags), key=lambda s: s[1])  # text order: first TOOL first
    spans = [{"start": offsets[a][0], "end": offsets[b][1], "tag": tag} for tag, a, b in found]
    return labels, spans, conf


HYBRID_THRESHOLD = 0.90


def predict_spans(text: str) -> list[dict]:
    """Return raw predicted BIO char spans [{start, end, tag}] for span inspection."""
    text = rule_based.sanitize(text or "")
    loaded = _model()
    if loaded is None or not text.strip() or len(text) > MAX_TEXT:
        return []
    try:
        return _predict(text, *loaded)[1]
    except TooLong:
        return []


def _too_long(text: str, err: TooLong) -> ParseResult:
    """A loosening veto still wins; otherwise fail closed and ask for shorter rules."""
    veto = rule_based.parse(text)
    if veto.rejected and veto.rejected.reason == "loosening":
        return veto
    max_len, n = err.args
    return ParseResult(rejected=Reject(reason="out_of_scope", nl=text.strip()[:MAX_TEXT]), low_confidence=True,
                       readback=f"Rejected: input exceeds the {max_len}-token limit ({n} tokens); "
                                "split into shorter rules.")


def _strict_langs_enabled() -> bool:
    return os.environ.get("PARSER_STRICT_LANGS", "").strip().lower() in ("1", "true", "yes", "on")


def _unsupported_reject(text: str, lang_name: str) -> ParseResult:
    nl = (text.strip() or "<empty>")[:MAX_TEXT]
    return ParseResult(
        rejected=Reject(reason="out_of_scope", nl=nl),
        low_confidence=True,
        readback=f"Rejected: unsupported language ({lang_name}); supported languages are {SUPPORTED_DISPLAY}.",
    )


def _strict_pack_reject(text: str, lang_code: str) -> ParseResult:
    nl = (text.strip() or "<empty>")[:MAX_TEXT]
    return ParseResult(
        rejected=Reject(reason="out_of_scope", nl=nl),
        low_confidence=True,
        readback=(f"Rejected: language pack '{lang_code}' is not enabled; "
                  f"enable the '{lang_code}' pack to compile {lang_code.upper()} laws."),
    )


def parse(text: str) -> ParseResult:
    text = rule_based.sanitize(text or "")  # strip zero-width/BiDi controls and fold mixed-script homoglyphs
    if unsup := detect_unsupported_lang(text):
        if veto := rule_based.loosening_veto(text):
            return veto
        return _unsupported_reject(text, unsup)
    if _strict_langs_enabled():
        lang = detect_lang(text)
        if lang in SUPPORTED_PACKS:
            if veto := rule_based.loosening_veto(text):
                return veto
            pm, enabled = _packs()
            if lang not in enabled or pm.get_adapter(lang) is None:
                return _strict_pack_reject(text, lang)
    if rej := rule_based.unsupported_pii_reject(text):
        return rej
    clauses = rule_based.split_clauses(text)
    if len(clauses) > 1:
        if veto := rule_based.loosening_veto(text):
            return veto
        return rule_based.merge_clause_results(text, [parse(c) for c in clauses])
    if (N.parse_budget(text) is not None or rule_based.category_law(text)
            or rule_based.has_arg_constraint(text)):  # deterministic routes
        if veto := rule_based.loosening_veto(text):
            return veto
        return rule_based.parse(text)
    loaded = _model()
    if loaded is None:
        return rule_based.parse(text)
    if not text.strip() or len(text) > MAX_TEXT:
        return assemble(text, {"type": "reject"}, [])
    try:
        res = assemble(text, *_predict(text, *loaded))
    except TooLong as err:
        return _too_long(text, err)
    veto = rule_based.parse(text) if res.rules else None  # defense in depth: laws may only tighten
    if veto and veto.rejected and veto.rejected.reason == "loosening":
        return veto
    if res.rejected and res.rejected.reason == "out_of_scope" and rule_based.is_review_before_enable_law(text):
        rb = rule_based.parse(text)
        if rb.rules and not rb.rejected:
            return rb
    if rule_based.pseudo_tool(text, res):  # never a guessed tool name or a "tools" data rule
        if rule_based.category_law(text, force=True):
            return rule_based.parse(text, force_categories=True)
        return ParseResult(rejected=Reject(reason="out_of_scope", nl=text.strip()[:MAX_TEXT]), low_confidence=True,
                           readback="Rejected: unclear which tools this law covers. Name the tool exactly "
                                    "(e.g. `wire_transfer`) or its risk category (e.g. financial), then compile again.")
    return res


def _min_conf(res: ParseResult) -> float:
    """Lowest confidence over the heads that apply to this result (masked heads are noise), as assemble does."""
    kind = "reject" if res.rejected else res.rules[0].type
    vals = [res.confidence[h] for h in APPLIES[kind] + ["spans"] if h in res.confidence]
    return min(vals, default=1.0)


def parse_hybrid(text: str, threshold: float = HYBRID_THRESHOLD) -> tuple[ParseResult, str]:
    """ONNX parse with confidence-gated fallback to rule_based (0/60 false-accepts on gold)."""
    text = rule_based.sanitize(text or "")
    clauses = rule_based.split_clauses(text)
    if len(clauses) > 1:
        if veto := rule_based.loosening_veto(text):
            return veto, "hybrid → deterministic guard (loosening)"
        return rule_based.merge_clause_results(text, [parse_hybrid(c, threshold)[0] for c in clauses]), f"hybrid → compound ({len(clauses)} clauses)"
    res = parse(text)
    if res.rejected and res.low_confidence and "unsupported language" in res.readback:
        return res, "hybrid → unsupported_lang"
    if res.rejected and res.low_confidence and "language pack" in res.readback:
        return res, "hybrid → strict_lang_refusal"
    if (res.rejected and res.low_confidence
            and res.readback.startswith("Rejected: input exceeds the ")
            and "-token limit" in res.readback):
        return res, "hybrid → onnx (too_long)"
    if rule_based.unsupported_pii_reject(text):
        return res, "hybrid → deterministic guard (out_of_scope)"
    if (N.parse_budget(text) is not None or rule_based.has_arg_constraint(text)
            or rule_based.category_law(text, force=bool(res.rules and all(r.categories for r in res.rules)))):
        return res, "hybrid → rule_based (budget, category, or arg constraint)"
    if _model() is None:
        return res, "rule_based (fallback)"
    if res.rules and not res.confidence and rule_based.is_review_before_enable_law(text):
        return res, "hybrid → rule_based (review_before_enable)"
    min_conf = _min_conf(res)
    lang = detect_lang(text)
    if lang in SUPPORTED_PACKS:  # rule_based knows EN/HE only: keep the model, hold doubt for a human
        active_lang = adapter_lang(text)
        route = f"lora:{lang}" if active_lang else "core:zero-shot"
        clars = list(res.clarifications)
        low = res.low_confidence
        if active_lang is None and res.rules:
            clars.append(
                f"The {lang} language pack is disabled (running zero-shot). "
                f"Enable {lang} via PARSER_ENABLED_LANGS or lang_config.json for full accuracy."
            )
            low = True
        if min_conf < threshold and res.rules:
            clars.append(f"The model is unsure about this {lang} law (confidence {min_conf:.2f}). Check the rule before confirming.")
            res = res.model_copy(update={"low_confidence": True, "clarifications": clars})
            return res, f"hybrid → {route} (low conf {min_conf:.2f})"
        if low != res.low_confidence or clars != res.clarifications:
            res = res.model_copy(update={"low_confidence": low, "clarifications": clars})
        return res, f"hybrid → {route} (min conf {min_conf:.2f})"
    if res.rejected and not res.low_confidence and min_conf >= threshold:
        return res, f"hybrid → onnx reject (min conf {min_conf:.2f})"  # never let rule_based accept it
    was_low_rej = res.low_confidence and res.rejected is not None
    if min_conf < threshold or was_low_rej:
        rb = rule_based.parse(text)
        if rb.rejected and rb.rejected.reason == "loosening":
            return rb, "hybrid → rule_based (loosening veto)"
        if res.rejected and rb.rejected:
            return res, f"hybrid → onnx reject (both rejected, conf {min_conf:.2f})"
        if (res.rules and rb.rejected and rb.rejected.reason != "nonsense"
                and not rule_based.OUT_OF_SCOPE.search(text) and min_conf >= 0.65):
            q = f"The model is unsure about this law (confidence {min_conf:.2f}). Check the rule before confirming."
            res = res.model_copy(update={"low_confidence": True, "clarifications": [*res.clarifications, q]})
            return res, f"hybrid → onnx (low conf {min_conf:.2f})"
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
