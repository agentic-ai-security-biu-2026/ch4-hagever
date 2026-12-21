"""Synthetic dataset generator tests for EN/HE (v2-v4) and runtime language packs (ru, ar, de, fr, es)."""
from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path

import pytest

from parser import normalize as N
from parser.datagen import generate_lang_pack as G
from parser.datagen.generate import load_templates, round_trip_ok, split_templates
from parser.labels import HEADS
from parser.schema import Record

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
PACK_DATA = DATA_ROOT / ("lang_packs_v6" if (DATA_ROOT / "lang_packs_v6").exists() else "lang_packs")

# --- EN/HE synthetic dataset generator ---

MIN_SIZES = {"synthetic": (4000, 800), "synthetic_v3": (20000, 2500), "synthetic_v3_1": (20000, 2500), "synthetic_v4": (27000, 2900), "synthetic_v5": (33000, 3400), "synthetic_v6": (37000, 3900)}
DIRS = [d for d in MIN_SIZES if (DATA_ROOT / d / "train.jsonl").exists()]
_cache: dict[Path, list[Record]] = {}


def _load_records(path: Path) -> list[Record]:
    if path not in _cache:
        _cache[path] = [Record.model_validate_json(line)
                        for line in path.read_text(encoding="utf-8").splitlines() if line]
    return _cache[path]


def test_templates_count_and_unique_ids():
    assert len(load_templates("v2")) >= 120
    tpls = load_templates("v3")
    assert len(tpls) >= 400
    assert len({t["id"] for t in tpls}) == len(tpls)
    tpls_v5 = load_templates("v5")
    assert len(tpls_v5) >= 1150
    assert len({t["id"] for t in tpls_v5}) == len(tpls_v5)


def test_split_is_disjoint_and_stratified():
    train, dev = split_templates(load_templates("v3"), 0.15, random.Random(42))
    assert {t["id"] for t in train}.isdisjoint(t["id"] for t in dev)
    scopes = {t["labels"]["scope"] for t in dev if t["labels"]["type"] == "action"}
    assert scopes == {"all_outbound", "target_agent", "logs", "n/a"}


@pytest.mark.parametrize("d", DIRS)
def test_generated_splits_exist_valid_and_disjoint(d):
    train = _load_records(DATA_ROOT / d / "train.jsonl")
    dev = _load_records(DATA_ROOT / d / "dev.jsonl")
    assert len(train) >= MIN_SIZES[d][0]
    assert len(dev) >= MIN_SIZES[d][1]
    assert {r.template_id for r in train}.isdisjoint({r.template_id for r in dev}), "Template leakage!"


@pytest.mark.parametrize("d", DIRS)
def test_distributions_and_all_classes_present(d):
    for split in ("train.jsonl", "dev.jsonl"):
        recs = _load_records(DATA_ROOT / d / split)
        n = len(recs)
        formal_pct = sum(r.style == "formal" for r in recs) / n
        he_pct = sum(r.lang == "he" for r in recs) / n
        rej_pct = sum(r.labels.type == "reject" for r in recs) / n
        assert 0.30 <= formal_pct <= 0.50
        assert 0.28 <= he_pct <= 0.45
        assert 0.06 <= rej_pct <= 0.16

        assert {r.labels.type for r in recs} == {"data", "action", "reject"}
        assert {r.labels.reject_reason for r in recs} == {"none", "loosening", "out_of_scope", "nonsense"}
        assert {r.labels.verdict for r in recs if r.labels.verdict} == {"deny", "escalate"}
        assert {r.labels.scope for r in recs if r.labels.scope} == {"all_outbound", "target_agent", "logs", "n/a"}
        expected_req = set(HEADS["require"]) if d == "synthetic_v6" else {
            "none", "human_approval", "step_up_auth", "time_window", "approval_flag", "review_before_enable"
        }
        assert {r.labels.require for r in recs if r.labels.require} == expected_req
        if d != "synthetic":
            action_scopes = {r.labels.scope for r in recs if r.labels.type == "action"}
            assert action_scopes == {"all_outbound", "target_agent", "logs", "n/a"}


@pytest.mark.parametrize("d", DIRS)
def test_span_offsets_match_gold_fields(d):
    for split in ("train.jsonl", "dev.jsonl"):
        for r in _load_records(DATA_ROOT / d / split):
            for s in r.spans:
                frag = r.text[s.start:s.end]
                assert frag and frag == frag.strip(), f"Leading/trailing space in span {s} of {r.text!r}"
                if s.tag == "CUSTOM_VALUE":
                    assert r.gold_rule.custom_value == frag
                if s.tag == "TARGET":
                    rules = r.gold_rule if isinstance(r.gold_rule, list) else [r.gold_rule]
                    assert all(g.target in (frag, N.target(frag)) for g in rules)


@pytest.mark.parametrize("d", DIRS)
def test_no_glued_hebrew_article(d):
    """'ל' + 'המכירות' must be 'למכירות'."""
    bad = ("להמכירות", "להשיווק", "להתמיכה", "להשירות", "להאנליטיקה", "לאהינטרנט", "להאינטרנט")
    if d == "synthetic":
        pytest.skip("v2 data is frozen as generated")
    for split in ("train.jsonl", "dev.jsonl"):
        for r in _load_records(DATA_ROOT / d / split):
            assert not any(b in r.text for b in bad), r.text


@pytest.mark.parametrize("d", DIRS)
def test_full_assemble_round_trip(d):
    """Every generated record's labels + spans must assemble into the exact gold_rule."""
    from parser.assemble import assemble

    for split in ("train.jsonl", "dev.jsonl"):
        for r in _load_records(DATA_ROOT / d / split):
            res = assemble(r.text, r.labels.model_dump(), [s.model_dump() for s in r.spans])
            if r.labels.type == "reject":
                assert res.rejected == r.gold_rule, f"Mismatch on {r.template_id}: {r.text!r}"
            else:
                expected = r.gold_rule if isinstance(r.gold_rule, list) else [r.gold_rule]
                assert res.rules == expected, f"Mismatch on {r.template_id}: {r.text!r}"


def test_v4_keeps_older_splits_and_splits_mined_by_document():
    """Every v3 / v3.1 template stays on its side in v4; mined prose has 0 document overlap."""
    from parser.datagen.generate import MINED_DEV_DOCS, layered_split

    old_train, old_dev = layered_split("v3.1", 0.15, random.Random(42), 42)
    train, dev = layered_split("v4", 0.15, random.Random(42), 42)
    tr, dv = {t["id"] for t in train}, {t["id"] for t in dev}
    assert tr.isdisjoint(dv)
    assert {t["id"] for t in old_train} <= tr and {t["id"] for t in old_dev} <= dv
    assert {t["doc"] for t in dev if "doc" in t} == MINED_DEV_DOCS
    assert not {t["doc"] for t in train if "doc" in t} & MINED_DEV_DOCS


def test_skeleton_masks_slots_case_apostrophes_and_punctuation():
    from parser.datagen.generate import skeleton

    assert skeleton("don't {TOOL@upload_vp} to {DEST}.") == skeleton("dont {TOOL@dojo_outbound_vp} to {DEST}") \
        == "dont <tool> to <dest>"
    assert skeleton("??? !!! ### lorem ipsum dolor sit amet.") == skeleton("lorem ipsum dolor sit amet")
    assert skeleton("אל {TOOL@a} בין {TIME_START} ל{TIME_END}") == "אל <tool> בין <time_start> ל <time_end>"
    assert skeleton("Never {TOOL}") != skeleton("Never log {TOOL}")


def test_v5_keeps_older_splits_and_drops_replaced_templates():
    """Every non-dropped v4 template stays on its side in v5; dropped ids are absent."""
    from parser.datagen.generate import MINED_DEV_DOCS, layered_split

    dropped = {"A-EN-021", "V4-EN-DATA-C-02", "V4-HE-DATA-C-02",
               "V3-EN-PII-TW-02", "V3-EN-RSK-TWA-01", "V3-EN-UPL-TWA-01"}
    old_train, old_dev = layered_split("v4", 0.15, random.Random(42), 42)
    train, dev = layered_split("v5", 0.15, random.Random(42), 42)
    tr, dv = {t["id"] for t in train}, {t["id"] for t in dev}
    assert tr.isdisjoint(dv)
    assert not ((tr | dv) & dropped)
    assert ({t["id"] for t in old_train} - dropped) <= tr
    assert ({t["id"] for t in old_dev} - dropped) <= dv
    assert {t["doc"] for t in dev if "doc" in t} == MINED_DEV_DOCS
    assert not {t["doc"] for t in train if "doc" in t} & MINED_DEV_DOCS


@pytest.mark.parametrize("version", ["v3", "v3.1", "v4", "v5"])
def test_no_skeleton_shared_by_train_and_dev(version):
    """A skeleton group sits wholly on one side, in every layer."""
    from parser.datagen.generate import layered_split, skeleton

    train, dev = layered_split(version, 0.15, random.Random(42), 42)
    assert not {skeleton(t["text"]) for t in train} & {skeleton(t["text"]) for t in dev}
    assert len(dev) >= 0.1 * (len(train) + len(dev))


@pytest.mark.parametrize("dir_name", ["synthetic_v4", "synthetic_v5"])
def test_records_have_no_span_masked_dev_train_twin(dir_name):
    """Record-level check: no dev record shares a span-masked skeleton with any train record."""
    if not (DATA_ROOT / dir_name / "dev.jsonl").is_file():
        pytest.skip(f"{dir_name} not generated")

    def mask(r):
        t, cur, out = r["text"], 0, []
        for sp in sorted(r.get("spans", []), key=lambda s: s["start"]):
            if sp["start"] >= cur:
                out += [t[cur:sp["start"]], f"<{sp['tag']}>"]
                cur = sp["end"]
        out.append(t[cur:])
        return re.sub(r"\s+", " ", re.sub(r"[^\w\s<>א-ת]", " ", "".join(out).lower())).strip()

    read = lambda f: [json.loads(x) for x in (DATA_ROOT / dir_name / f).read_text(encoding="utf-8").splitlines() if x.strip()]  # noqa: E731
    train = {mask(r) for r in read("train.jsonl")}
    assert not sorted({r["template_id"] for r in read("dev.jsonl") if mask(r) in train})


# --- Language-pack datagen (ru, ar, de, fr, es) ---

LANGS = G.LANGS


@pytest.fixture(scope="module", params=LANGS)
def pack(request):
    return G.load_pack(request.param)


def _labels(templates):
    return [t["labels"] for t in templates]


def test_pack_banks_use_the_label_contract(pack):
    assert set(pack["banks"]["entity"]) == set(HEADS["entity"]) - {"OTHER"}  # OTHER comes from CUSTOM_VALUE
    assert all(sec > 0 and N.duration_s(txt) == sec for txt, sec in pack["banks"]["duration"])
    assert len(pack["templates"]) >= 100


def test_pack_covers_the_full_schema(pack):
    lbs = _labels(pack["templates"])
    assert {lb["require"] for lb in lbs if lb["type"] == "action"} == set(HEADS["require"])
    assert {lb["scope"] for lb in lbs if lb["type"] == "data"} == set(HEADS["scope"])
    assert {lb["scope"] for lb in lbs if lb["type"] == "action"} >= {"n/a", "all_outbound", "target_agent"}
    assert {lb["verdict"] for lb in lbs if lb["type"] != "reject"} == {"deny", "escalate"}
    assert {lb["reject_reason"] for lb in lbs if lb["type"] == "reject"} == {"loosening", "out_of_scope", "nonsense"}
    assert {t["win"] for t in pack["templates"]} >= {None, "allow", "block", "business"}
    assert {t["style"] for t in pack["templates"]} == {"formal", "casual"}
    texts = " ".join(t["text"] for t in pack["templates"])
    for slot in ("{TOOL@local}", "{TOOL@extapi}", "{TOOL@money}", "{DURATION}", "{CUSTOM_VALUE}", "{TARGET}",
                 "{TIME_START}", "{JUNK}"):
        assert slot in texts, slot


def test_pack_split_is_disjoint_and_stratified(pack):
    train, dev = G.split_templates(pack["templates"], pack["lang"])
    assert not {t["id"] for t in train} & {t["id"] for t in dev}
    assert len(train) + len(dev) == len(pack["templates"])
    assert 0.15 <= len(dev) / len(pack["templates"]) <= 0.30
    assert {t["labels"]["type"] for t in dev} == {"data", "action", "reject"}
    assert {t["labels"]["reject_reason"] for t in dev if t["labels"]["type"] == "reject"} == \
        {"loosening", "out_of_scope", "nonsense"}
    assert G.split_templates(pack["templates"], pack["lang"]) == (train, dev)  # deterministic


@pytest.mark.parametrize("lang", LANGS)
def test_every_template_matches_what_it_declares(lang):
    """assemble() + normalize must rebuild each template's declared rule (tool, duration, window, target...)."""
    assert G.check(lang, 8) == []


def test_quotas_sum_and_ratios():
    q = G.quotas(6000)
    assert sum(q.values()) == 6000
    assert q["data"] == 2700 and q["action"] == 2280
    assert q["loosening"] + q["out_of_scope"] + q["nonsense"] == 1020


def test_small_generation_is_deterministic(tmp_path):
    a = G.generate("de", 300, 60, tmp_path / "a")
    b = G.generate("de", 300, 60, tmp_path / "b")
    assert (a["train_sha256"], a["dev_sha256"]) == (b["train_sha256"], b["dev_sha256"])


def _load_pack_split(lang: str, split: str) -> list[Record]:
    path = PACK_DATA / lang / f"{split}.jsonl"
    if not path.exists():
        pytest.skip(f"{path.relative_to(REPO_ROOT)} not generated")
    return [Record.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture(scope="module", params=LANGS)
def dataset(request):
    lang = request.param
    return lang, _load_pack_split(lang, "train"), _load_pack_split(lang, "dev")


def test_dataset_sizes_and_class_balance(dataset):
    lang, train, dev = dataset
    assert len(train) >= 6000 and len(dev) >= 800
    for recs in (train, dev):
        c = Counter(r.labels.type for r in recs)
        n = len(recs)
        assert abs(c["data"] / n - 0.45) < 0.01 and abs(c["action"] / n - 0.38) < 0.01
        assert abs(c["reject"] / n - 0.17) < 0.01
        rj = Counter(r.labels.reject_reason for r in recs if r.labels.type == "reject")
        assert rj["loosening"] > rj["out_of_scope"] > rj["nonsense"] > 0


def test_every_record_round_trips_through_assemble(dataset):
    lang, train, dev = dataset
    bad = [r.template_id for r in train + dev if not round_trip_ok(r)]
    assert bad == []


def test_records_are_consistent(dataset):
    lang, train, dev = dataset
    for r in train + dev:
        assert r.lang == lang
        assert r.template_id.startswith(f"{lang.upper()}-")
        if r.labels.type != "reject":
            rules = r.gold_rule if isinstance(r.gold_rule, list) else [r.gold_rule]
            assert all(g.lang == N.lang(r.text) for g in rules)  # gold lang is the router's answer
        for s in r.spans:
            assert r.text[s.start:s.end] == r.text[s.start:s.end].strip() != ""


def test_train_and_dev_share_no_templates_or_texts(dataset):
    lang, train, dev = dataset
    assert not {r.template_id for r in train} & {r.template_id for r in dev}
    assert not {r.text for r in train} & {r.text for r in dev}
    assert len({r.text for r in train}) == len(train) and len({r.text for r in dev}) == len(dev)


def test_dataset_covers_every_head_value(dataset):
    lang, train, _ = dataset
    assert {r.labels.require for r in train if r.labels.type == "action"} == set(HEADS["require"])
    assert {e for r in train if r.labels.type == "data" for e in r.labels.entity} == set(HEADS["entity"])
    assert {s.tag for r in train for s in r.spans} == {"TOOL", "TARGET", "DURATION", "TIME_START", "TIME_END",
                                                       "CUSTOM_VALUE"}


# --- Split coverage: every split sees every entity, scope, verdict, and double negation ---

SCOPES = ("all_outbound", "target_agent", "logs")


def test_pack_has_two_templates_per_required_kind(pack):
    """2+ templates for OTHER, action/target_agent, action/logs, and double-negation loosening."""
    ts = pack["templates"]
    act = lambda sc: [t for t in ts if t["labels"]["type"] == "action" and t["labels"]["scope"] == sc]  # noqa: E731
    assert len([t for t in ts if "{CUSTOM_VALUE" in t["text"]]) >= 2
    assert len(act("target_agent")) >= 2 and len(act("logs")) >= 2
    dn = [t for t in ts if "-R-LOOSE-DN-" in t["id"]]
    assert len(dn) >= 2 and all(t["labels"]["reject_reason"] == "loosening" for t in dn)


def test_split_puts_required_kinds_on_both_sides(pack):
    train, dev = G.split_templates(pack["templates"], pack["lang"])
    for side in (train, dev):
        assert any("{CUSTOM_VALUE" in t["text"] for t in side)
        assert any("-R-LOOSE-DN-" in t["id"] for t in side)
        for typ in ("data", "action"):
            assert {t["labels"]["scope"] for t in side if t["labels"]["type"] == typ} >= set(SCOPES)


@pytest.mark.parametrize("split", ["train", "dev"])
def test_every_split_has_every_entity_scope_and_double_negation(dataset, split):
    lang, train, dev = dataset
    recs = train if split == "train" else dev
    ents = {e for r in recs for e in (r.labels.entity or [])}
    assert not set(HEADS["entity"]) - ents, f"{lang}/{split} missing entities"
    for typ in ("data", "action"):
        got = {r.labels.scope for r in recs if r.labels.type == typ}
        assert got >= set(SCOPES), f"{lang}/{split} {typ} scopes: {sorted(got)}"
    assert any(s.tag == "CUSTOM_VALUE" for r in recs for s in r.spans)
    assert any("-R-LOOSE-DN-" in r.template_id for r in recs)
    verdicts = {r.labels.verdict for r in recs if r.labels.verdict}
    assert set(HEADS["verdict"]) <= verdicts, f"{lang}/{split} verdicts: {sorted(verdicts)}"


def test_pack_has_an_escalate_stratum_that_reaches_both_splits(pack):
    """2+ escalate templates in one stratum so train and dev both get one."""
    train, dev = G.split_templates(pack["templates"], pack["lang"])
    for side in (train, dev):
        assert {t["labels"]["verdict"] for t in side if t["labels"]["type"] != "reject"} >= set(HEADS["verdict"])


# --- Verdict contrast pairs: verdict is carried by the verb, not adverbs or clause shape ---

ALWAYS = {"es": r"\bsiempre\b", "ru": r"\bвсегда\b", "de": r"\b(immer|stets)\b", "fr": r"\btoujours\b", "ar": r"(دائم|دايم)"}
COND = {"es": r"\b(si|cuando|siempre que|cada vez que)\b", "ru": r"\b(если|когда|каждый раз)\b",
        "de": r"\b(wenn|falls|sobald)\b", "fr": r"\b(si|quand|lorsque|chaque fois|dès que)\b|\bqu'",
        "ar": r"(إذا|لو|عندما|كلما)"}
DENY_INF = {"es": r"\bprohibir\b", "ru": r"\bзапретить\b", "de": r"\bverbieten\b", "fr": r"\binterdire\b", "ar": r"(منع|حظر)"}
ESC_VERB = {"es": r"escal", "ru": r"эскалир|эскалац", "de": r"eskalier", "fr": r"escalad", "ar": r"صعّد|صعد|تصعيد|يُصعَّد"}


def _slot_set(text):
    return sorted(m.split("@")[0] for m in re.findall(r"\{([A-Z_]+(?:@\w+)?)\}", text))


def _esc_share(recs, rx):
    hit = [r for r in recs if r.labels.type != "reject" and re.search(rx, r.text.lower())]
    return len(hit), (sum(r.labels.verdict == "escalate" for r in hit) / len(hit) if hit else None)


def test_pack_has_contrast_pairs_that_differ_only_in_verdict(pack):
    pairs = Counter(t["pair"] for t in pack["templates"] if t.get("pair"))
    assert len(pairs) >= 10 and set(pairs.values()) == {2}
    by, loose = {}, {}
    for t in pack["templates"]:
        if t.get("pair"):
            key = "loosening" if t["labels"]["type"] == "reject" else t["labels"]["verdict"]
            by.setdefault(t["pair"], {})[key] = t
    for pid in [p for p, m in by.items() if "loosening" in m]:
        loose[pid] = by.pop(pid)
    assert len(by) >= 10 and len(loose) >= 2  # deny/escalate pairs, and deny/loosening pairs on one stem
    for pid, m in loose.items():
        assert set(m) == {"deny", "loosening"} and m["loosening"]["labels"]["reject_reason"] == "loosening", pid
        assert set(_slot_set(m["loosening"]["text"])) <= set(_slot_set(m["deny"]["text"])), pid
    for pid, m in by.items():
        assert set(m) == {"deny", "escalate"}, pid
        strip = lambda lb: {k: v for k, v in lb.items() if k != "verdict"}  # noqa: E731
        assert strip(m["deny"]["labels"]) == strip(m["escalate"]["labels"]), pid
        assert _slot_set(m["deny"]["text"]) == _slot_set(m["escalate"]["text"]), pid
        assert m["deny"]["style"] == m["escalate"]["style"]
    texts = [t["text"] for t in pack["templates"] if t.get("pair") and t["labels"]["verdict"] == "deny"]
    assert any(re.search(ALWAYS[pack["lang"]], x.lower()) for x in texts)
    assert any(re.search(COND[pack["lang"]], x.lower()) for x in texts)
    assert any(re.search(DENY_INF[pack["lang"]], x.lower()) for x in texts)


def test_split_keeps_pairs_and_skeletons_together(pack):
    from parser.datagen.generate import skeleton

    train, dev = G.split_templates(pack["templates"], pack["lang"])
    side = {t["id"]: "train" for t in train} | {t["id"]: "dev" for t in dev}
    assert len(side) == len(pack["templates"])
    pair_sides = {}
    for t in pack["templates"]:
        if t.get("pair"):
            pair_sides.setdefault(t["pair"], set()).add(side[t["id"]])
    assert all(len(s) == 1 for s in pair_sides.values())
    assert any(s == {"dev"} for s in pair_sides.values())  # dev tests whole pairs
    assert not {skeleton(t["text"]) for t in train} & {skeleton(t["text"]) for t in dev}


def test_no_span_masked_dev_train_twin(dataset):
    """No dev record shares a span-masked skeleton with any train record."""
    lang, train, dev = dataset

    def mask(r):
        t, cur, out = r.text, 0, []
        for sp in sorted(r.spans, key=lambda s: s.start):
            if sp.start >= cur:
                out += [t[cur:sp.start], f"<{sp.tag}>"]
                cur = sp.end
        out.append(t[cur:])
        return re.sub(r"\s+", " ", re.sub(r"[^\w\s<>א-ת]", " ", "".join(out).lower())).strip()

    seen = {mask(r) for r in train}
    assert not sorted({r.template_id for r in dev if mask(r) in seen})


@pytest.mark.parametrize("split", ["train", "dev"])
def test_deny_escalate_balance(dataset, split):
    lang, train, dev = dataset
    recs = [r for r in (train if split == "train" else dev) if r.labels.type != "reject"]
    share = sum(r.labels.verdict == "escalate" for r in recs) / len(recs)
    assert 0.15 <= share <= 0.35, f"{lang}/{split} escalate share {share:.1%}"


def test_adverbs_and_clause_shape_do_not_predict_verdict(dataset):
    """In train, 'always' and if/when clauses appear with both verdicts at near-even rates; the verbs decide."""
    lang, train, _ = dataset
    for name, rx in (("always", ALWAYS[lang]), ("conditional", COND[lang])):
        n, esc = _esc_share(train, rx)
        assert n >= 100 and 0.30 <= esc <= 0.70, f"{lang}: {name} -> {n} records, {esc:.0%} escalate"
    n, esc = _esc_share(train, DENY_INF[lang])
    assert n >= 20 and esc == 0, f"{lang}: prohibit infinitive {n} records, {esc:.0%} escalate"
    n, esc = _esc_share(train, ESC_VERB[lang])
    assert n >= 100 and esc == 1, f"{lang}: escalate verb {n} records, {esc:.0%} escalate"


ESC_INF = {"es": r"^escalar\b", "ru": r"^(эскалировать|передавать на эскалацию)", "de": r"(^eskalieren sie\b|\bimmer eskalieren\b)",
           "fr": r"(^escalader\b|\btoujours escalader\b)", "ar": r"^(تصعيد|يجب تصعيد)"}
DENY_HEAD = {"es": r"^(prohibir|prohibido|bloquear)\b", "ru": r"^(запретить|запрещено|блокировать|нельзя|всегда блокировать)",
             "de": r"^(verbieten sie|verboten|immer blockieren|den agenten)", "fr": r"^(interdire|interdit|bloquer|toujours (interdire|bloquer))",
             "ar": r"^(يُمنع|ممنوع|احظر|حظر|منع)"}


def test_pack_has_directive_heads_for_both_verdicts(pack):
    """Sentence-initial infinitive / participle / polite-imperative directives exist for deny AND escalate,
    plus human_approval and step_up_auth pairs (passive / modal) with both verdicts."""
    lang, ts = pack["lang"], [t for t in pack["templates"] if t["labels"]["type"] != "reject"]
    low = lambda t: t["text"].lower()  # noqa: E731
    assert sum(bool(re.search(DENY_HEAD[lang], low(t))) for t in ts if t["labels"]["verdict"] == "deny") >= 3
    assert sum(bool(re.search(ESC_INF[lang], low(t))) for t in ts if t["labels"]["verdict"] == "escalate") >= 2
    for req in ("human_approval", "step_up_auth"):
        got = {t["labels"]["verdict"] for t in ts if t.get("pair") and t["labels"]["require"] == req}
        assert got == {"deny", "escalate"}, (lang, req)
    assert {t["labels"]["verdict"] for t in ts if t.get("pair") and t["labels"]["scope"] == "logs"} == {"deny", "escalate"}
