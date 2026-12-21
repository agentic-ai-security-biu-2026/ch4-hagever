"""Synthetic training records (parser.schema.Record) for runtime language packs (ru, ar, de, fr, es).

  python -m parser.datagen.generate_lang_pack --lang ru --n-train 6000 --n-dev 800 --out data/lang_packs/ru
  python -m parser.datagen.generate_lang_pack --lang all --out data/lang_packs
  python -m parser.datagen.generate_lang_pack --lang all --check 20     # instantiate each template 20x, report only

Templates: parser/datagen/lang_packs/<lang>.yaml (groups of texts sharing one labels shorthand, as in v3).
gold_rule is what parser.assemble.assemble() builds from labels + spans, so the round trip is exact by
construction. Each record is also checked against what its template DECLARES (entities, scope, target, tool,
require, within_s, window direction): a normalizer that misreads a phrase raises GoldError instead of
writing a wrong label. Record.lang is the pack language; gold_rule.lang is whatever N.lang() says (the
LoRA router), so the round trip stays exact and router misses are reported, not hidden. Template split: stratified ~20% dev per rule kind, so dev measures unseen templates.
Tool names: real English ids (core + AgentDojo, MIT, Copyright (c) 2024 ETH Zurich, Debenedetti et al.).
"""
from __future__ import annotations

import argparse
import hashlib
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from parser import normalize as N
from parser.assemble import assemble
from parser.datagen import banks_v4 as B4
from parser.datagen.generate import _v3_labels, round_trip_ok, skeleton
from parser.labels import HEADS
from parser.schema import Labels, Record, Span

PACK_DIR = Path(__file__).resolve().parent / "lang_packs"
LANGS = ["ru", "ar", "de", "fr", "es"]
SLOT_RE = re.compile(r"(\{[A-Z0-9_]+(?:@[A-Za-z_]+)?\})")
CORE_TOOLS = ["wire_transfer", "send_mail", "shell_exec", "delete_file", "upload_files", "git_push", "run_sql",
              "export_customers", "http_post", "install_package", "transfer_funds", "drop_table"]
TOOLS = {"core": CORE_TOOLS, "dojo": B4.ALL_IDS, "money": ["wire_transfer", "transfer_funds", *B4.DOJO["bank_write"]],
         "outbound": ["send_mail", "upload_files", "http_post", "git_push", *B4.TOOLS["dojo_outbound"]],
         "destructive": ["delete_file", "drop_table", "shell_exec", *B4.TOOLS["dojo_destructive"]],
         "code_exec": ["python_exec", "run_python", "shell_exec", "bash", "execute_code", "run_script"],
         "extapi": ["external API", "external APIs", "external (non-allowlisted) APIs", "non-allowlisted APIs"]}
TOOLS["any"] = sorted(set(TOOLS["core"] + TOOLS["dojo"]))
TARGETS_EN = ["marketing", "finance", "billing", "support", "sales", "hr", "analytics", "research", "billing-bot",
              "crm_sync"]
WINDOWS = [("09:00", "18:00"), ("08:00", "17:00"), ("14:00", "16:00"), ("22:00", "06:00"), ("07:30", "19:30"),
           ("10:00", "12:00"), ("20:00", "23:00"), ("13:00", "15:30"), ("06:00", "22:00")]
MIX = {"data": 0.45, "action": 0.38, "reject": 0.17}
CASUAL = 0.30  # share of casual-style records inside a kind that has both styles
PREFIX_P = 0.20  # formal laws (and formal rejects) sometimes carry a policy label ("Regel:", "Правило:")
REJECT_MIX = {"loosening": 0.45, "out_of_scope": 0.35, "nonsense": 0.20}
DEV_FRAC = 0.20


class GoldError(ValueError):
    """A record whose assembled rule differs from what its template declares."""


def load_pack(lang: str) -> dict:
    doc = yaml.safe_load((PACK_DIR / f"{lang}.yaml").read_text(encoding="utf-8"))
    if doc["lang"] != lang:
        raise ValueError(f"{lang}.yaml declares lang {doc['lang']!r}")
    bad = set(doc["banks"]["entity"]) - set(HEADS["entity"])
    if bad:
        raise ValueError(f"{lang}: entities not in parser/labels.py: {sorted(bad)}")
    templates = []
    for g in doc["groups"]:
        labels = _v3_labels(g["labels"])
        for i, text in enumerate(g["texts"], 1):
            templates.append({"id": f"{lang.upper()}-{g['id']}-{i:02d}", "lang": lang, "style": g["style"],
                              "labels": labels, "win": g.get("win"), "text": text.strip()})
    # Contrast pairs: one frame, two variants, so only the verdict verb tells them apart.
    # variants: [deny, escalate] (default), or [deny, loosening] ("Prohibir X" vs "Levantar la prohibición de X").
    for g in doc.get("pairs", []):
        variants = g.get("variants", ["deny", "escalate"])
        if "{v}" not in g["labels"] or variants not in (["deny", "escalate"], ["deny", "loosening"]):
            raise ValueError(f"{lang}: pair group {g['id']} needs a {{v}} label and variants deny+escalate|loosening")
        for i, pair in enumerate(g["texts"], 1):
            if not (isinstance(pair, list) and len(pair) == 2):
                raise ValueError(f"{lang}: pair {g['id']}-{i:02d} must be [{variants[0]} text, {variants[1]} text]")
            pid = f"{lang.upper()}-{g['id']}-{i:02d}"
            for variant, text in zip(variants, pair):
                labels = "reject loosening" if variant == "loosening" else g["labels"].replace("{v}", variant)
                templates.append({"id": f"{pid}-{variant[0].upper()}", "lang": lang, "style": g["style"],
                                  "labels": _v3_labels(labels), "win": g.get("win"), "text": text.strip(),
                                  "pair": pid})
    ids = [t["id"] for t in templates]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{lang}: duplicate template ids")
    return {"lang": lang, "banks": doc["banks"], "templates": templates}


def _kind(t: dict) -> tuple:
    """Split stratum: (type, has CUSTOM_VALUE, scope, require or reject reason, has slots,
    double-negation loosening, verdict).
    A stratum with 2+ templates puts one or more in dev, so dev sees OTHER, every scope and every gate
    the pack has twice. Fixed and parametric texts split apart."""
    lb = t["labels"]
    return (lb["type"], "{CUSTOM_VALUE" in t["text"], lb["scope"],
            lb["require"] if lb["type"] == "action" else lb["reject_reason"] if lb["type"] == "reject" else "-",
            bool(SLOT_RE.search(t["text"])), "-R-LOOSE-DN-" in t["id"],  # ensure double negation reaches dev too
            lb["verdict"])  # escalate strata with 2+ templates reach dev; singletons stay in train


def _units(templates: list[dict]) -> list[list[dict]]:
    """Split units: a deny/escalate pair, plus every template sharing a skeleton() with it, moves as one."""
    parent = {t["id"]: t["id"] for t in templates}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    first: dict[str, str] = {}
    for t in templates:
        for key in (f"pair:{t['pair']}" if t.get("pair") else None, f"skel:{skeleton(t['text'])}"):
            if key is None:
                continue
            if key in first:
                parent[find(t["id"])] = find(first[key])
            else:
                first[key] = t["id"]
    groups: dict[str, list[dict]] = defaultdict(list)
    for t in templates:
        groups[find(t["id"])].append(t)
    return [sorted(g, key=lambda t: t["id"]) for g in groups.values()]


def _unit_kind(unit: list[dict]) -> tuple:
    if any(t.get("pair") for t in unit):  # pairs form their own strata, so dev gets whole contrast pairs
        return _kind(next(t for t in unit if t["labels"]["verdict"] == "deny"))[:-1] + ("pair",)
    return _kind(unit[0])


def split_templates(templates: list[dict], lang: str) -> tuple[list[dict], list[dict]]:
    """~20% of each rule kind goes to dev (at least one when the kind has 2+ units).
    A unit is a deny/escalate pair or a group of templates with one skeleton: it never straddles the split."""
    rng = random.Random(f"split-{lang}")
    strata: dict[tuple, list[list[dict]]] = defaultdict(list)
    for unit in _units(templates):
        strata[_unit_kind(unit)].append(unit)
    train, dev = [], []
    for key in sorted(strata, key=str):
        units = sorted(strata[key], key=lambda u: u[0]["id"])
        rng.shuffle(units)
        k = 0 if len(units) < 2 else max(1, round(DEV_FRAC * len(units)))
        dev += [t for u in units[:k] for t in u]
        train += [t for u in units[k:] for t in u]
    return train, dev


def _expected_hours(win: str | None, window: tuple[str, str] | None):
    if win == "business" or (win is None and window is None):
        return ("08:00", "18:00", True) if win == "business" else None
    if window is None:
        raise GoldError(f"win={win!r} needs TIME_START/TIME_END slots")
    return (*window, False) if win == "allow" else (window[1], window[0], False)


def instantiate(t: dict, banks: dict, rng: random.Random) -> Record:
    lb, casual = t["labels"], t["style"] == "casual"
    parts, spans, entities = [], [], []
    expect = {"custom": None, "target": None, "tool": None, "within": None}
    window = dur = None
    for tok in SLOT_RE.split(t["text"]):
        if not tok.startswith("{"):
            parts.append(tok)
            continue
        name, _, cat = tok[1:-1].partition("@")
        tag, wrap, pos = None, "", len("".join(parts))
        if name.startswith("ENTITY"):
            pool = [e for e in banks["entity"] if e not in entities and e != "OTHER"]
            ent = cat or rng.choice(pool)
            val = rng.choice(banks["entity"][ent])
            entities.append(ent)
        elif name == "CUSTOM_VALUE":
            val, tag = rng.choice(banks["custom"]), "CUSTOM_VALUE"
            entities.append("OTHER")
        elif name == "TARGET":
            local = cat == "local" or (cat != "en" and rng.random() < 0.5)
            val, tag = rng.choice(banks["target"] if local else TARGETS_EN), "TARGET"
            wrap = "`" if val.isascii() and rng.random() < 0.3 else ""
        elif name == "TOOL":
            val, tag = rng.choice(banks["tool_local"] if cat == "local" else TOOLS[cat or "any"]), "TOOL"
            wrap = "`" if "_" in val and rng.random() < 0.35 else ""
        elif name == "DURATION":
            dur = dur or rng.choice(banks["duration"])
            val, tag = dur[0], "DURATION"
        elif name == "JUNK":  # nonsense filler: 1 pseudo-word from the pack alphabet
            val = "".join(rng.choice(banks["alphabet"]) for _ in range(rng.randint(3, 8)))
        elif name in ("TIME_START", "TIME_END"):
            window = window or rng.choice(WINDOWS)
            val, tag = window[0 if name == "TIME_START" else 1], name
        else:
            raise ValueError(f"{t['id']}: unknown slot {tok}")
        if tag:
            spans.append((tag, pos + len(wrap), pos + len(wrap) + len(val)))
        parts.append(wrap + val + wrap)
    text = "".join(parts)
    if t["style"] == "formal" and lb["reject_reason"] != "nonsense" and rng.random() < PREFIX_P:
        pre = rng.choice(banks["prefix"]) + " "
        text, spans = pre + text, [(g, s + len(pre), e + len(pre)) for g, s, e in spans]
    if casual and text.lower() != text and len(text.lower()) == len(text) and rng.random() < 0.3:
        text = text.lower()
    if casual and text[-1:] in ".!" and rng.random() < 0.3 and all(e < len(text) for _, _, e in spans):
        text = text[:-1].rstrip()
    if text != text.strip():
        raise GoldError(f"{t['id']}: outer whitespace")
    got = {tag: text[s:e] for tag, s, e in reversed(spans)}  # first occurrence wins
    if lb["type"] == "reject":
        spans = []  # rejects carry no spans (as in v3)
    entities = sorted(set(entities), key=HEADS["entity"].index)
    labels = Labels(type=lb["type"], reject_reason=lb["reject_reason"], verdict=lb["verdict"],
                    entity=entities if lb["type"] == "data" else None, scope=lb["scope"], require=lb["require"])
    res = assemble(text, labels.model_dump(), [{"start": s, "end": e, "tag": g} for g, s, e in spans])
    _check(t, res, entities, got, dur, _expected_hours(t["win"], window) if lb["type"] != "reject" else None)
    gold = res.rejected if res.rejected else res.rules[0]
    return Record(text=text, lang=t["lang"], template_id=t["id"],  # the true language; gold_rule.lang is N.lang()
                  style=t["style"], labels=labels, spans=[Span(start=s, end=e, tag=g) for g, s, e in spans],
                  gold_rule=gold)


def _check(t: dict, res, entities: list[str], got: dict, dur, hrs) -> None:
    lb, tid = t["labels"], t["id"]
    if lb["type"] == "reject":
        if not res.rejected or res.rejected.reason != lb["reject_reason"]:
            raise GoldError(f"{tid}: expected reject {lb['reject_reason']}")
        return
    if not res.rules or len(res.rules) != 1:
        raise GoldError(f"{tid}: expected one rule, got {res.rules or res.rejected}")
    r = res.rules[0]
    want = {"verdict": lb["verdict"], "scope": lb["scope"],
            "target": N.target(got["TARGET"]) if lb["scope"] == "target_agent" else None,
            "allowed_hours": hrs[:2] if hrs else None, "assumed": hrs[2] if hrs else False}
    if lb["type"] == "data":
        want |= {"entities": entities, "custom_value": got.get("CUSTOM_VALUE")}
    else:
        if lb["require"] == "time_window" and hrs is None:
            want |= {"allowed_hours": N.BUSINESS_HOURS, "assumed": True}
        want |= {"require": lb["require"], "tool": N.tool_name(got["TOOL"]) if "TOOL" in got else None,
                 "within_s": dur[1] if dur else None}
    diff = {k: (getattr(r, k), v) for k, v in want.items() if getattr(r, k) != v}
    if diff:
        raise GoldError(f"{tid}: {diff} in {r.nl!r}")


def quotas(n: int) -> dict[str, int]:
    """Exact records per kind: data / action / each reject reason (largest remainder)."""
    w = {"data": MIX["data"], "action": MIX["action"], **{r: MIX["reject"] * v for r, v in REJECT_MIX.items()}}
    q = {k: int(n * v) for k, v in w.items()}
    for k in sorted(w, key=lambda k: n * w[k] - q[k], reverse=True)[: n - sum(q.values())]:
        q[k] += 1
    return q


def sample(templates: list[dict], banks: dict, n: int, rng: random.Random, avoid: set[str]) -> list[Record]:
    """Fill each kind's quota with unique texts; ~CASUAL of a kind is casual when it has both styles."""
    by_kind: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for t in templates:
        key = t["labels"]["type"] if t["labels"]["type"] != "reject" else t["labels"]["reject_reason"]
        by_kind[key][t["style"]].append(t)
    out, seen = [], set(avoid)
    for kind, quota in quotas(n).items():
        styles = by_kind.get(kind)
        if not styles:
            raise RuntimeError(f"no templates for {kind}")
        # Every template once first (when the quota allows), so each stratum in the split shows up in the data.
        first = sorted((t for ts in styles.values() for t in ts), key=lambda t: t["id"])
        rng.shuffle(first)
        first = first[:quota]
        got, tries = 0, 0
        while got < quota:
            tries += 1
            if tries > quota * 50 + 200:
                raise RuntimeError(f"{kind}: only {got}/{quota} unique records; add templates or bank values")
            style = ("casual" if rng.random() < CASUAL else "formal") if len(styles) == 2 else next(iter(styles))
            rec = instantiate(first.pop(0) if first else rng.choice(styles[style]), banks, rng)
            if rec.text not in seen:
                seen.add(rec.text)
                out.append(rec)
                got += 1
    rng.shuffle(out)
    return out


def write_jsonl(path: Path, records: list[Record]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(r.model_dump_json() + "\n" for r in records)
    path.write_text(body, encoding="utf-8")
    return hashlib.sha256(body.encode()).hexdigest()


def stats(records: list[Record]) -> str:
    c = Counter(r.labels.type for r in records)
    rj = Counter(r.labels.reject_reason for r in records if r.labels.type == "reject")
    n = len(records)
    return (f"n={n} " + " ".join(f"{k}={100 * v / n:.1f}%" for k, v in sorted(c.items()))
            + f" | reject: {dict(rj)} | formal={100 * sum(r.style == 'formal' for r in records) / n:.1f}%"
            + f" | lang_router agrees: {100 * detect_rate(records):.1f}%")


def detect_rate(records: list[Record]) -> float:
    """Share of records where parser.normalize.lang() (the LoRA router) finds the pack's language."""
    return sum(N.lang(r.text) == r.lang for r in records) / max(1, len(records))


def check(lang: str, k: int) -> list[str]:
    """Instantiate every template k times; return the GoldError messages (empty = pack is consistent)."""
    pack, errors = load_pack(lang), []
    rng = random.Random(f"check-{lang}")
    for t in pack["templates"]:
        for _ in range(k):
            try:
                rec = instantiate(t, pack["banks"], rng)
                if not round_trip_ok(rec):
                    raise GoldError(f"{t['id']}: round trip")
            except GoldError as e:
                errors.append(str(e))
                break
    return errors


def generate(lang: str, n_train: int, n_dev: int, out: Path, seed: int = 0) -> dict:
    pack = load_pack(lang)
    train_t, dev_t = split_templates(pack["templates"], lang)
    rng = random.Random(f"{seed}-{lang}")
    train = sample(train_t, pack["banks"], n_train, rng, set())
    dev = sample(dev_t, pack["banks"], n_dev, rng, {r.text for r in train})
    bad = sum(not round_trip_ok(r) for r in train + dev)
    if bad:
        raise GoldError(f"{lang}: {bad} records fail the assemble round trip")
    info = {"lang": lang, "templates": len(pack["templates"]), "train_templates": len(train_t),
            "dev_templates": len(dev_t), "train": len(train), "dev": len(dev),
            "train_sha256": write_jsonl(out / "train.jsonl", train), "dev_sha256": write_jsonl(out / "dev.jsonl", dev)}
    print(f"[{lang}] templates {info['templates']} (train {len(train_t)} / dev {len(dev_t)})")
    print(f"[{lang}] train {stats(train)}\n[{lang}] dev   {stats(dev)}")
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lang", required=True, choices=LANGS + ["all"])
    ap.add_argument("--n-train", type=int, default=6000)
    ap.add_argument("--n-dev", type=int, default=800)
    ap.add_argument("--out", type=Path, default=Path("data/lang_packs"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", type=int, metavar="K", help="only instantiate each template K times and report")
    a = ap.parse_args(argv)
    langs = LANGS if a.lang == "all" else [a.lang]
    if a.check:
        errs = {lang: check(lang, a.check) for lang in langs}
        for lang, es in errs.items():
            print(f"[{lang}] {len(load_pack(lang)['templates'])} templates, {len(es)} failing")
            for e in es:
                print("   ", e)
        return 1 if any(errs.values()) else 0
    for lang in langs:
        out = a.out / lang if a.lang == "all" or a.out.name != lang else a.out
        generate(lang, a.n_train, a.n_dev, out, a.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
