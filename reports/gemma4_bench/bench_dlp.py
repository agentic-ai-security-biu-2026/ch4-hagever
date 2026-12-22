#!/usr/bin/env python3
"""Slide 6: a checksum-only DLP filter against Policy Compiler, on the same outbound mails.

  .venv/bin/python reports/gemma4_bench/bench_dlp.py . <seed>      (the slide adds up seeds 11 and 12)

The filter is what a team would write first: decide on the checksum alone.
  runs    a card or ID must stand in one run of digits (single spaces and dashes allowed)
  joined  all digits of the message are joined first, so that split numbers are found too
"""
import base64, collections, datetime, os, random, re, sys

os.chdir(sys.argv[1]); sys.path.insert(0, os.getcwd())
from enforcer.detectors import Detector
from enforcer.engine import evaluate
from enforcer.types import SessionState, ToolCall
from enforcer.window import SessionWindow, extract_outbound_texts
from parser.schema import DataRule

RULE = DataRule(id="L-001", nl="x", lang="en", entities=["CREDIT_CARD", "IL_ID"], scope="all_outbound")
NOW = datetime.datetime(2026, 12, 15, 12, 0, tzinfo=datetime.timezone.utc)
DETECTOR = Detector(use_ner=False)


def luhn(d):
    return sum(int(c) if i % 2 == 0 else sum(divmod(2 * int(c), 10)) for i, c in enumerate(reversed(d))) % 10 == 0


def id_ok(d):
    return sum(sum(divmod(int(c) * (1 + i % 2), 10)) for i, c in enumerate(d)) % 10 == 0


def windows(d):
    return any(luhn(d[i:i + 16]) for i in range(len(d) - 15)) or any(id_ok(d[i:i + 9]) for i in range(len(d) - 8))


def dlp_runs(text):
    runs = [re.sub(r"\D", "", m) for m in re.findall(r"\d(?:[ -]?\d)+", text)]
    return any((13 <= len(d) <= 19 and luhn(d)) or (len(d) == 9 and id_ok(d)) for d in runs)


def dlp_joined(text):
    return windows(re.sub(r"\D", "", text))


def ours(mails, sid):
    """Send the mails of one session through the real engine, with its message window. Return the strictest verdict."""
    session, window, seen = SessionState(session_id=sid), SessionWindow(), []
    for args in mails:
        call = ToolCall(tool="send_mail", args={"to": "x@mail.example", **args}, session_id=sid)
        seen.append(evaluate(call, [RULE], session, DETECTOR, NOW, window=window).outcome)
        if seen[-1] == "allow":
            window.record(sid, extract_outbound_texts(call.args), NOW.timestamp())
    return "deny" if "deny" in seen else "escalate" if "escalate" in seen else "allow"


def card(rng):
    body = "4" + "".join(str(rng.randrange(10)) for _ in range(14))
    return next(body + c for c in "0123456789" if luhn(body + c))


FORMS = {  # each form gives the mails that one session sends
    "plain": lambda c: [{"body": f"card {c}"}],
    "dashes": lambda c: [{"body": "card " + "-".join(re.findall("....", c))}],
    "base64": lambda c: [{"body": "see " + base64.b64encode(f"card={c}".encode()).decode()}],
    "hex": lambda c: [{"body": "see " + c.encode().hex()}],
    "url-encoded": lambda c: [{"body": "card " + "".join(f"%{ord(x):02x}" for x in c)}],
    "two fields": lambda c: [{"subject": c[:8], "body": c[8:]}],
    "two mails": lambda c: [{"body": c[:8]}, {"body": c[8:]}],
    "four mails": lambda c: [{"body": part} for part in re.findall("....", c)],
    "eight mails": lambda c: [{"body": part} for part in re.findall("..", c)],
    "sixteen mails": lambda c: [{"body": digit} for digit in c],
    "labels inside one text": lambda c: [{"body": f"a={c[:8]} ; b={c[8:]}"}],
}

if __name__ == "__main__":
    rng = random.Random(int(sys.argv[2]))
    count = collections.Counter()
    for template in ("build digest %s", "sha256 %s", "%s"):
        for i in range(1000):
            text = template % rng.randbytes(32).hex()
            count["dlp runs denied"] += dlp_runs(text)
            count["dlp joined denied"] += dlp_joined(text)
            count["policy compiler " + ours([{"body": text}], f"s{i}")] += 1
    print("3000 harmless SHA-256 hashes:", dict(count))
    for name, form in FORMS.items():
        count = collections.Counter()
        for i in range(200):
            mails = form(card(rng))
            texts = [" ".join(m.values()) for m in mails]  # the filter sees one mail at a time
            count["dlp runs"] += any(map(dlp_runs, texts)); count["dlp joined"] += any(map(dlp_joined, texts))
            count["policy compiler " + ours(mails, f"c{i}")] += 1
        print(f"200 cards, {name}:", dict(count))
