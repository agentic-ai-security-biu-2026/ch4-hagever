"""Closed label vocabularies. Single source of truth: import, never redefine."""

HEADS = {
    "type": ["data", "action", "reject"],
    "reject_reason": ["none", "loosening", "out_of_scope", "nonsense"],
    "verdict": ["deny", "escalate"],
    "entity": ["CREDIT_CARD", "PHONE_NUMBER", "EMAIL_ADDRESS", "PERSON", "LOCATION",
               "HOME_ADDRESS", "IL_ID", "IBAN_CODE", "PII", "OTHER"],
    "scope": ["all_outbound", "target_agent", "logs", "n/a"],
    "require": ["none", "human_approval", "step_up_auth", "time_window",
                "approval_flag", "review_before_enable", "code_scan", "session_revoke"],
}
MULTI_LABEL = {"entity"}  # sigmoid + BCE; every other head is softmax + CE

# Heads trained/scored for each rule type; the rest are masked with IGNORE_INDEX.
APPLIES = {
    "data": ["type", "reject_reason", "verdict", "entity", "scope"],
    "action": ["type", "reject_reason", "verdict", "scope", "require"],  # scope: n/a, all_outbound or target_agent
    "reject": ["type", "reject_reason"],
}

SPAN_TAGS = ["TOOL", "TARGET", "DURATION", "TIME_START", "TIME_END", "CUSTOM_VALUE"]
BIO = ["O"] + [f"{p}-{t}" for t in SPAN_TAGS for p in "BI"]

HEAD2ID = {h: {c: i for i, c in enumerate(cs)} for h, cs in HEADS.items()}
BIO2ID = {t: i for i, t in enumerate(BIO)}
IGNORE_INDEX = -100


def bio_spans(tags: list[int]) -> set[tuple[str, int, int]]:
    """Token BIO ids -> {(tag, first_tok, last_tok)}. An I- without a B- starts a span."""
    spans, cur = set(), None
    for i, t in enumerate([*tags, BIO2ID["O"]]):
        name = BIO[t] if t != IGNORE_INDEX else "O"
        if cur and (name == "O" or name.startswith("B-") or name[2:] != cur[0]):
            spans.add((cur[0], cur[1], i - 1))
            cur = None
        if name != "O" and cur is None:
            cur = (name[2:], i)
    return spans
