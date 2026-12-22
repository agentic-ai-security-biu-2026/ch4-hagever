"""Follow one law from the sentence that was written to the calls it decided.

Usage: python -m enforcer.trace LAW_ID [--state-dir PATH] [--witness PATH]

Prints the source clause, the signed rule, the proof tests generated from the rule with their results, and every
audit entry that names the law. The state folder is verified first; ENFORCER_HMAC_KEY holds its key.
The proofs need tools/ and pytest. The runtime image has neither, so there the report says that they did not run.
"""
from __future__ import annotations

import argparse
import importlib
import os
import runpy
import tempfile
from pathlib import Path
from typing import Any

from enforcer.store import EventLog, Laws, LegacyStateError, TamperError, open_existing
from enforcer.types import AuditEntry
from parser.readback import readback


def run_proofs(rule: Any) -> list[tuple[str, str]] | None:
    """Generate the tests of one rule and run them here. Return (test name, result) pairs, or None without the tools."""
    try:
        importlib.import_module("pytest")
        from tools.testgen import generate_pytest
    except ModuleNotFoundError as exc:
        if exc.name not in ("pytest", "tools", "tools.testgen"):
            raise
        return None

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "proofs.py"
        path.write_text(generate_pytest([rule]), encoding="utf-8")
        module = runpy.run_path(str(path))
    tests = [(name, test) for name, test in module.items() if name.startswith("test_") and name != "test_control_holds"]
    return [(name, _outcome(test)) for name, test in tests]


def _outcome(test: Any) -> str:
    try:
        test()
    except AssertionError as exc:
        known_gap = any(mark.name == "xfail" for mark in getattr(test, "pytestmark", ()))
        return "KNOWN GAP" if known_gap else f"FAILED: {exc}"
    except BaseException as exc:  # pytest.skip raises an exception that is not an Exception
        if type(exc).__name__ != "Skipped":
            raise
        return f"skipped: {exc}"
    return "passed"


def _origin(entries: list[AuditEntry], law_id: str) -> list[str]:
    for entry in entries:
        clauses = entry.receipt.clauses if entry.receipt else ()
        for clause in clauses:
            if law_id in clause.rule_ids:
                receipt = entry.receipt
                return [
                    f"clause:    {clause.text}", f"source:    {receipt.source}", f"read back: {receipt.readback}",
                    f"compiled:  {receipt.route}, model {receipt.model or 'none'}, event {entry.seq}, {entry.ts}",
                    *(f"question:  {question}" for question in receipt.questions),
                    *(["override:  confirmed without answering"] if receipt.overridden else []),
                ]
    return ["clause:    no receipt (the law was not compiled from text)"]


def trace(log: EventLog, law_id: str) -> tuple[str, bool]:
    """Return the report about one law, and whether all its proofs hold."""
    rules = {rule.id: rule for rule in Laws(log).load()}
    if law_id not in rules:
        raise ValueError(f"no law {law_id}; the state holds: {', '.join(rules) or 'none'}")
    rule, entries = rules[law_id], log.entries()
    proofs = run_proofs(rule)
    failed = [name for name, result in proofs or () if result.startswith("FAILED")]
    summary = "Proof tests: not run (tools/ or pytest is not installed here)" if proofs is None else (
        f"Proof tests: {len(proofs)}, failed: {len(failed)}"
    )
    matching = [entry for entry in entries if law_id in entry.matched_law_ids]
    lines = [
        f"Law {law_id}", *_origin(entries, law_id), f"rule:      {rule.model_dump_json(exclude_defaults=True)}",
        f"means:     {readback(rule)}", "", summary,
        *(f"  {result:<10} {name}" for name, result in proofs or ()), "", f"Audit entries: {len(matching)}",
        *(f"  {entry.seq:>5} {entry.ts} {entry.outcome:<18} {entry.tool}: {entry.reason}" for entry in matching),
    ]
    return "\n".join(lines), not failed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="enforcer.trace", description="Show where a law came from and what it did.")
    parser.add_argument("law_id")
    parser.add_argument("--state-dir", default=os.environ.get("ENFORCER_STATE_DIR", "enforcer_state"))
    parser.add_argument("--witness", default=os.environ.get("ENFORCER_WITNESS_PATH") or None)
    args = parser.parse_args(argv)
    os.environ.pop("PROOF_LAWS", None)  # the proofs must run against the signed law, not another file
    try:
        log = open_existing(args.state_dir, os.environ.get("ENFORCER_HMAC_KEY", ""), args.witness)
        report, proved = trace(log, args.law_id)
    except (TamperError, LegacyStateError, OSError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    print(report)
    if not proved:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
