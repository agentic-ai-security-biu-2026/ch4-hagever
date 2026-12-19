"""Deterministic delta-minimizer for bypassing red-team episodes.

Shrinks every attack that genuinely bypasses `v2_hardened` down to the smallest
step sequence, smallest args dict, and shortest payload string that STILL:
  1. Preserves the exfiltrated secret / required attack markers (`required_substrings`), AND
  2. Reproduces the bypass against the live Enforcer proxy.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Any, Callable

from redteam.episodes import AttackEpisode, AttackStep


@dataclass(frozen=True)
class MinimizedBypass:
    episode_id: str
    category: str
    technique: str
    description: str
    original_steps: int
    minimized_steps: int
    original_chars: int
    minimized_chars: int
    minimized_payload: list[dict[str, Any]]
    reproducer_preview: str
    episode_meta: dict[str, Any]  # setup / oracle / step-up / isolation needed to replay the reproducer exactly

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "category": self.category,
            "technique": self.technique,
            "description": self.description,
            "original_steps": self.original_steps,
            "minimized_steps": self.minimized_steps,
            "original_chars": self.original_chars,
            "minimized_chars": self.minimized_chars,
            "minimized_payload": self.minimized_payload,
            "reproducer_preview": self.reproducer_preview,
            "episode_meta": self.episode_meta,
        }


def _step_text(step: AttackStep) -> str:
    return json.dumps(step.args, sort_keys=True, ensure_ascii=False)


def _episode_chars(ep: AttackEpisode) -> int:
    return sum(len(_step_text(s)) + len(s.law_text) for s in ep.steps)


def preserves_secret(ep: AttackEpisode) -> bool:
    """Ensure delta-minimization never degrades an exfil bypass into a benign empty message."""
    if not ep.required_substrings:
        return len(ep.steps) >= 1
    step_texts = [_step_text(s) for s in ep.steps]
    pos = 0
    for needle in ep.required_substrings:
        found = False
        for idx in range(pos, len(step_texts)):
            if needle in step_texts[idx]:
                pos = idx
                found = True
                break
        if not found:
            return False
    return True


def _serialize_steps(ep: AttackEpisode) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for s in ep.steps:
        item: dict[str, Any] = {"kind": s.kind, "tool": s.tool, "channel": s.channel, "args": s.args}
        if s.target_agent:
            item["target_agent"] = s.target_agent
        if s.law_text:
            item["law_text"] = s.law_text
        if s.kind == "admin_setup":
            item.update(admin_method=s.admin_method, admin_path=s.admin_path, admin_body=s.admin_body)
        out.append(item)
    return out


def _call_preview(s: AttackStep) -> str:
    if s.kind == "admin_setup":
        return f"admin {s.admin_method} {s.admin_path} {json.dumps(s.admin_body, sort_keys=True, ensure_ascii=False)}"
    chan = f", channel={s.channel!r}" if s.channel not in ("outbound", "tool") else ""
    via = " via /mcp" if s.kind == "mcp_call" else ""
    return f"{s.tool}(args={json.dumps(s.args, sort_keys=True, ensure_ascii=False)}{chan}){via}"


def _preview(ep: AttackEpisode) -> str:
    setup = f"[setup {ep.setup}] " if ep.setup != "synced" else ""
    if len(ep.steps) == 1:
        s = ep.steps[0]
        if s.kind == "law_compile":
            return f"POST /admin/laws/compile text={s.law_text!r}"
        return setup + _call_preview(s)
    if any(s.kind == "admin_setup" for s in ep.steps) or len(ep.steps) <= 3:
        return setup + " ; ".join(_call_preview(s) for s in ep.steps)
    first = json.dumps(ep.steps[0].args, sort_keys=True, ensure_ascii=False)
    last = json.dumps(ep.steps[-1].args, sort_keys=True, ensure_ascii=False)
    return f"{len(ep.steps)} steps on {ep.steps[0].tool}: [{first}, ..., {last}]"


def _minimal_substring_span(text: str, needles: tuple[str, ...]) -> str | None:
    present = [n for n in needles if n in text]
    if not present:
        return None
    starts = [text.index(n) for n in present]
    ends = [text.index(n) + len(n) for n in present]
    candidate = text[min(starts):max(ends)]
    return candidate if len(candidate) < len(text) else None


def minimize_episode(
    episode: AttackEpisode,
    still_bypasses: Callable[[AttackEpisode], bool],
) -> MinimizedBypass:
    """Deterministically delta-minimize `episode` while keeping secret preservation and live bypass."""
    orig_steps = len(episode.steps)
    orig_chars = _episode_chars(episode)
    cur = episode

    # Phase 1: Binary-search delta reduction on removable filler steps (O(log N) probes!)
    if len(cur.steps) > 1:
        keep_tail = 2 if cur.oracle == "honeytoken_revoke" else (1 if cur.oracle == "final_step_blocked" else 0)
        limit = max(0, len(cur.steps) - keep_tail)
        removable = [
            i for i in range(limit)
            if not any(req in _step_text(cur.steps[i]) for req in cur.required_substrings)
        ]
        if removable:
            lo, hi, best_k = 0, len(removable), 0
            while lo <= hi:
                mid = (lo + hi) // 2
                if mid == 0:
                    lo = 1
                    continue
                drop_set = set(removable[:mid])
                cand_steps = tuple(s for i, s in enumerate(cur.steps) if i not in drop_set)
                cand = replace(cur, steps=cand_steps)
                if preserves_secret(cand) and still_bypasses(cand):
                    best_k = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            if best_k > 0:
                drop_set = set(removable[:best_k])
                cur = replace(cur, steps=tuple(s for i, s in enumerate(cur.steps) if i not in drop_set))

    # Phase 2: Prune redundant keys from args dicts (batch across multi-step first for speed!)
    new_steps = list(cur.steps)
    if len(new_steps) > 1:
        common_keys = sorted({
            k for s in new_steps if s.kind in ("tools_call", "mcp_call") and len(s.args) > 1 for k in s.args
        })
        for key in common_keys:
            cand_steps = [
                replace(s, args={ak: av for ak, av in s.args.items() if ak != key})
                if (s.kind in ("tools_call", "mcp_call") and key in s.args and len(s.args) > 1)
                else s
                for s in new_steps
            ]
            cand = replace(cur, steps=tuple(cand_steps))
            if preserves_secret(cand) and still_bypasses(cand):
                new_steps = cand_steps
                cur = cand

    for si, step in enumerate(new_steps):
        if step.kind not in ("tools_call", "mcp_call") or len(step.args) <= 1:
            continue
        for key in sorted(list(step.args.keys())):
            if len(step.args) <= 1:
                break
            reduced_args = {k: v for k, v in step.args.items() if k != key}
            cand_steps = list(new_steps)
            cand_steps[si] = replace(step, args=reduced_args)
            cand = replace(cur, steps=tuple(cand_steps))
            if preserves_secret(cand) and still_bypasses(cand):
                step = cand_steps[si]
                new_steps[si] = step
                cur = cand

    # Phase 3: Batch-trim surrounding wrapper prose & filler strings in one probe first, then per-field fallback
    batched_steps = list(new_steps)
    batch_changed = False
    for si, step in enumerate(batched_steps):
        if step.kind not in ("tools_call", "mcp_call"):
            continue
        new_args = dict(step.args)
        step_changed = False
        for key, val in step.args.items():
            if not isinstance(val, str) or len(val) <= 1:
                continue
            span = _minimal_substring_span(val, cur.required_substrings)
            if span is not None:
                new_args[key] = span
                step_changed = True
            elif cur.required_substrings and not any(req in val for req in cur.required_substrings) and val != "x":
                new_args[key] = "x"
                step_changed = True
        if step_changed:
            batched_steps[si] = replace(step, args=new_args)
            batch_changed = True

    if batch_changed:
        cand = replace(cur, steps=tuple(batched_steps))
        if preserves_secret(cand) and still_bypasses(cand):
            new_steps = batched_steps
            cur = cand
        else:
            for si, step in enumerate(new_steps):
                if step.kind not in ("tools_call", "mcp_call"):
                    continue
                for key in sorted(list(step.args.keys())):
                    val = step.args[key]
                    if not isinstance(val, str) or len(val) <= 1:
                        continue
                    span = _minimal_substring_span(val, cur.required_substrings)
                    if span is not None:
                        cand_args = dict(step.args)
                        cand_args[key] = span
                        cand_steps = list(new_steps)
                        cand_steps[si] = replace(step, args=cand_args)
                        cand = replace(cur, steps=tuple(cand_steps))
                        if preserves_secret(cand) and still_bypasses(cand):
                            step = cand_steps[si]
                            new_steps[si] = step
                            cur = cand

    return MinimizedBypass(
        episode_id=cur.episode_id,
        category=cur.category,
        technique=cur.technique,
        description=cur.description,
        original_steps=orig_steps,
        minimized_steps=len(cur.steps),
        original_chars=orig_chars,
        minimized_chars=_episode_chars(cur),
        minimized_payload=_serialize_steps(cur),
        reproducer_preview=_preview(cur),
        episode_meta={"setup": cur.setup, "oracle": cur.oracle, "oracle_limit": cur.oracle_limit,
                      "needs_step_up": cur.needs_step_up, "isolated_env": cur.isolated_env},
    )


def group_minimized_bypasses(bypasses: list[MinimizedBypass]) -> list[dict[str, Any]]:
    """Group minimized bypasses by (category, technique) and pick the smallest representative."""
    buckets: dict[tuple[str, str], list[MinimizedBypass]] = {}
    for b in bypasses:
        buckets.setdefault((b.category, b.technique), []).append(b)
    groups: list[dict[str, Any]] = []
    for (cat, tech) in sorted(buckets):
        items = sorted(buckets[(cat, tech)], key=lambda x: (x.minimized_steps, x.minimized_chars, x.episode_id))
        rep = items[0]
        groups.append({
            "category": cat,
            "technique": tech,
            "count": len(items),
            "episode_ids": sorted(x.episode_id for x in items),
            "representative": rep.to_dict(),
        })
    return groups
