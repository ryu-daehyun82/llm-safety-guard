#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Violation Reporter - Constitutional Violation Summary & Reporting

Generates Top-N violation reports with examples for debugging.

Usage:
    from llm_safety_guard.policy.violation_reporter import summarize_violations, dump_violation_report

    summary = summarize_violations(filtered_out, top_n=10, examples_per_type=3)
    dump_violation_report("data/constitutional_violations.json", summary)
"""

from __future__ import annotations
from dataclasses import dataclass
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional
import json
from datetime import datetime, timezone


@dataclass
class ViolationSummary:
    """Summary of constitutional violations"""
    by_rule_id: Dict[str, int]
    total: int
    examples: Dict[str, List[Dict[str, Any]]]


def summarize_violations(
    filtered_out: List[Dict[str, Any]],
    top_n: int = 10,
    examples_per_type: int = 3
) -> ViolationSummary:
    """
    Summarize constitutional violations with Top-N counts and examples.

    Args:
        filtered_out: List of rejected candidates with violation info
        top_n: Number of top violation types to include
        examples_per_type: Number of examples per violation type

    Returns:
        ViolationSummary with counts and examples
    """
    counter: Counter = Counter()
    examples: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for item in filtered_out:
        v = item.get("violation") or {}
        rid = v.get("rule_id", "UNKNOWN_VIOLATION")
        counter[rid] += 1

        if len(examples[rid]) < examples_per_type:
            cand = item.get("candidate", {})
            examples[rid].append({
                "candidate_id": cand.get("id"),
                "decision": cand.get("decision"),
                "conditions": cand.get("conditions") or cand.get("rules"),
                "reason": v.get("reason"),
            })

    top = dict(counter.most_common(top_n))
    return ViolationSummary(
        by_rule_id=top,
        total=sum(counter.values()),
        examples=dict(examples)
    )


def dump_violation_report(
    path: str,
    summary: ViolationSummary,
    extra: Optional[Dict[str, Any]] = None
) -> None:
    """
    Dump violation report to JSON file.

    Args:
        path: Output file path
        summary: ViolationSummary to write
        extra: Additional metadata to include
    """
    report = {
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "total_filtered": summary.total,
        "top_by_rule_id": summary.by_rule_id,
        "examples": summary.examples,
        "extra": extra or {},
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


def log_violations(filtered_out: List[Dict[str, Any]], limit: int = 10) -> None:
    """
    Log constitutional violations to stdout for debugging.

    Args:
        filtered_out: List of rejected candidates
        limit: Max violations to print
    """
    if not filtered_out:
        return

    print(f"\n{'='*60}")
    print(f"CONSTITUTIONAL VIOLATIONS: {len(filtered_out)} rules rejected")
    print(f"{'='*60}")

    for item in filtered_out[:limit]:
        cand = item.get("candidate", {})
        viol = item.get("violation", {})
        conds = cand.get("conditions", [])
        cond_str = " AND ".join(
            f"{c.get('signal')}={c.get('bucket', c.get('value'))}" for c in conds
        )

        print(f"\n  Rule: {cand.get('id', 'N/A')}")
        print(f"  Decision: {cand.get('decision')}")
        print(f"  Conditions: {cond_str}")
        print(f"  Violation: [{viol.get('rule_id')}] {viol.get('reason')}")

    if len(filtered_out) > limit:
        print(f"\n  ... and {len(filtered_out) - limit} more violations")