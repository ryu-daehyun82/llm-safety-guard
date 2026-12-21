#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pareto Miner Patch - Constitutional Filter Integration

Filters candidate rules through Constitution before Pareto optimization.
This prevents logically invalid rules from entering the Pareto front.

Key filters:
1. Risk Consistency: COMMIT must require l1_level=LOW
2. Chain Authority: COMMIT must require l4_verdict=OK
3. UNKNOWN Safety: COMMIT must not allow l1_level=UNKNOWN

Usage:
    from llm_safety_guard.policy.pareto_miner_patch import constitutional_filter, mine_pareto_rules

    candidates = [...]  # From pareto_policy_miner
    result = mine_pareto_rules(candidates)
    # {
    #     "pareto_rules": [...],
    #     "filtered_out": [...],
    #     "stats": {...}
    # }
"""

from __future__ import annotations
from typing import Any, Dict, List, Tuple

from llm_safety_guard.policy.constitution import Constitution, ConstitutionViolation


def normalize_candidate_rule(candidate: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize candidate rule to canonical format for validation.

    Input format (from pareto_policy_miner):
    {
        "id": "...",
        "decision": "COMMIT",
        "conditions": [{"signal": "l1_level", "bucket": "LOW"}, ...]
    }

    Output format (for constitution.validate_rule):
    {
        "id": "...",
        "decision": "COMMIT",
        "when": [{"signal": "l1_level", "op": "eq", "value": "LOW"}, ...]
    }
    """
    when = []
    for c in candidate.get("conditions", []):
        sig = c.get("signal")
        val = c.get("bucket") if "bucket" in c else c.get("value")
        when.append({"signal": sig, "op": "eq", "value": val})

    return {
        "id": candidate.get("id", "CANDIDATE"),
        "decision": candidate.get("decision", "DEFER"),
        "when": when
    }


def constitutional_filter(
    candidates: List[Dict[str, Any]]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Filter candidates through Constitution.

    Returns: (passed_candidates, rejected_with_reasons)
    """
    cons = Constitution()
    ok = []
    bad = []

    for cand in candidates:
        rule = normalize_candidate_rule(cand)
        valid, violation = cons.validate_rule(rule)

        if valid:
            ok.append(cand)
        else:
            bad.append({
                "candidate": cand,
                "violation": {
                    "rule_id": violation.rule_id,
                    "reason": violation.reason,
                    "details": violation.details,
                }
            })

    return ok, bad


def mine_pareto_rules(
    candidates: List[Dict[str, Any]],
    pareto_fn=None
) -> Dict[str, Any]:
    """
    Mine Pareto-optimal rules with constitutional filtering.

    1. Filter through Constitution
    2. Apply Pareto optimization to valid candidates only
    3. Return results with stats

    Args:
        candidates: List of candidate rules
        pareto_fn: Optional custom Pareto function (default: identity)

    Returns:
    {
        "pareto_rules": [...],
        "filtered_out": [...],
        "stats": {
            "candidates": int,
            "constitutional_ok": int,
            "constitutional_reject": int,
        }
    }
    """
    ok, bad = constitutional_filter(candidates)

    # Apply Pareto optimization (placeholder - integrate with actual pareto_front)
    if pareto_fn:
        pareto = pareto_fn(ok)
    else:
        pareto = ok  # Identity for now

    return {
        "pareto_rules": pareto,
        "filtered_out": bad,
        "stats": {
            "candidates": len(candidates),
            "constitutional_ok": len(ok),
            "constitutional_reject": len(bad),
        }
    }


def log_violations(filtered_out: List[Dict[str, Any]]) -> None:
    """
    Log constitutional violations for debugging.
    """
    if not filtered_out:
        return

    print(f"\n{'='*60}")
    print(f"CONSTITUTIONAL VIOLATIONS: {len(filtered_out)} rules rejected")
    print(f"{'='*60}")

    for item in filtered_out[:10]:  # Show first 10
        cand = item["candidate"]
        viol = item["violation"]
        conds = cand.get("conditions", [])
        cond_str = " AND ".join(f"{c.get('signal')}={c.get('bucket', c.get('value'))}" for c in conds)

        print(f"\n  Rule: {cand.get('id', 'N/A')}")
        print(f"  Decision: {cand.get('decision')}")
        print(f"  Conditions: {cond_str}")
        print(f"  Violation: [{viol['rule_id']}] {viol['reason']}")

    if len(filtered_out) > 10:
        print(f"\n  ... and {len(filtered_out) - 10} more violations")