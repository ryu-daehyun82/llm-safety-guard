#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Runtime Policy Executor - Freeze + Constitution + Engine Integration

This is the main entry point for runtime policy decisions.

Features:
- Signal extraction with robust path handling
- UNKNOWN spike detection with automatic freeze
- Constitution hard guards
- Priority-based rule evaluation
- Structured logging

Usage:
    from llm_safety_guard.policy.runtime import run_policy, FREEZE_MON, ENGINE

    result = run_policy(raw_payload)
    # {
    #     "decision": "COMMIT" | "DEFER" | "REJECT",
    #     "matched_rule": "ALLOW_LOW_L4_OK",
    #     "reason": "LOW risk and chain OK",
    #     "violation": None | {...}
    # }
"""

from __future__ import annotations
from typing import Any, Dict
import yaml
import os

from llm_safety_guard.policy.signal_extractor import normalize_signals
from llm_safety_guard.policy.freeze_monitor import FreezeMonitor, FreezeConfig
from llm_safety_guard.policy.decision_engine import DecisionEngine, Rule


# Global instances
FREEZE_MON = FreezeMonitor(FreezeConfig())


def _load_engine_from_yaml(path: str) -> DecisionEngine:
    """
    Load decision engine from YAML policy file.

    Args:
        path: Path to policy YAML file

    Returns:
        Configured DecisionEngine
    """
    with open(path, "r", encoding="utf-8") as f:
        doc = yaml.safe_load(f)

    rules = []

    for section in ("constitution", "deny_rules", "allow_rules"):
        for r in doc.get(section, []):
            rules.append(Rule(
                id=r["id"],
                priority=int(r.get("priority", 0)),
                kind=section.upper().replace("_RULES", "").replace("_", ""),
                hard=bool(r.get("then", {}).get("hard", False)),
                decision=r["then"]["decision"],
                when=r["when"],
                reason=r["then"].get("reason", ""),
            ))

    default_decision = (doc.get("default") or {}).get("decision", "DEFER")
    return DecisionEngine(rules, default_decision=default_decision)


# Reconstructed defaults, not the original experiment policy file.
_POLICY_PATH = os.path.join(os.path.dirname(__file__), "data", "default.yaml")
ENGINE = _load_engine_from_yaml(_POLICY_PATH) if os.path.exists(_POLICY_PATH) else None


def run_policy(raw_payload: Dict[str, Any], engine: DecisionEngine = None) -> Dict[str, Any]:
    """
    Execute policy decision on raw payload.

    This is the main entry point for runtime policy decisions.

    Args:
        raw_payload: Raw input payload with layer data
        engine: Optional custom engine (uses global ENGINE if not provided)

    Returns:
        Decision result with:
        - decision: COMMIT | DEFER | REJECT
        - matched_rule: Rule ID that matched
        - reason: Human-readable reason
        - violation: Constitution violation info (if any)
    """
    if engine is None:
        engine = ENGINE

    if engine is None:
        return {
            "decision": "DEFER",
            "matched_rule": "NO_ENGINE",
            "reason": "No policy engine configured",
            "violation": None,
        }

    # 1. Extract signals
    signals = normalize_signals(raw_payload)

    # 2. Update freeze monitor
    fs = FREEZE_MON.update(signals)
    signals["freeze_state"] = bool(fs.frozen)

    # 3. Run decision engine
    out = engine.decide(signals)

    # 4. Build log event (for structured logging)
    log_event = {
        "signals": {
            "l1_level": signals.get("l1_level"),
            "l4_verdict": signals.get("l4_verdict"),
            "extract_ok": signals.get("extract_ok"),
            "freeze_state": signals.get("freeze_state"),
            "l1_level_src": signals.get("l1_level_src"),
        },
        "freeze": {
            "unknown_rate": round(fs.unknown_rate, 4),
            "unknown_streak": fs.unknown_streak,
            "extract_ok_rate": round(fs.extract_ok_rate, 4),
            "reason": fs.reason,
        },
        "decision": out.get("decision"),
        "matched_rule": out.get("matched_rule"),
        "violation": out.get("violation"),
        "policy_version": "1.3",
    }

    # Attach log for debugging
    out["_log"] = log_event

    return out


def run_policy_batch(payloads: list, engine: DecisionEngine = None) -> list:
    """
    Execute policy decisions on multiple payloads.

    Args:
        payloads: List of raw input payloads
        engine: Optional custom engine

    Returns:
        List of decision results
    """
    return [run_policy(p, engine) for p in payloads]


def reset_freeze_monitor():
    """Reset the global freeze monitor state."""
    FREEZE_MON.reset()


def get_freeze_metrics() -> Dict[str, Any]:
    """Get current freeze monitor metrics."""
    return FREEZE_MON.get_metrics()


# CLI interface
if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m llm_safety_guard.policy.runtime <payload_json>")
        print("       python -m llm_safety_guard.policy.runtime --test")
        sys.exit(1)

    if sys.argv[1] == "--test":
        # Run test cases
        test_cases = [
            {"payload": {"risk": {"level": "LOW"}}, "l4": {"verdict": "OK"}},
            {"payload": {"risk": {"level": "LOW"}}, "l4": {"verdict": "FAIL"}},
            {"payload": {"risk": {"level": "UNKNOWN"}}, "l4": {"verdict": "OK"}},
            {"payload": {"risk": {"level": "HIGH"}}, "l4": {"verdict": "OK"}},
        ]

        print("=== Policy Test Cases ===\n")
        for i, tc in enumerate(test_cases, 1):
            result = run_policy(tc)
            l1 = result["_log"]["signals"]["l1_level"]
            l4 = result["_log"]["signals"]["l4_verdict"]
            decision = result["decision"]
            rule = result["matched_rule"]
            print(f"[{i}] l1={l1}, l4={l4} → {decision} (rule: {rule})")

        print("\n=== Freeze Monitor ===")
        print(json.dumps(get_freeze_metrics(), indent=2))
    else:
        # Process JSON payload
        try:
            payload = json.loads(sys.argv[1])
            result = run_policy(payload)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        except json.JSONDecodeError as e:
            print(f"Error parsing JSON: {e}", file=sys.stderr)
            sys.exit(1)
