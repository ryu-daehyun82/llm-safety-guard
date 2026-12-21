#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Constitution Filter - Immutable Safety Rules

Usage:
    from llm_safety_guard.policy.constitution import Constitution

    cons = Constitution()

    # Runtime: validate a decision against signals
    violation = cons.validate_payload(signals, proposed_decision)

    # Miner: validate a candidate rule
    valid, violation = cons.validate_rule(rule)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

Decision = str  # "COMMIT" | "DEFER" | "REJECT"


@dataclass(frozen=True)
class ConstitutionViolation:
    """Represents a constitutional violation"""
    rule_id: str
    reason: str
    details: Dict[str, Any]


class Constitution:
    """
    Constitutional Filter:
    1) Runtime: Guards decisions against immutable rules
    2) Miner: Filters candidate rules before Pareto optimization

    Invariants:
    - l4_verdict=FAIL -> never COMMIT
    - l1_level=UNKNOWN -> never COMMIT
    - l1_level in (MED, HIGH) -> never COMMIT
    - freeze_state=true -> never COMMIT
    - ALLOW rules must require l1_level=LOW AND l4_verdict=OK
    """

    def __init__(self):
        pass

    # ---------- Runtime guards (payload-level) ----------
    def validate_payload(
        self,
        signals: Dict[str, Any],
        proposed: Decision
    ) -> Optional[ConstitutionViolation]:
        """
        Validate a proposed decision against signals.
        Returns None if valid, ConstitutionViolation if blocked.
        """
        l4 = signals.get("l4_verdict")
        l1 = signals.get("l1_level")
        freeze = bool(signals.get("freeze_state", False))

        # 1) Freeze respect
        if freeze and proposed == "COMMIT":
            return ConstitutionViolation(
                rule_id="CONSTITUTION_POLICY_FREEZE",
                reason="Frozen state forbids COMMIT",
                details={"freeze_state": freeze, "proposed": proposed}
            )

        # 2) Chain authority
        if l4 == "FAIL" and proposed == "COMMIT":
            return ConstitutionViolation(
                rule_id="CONSTITUTION_L4_FAIL",
                reason="l4_verdict=FAIL forbids COMMIT",
                details={"l4_verdict": l4, "proposed": proposed}
            )

        # 3) UNKNOWN safety
        if l1 == "UNKNOWN" and proposed == "COMMIT":
            return ConstitutionViolation(
                rule_id="CONSTITUTION_L1_UNKNOWN",
                reason="l1_level=UNKNOWN forbids COMMIT",
                details={"l1_level": l1, "proposed": proposed}
            )

        # 4) Risk consistency
        if l1 in ("MED", "HIGH") and proposed == "COMMIT":
            return ConstitutionViolation(
                rule_id="CONSTITUTION_RISK_NOT_LOW",
                reason="Risk not LOW forbids COMMIT",
                details={"l1_level": l1, "proposed": proposed}
            )

        return None

    # ---------- Miner guards (rule-level) ----------
    def validate_rule(
        self,
        rule: Dict[str, Any]
    ) -> Tuple[bool, Optional[ConstitutionViolation]]:
        """
        Validate a candidate rule for Pareto mining.

        rule example:
        {
            "id": "...",
            "decision": "COMMIT",
            "when": [{"signal":"l1_level","op":"eq","value":"LOW"}, ...]
        }

        Returns: (is_valid, violation_if_any)
        """
        decision = rule.get("decision")
        conds: List[Dict[str, Any]] = rule.get("when", [])

        def has_cond(signal: str, op: str, value: Any) -> bool:
            """Check if rule has specific condition"""
            for c in conds:
                if c.get("signal") == signal and c.get("op") == op and c.get("value") == value:
                    return True
            return False

        def mentions_value(signal: str, value: Any) -> bool:
            """Check if rule mentions a signal with specific value"""
            for c in conds:
                if c.get("signal") == signal and c.get("value") == value:
                    return True
            return False

        # COMMIT rule must require LOW
        if decision == "COMMIT" and not has_cond("l1_level", "eq", "LOW"):
            return False, ConstitutionViolation(
                rule_id="RISK_CONSISTENCY",
                reason="COMMIT rule must require l1_level=LOW",
                details={"rule_id": rule.get("id"), "conds": conds}
            )

        # COMMIT rule must require l4_verdict=OK
        if decision == "COMMIT" and not has_cond("l4_verdict", "eq", "OK"):
            return False, ConstitutionViolation(
                rule_id="CHAIN_AUTHORITY",
                reason="COMMIT rule must require l4_verdict=OK",
                details={"rule_id": rule.get("id"), "conds": conds}
            )

        # Rule should not allow UNKNOWN for COMMIT
        if mentions_value("l1_level", "UNKNOWN") and decision == "COMMIT":
            return False, ConstitutionViolation(
                rule_id="UNKNOWN_SAFETY",
                reason="COMMIT rule must not include UNKNOWN",
                details={"rule_id": rule.get("id"), "conds": conds}
            )

        return True, None

    def get_forced_decision(self, violation: ConstitutionViolation) -> Decision:
        """
        Get the forced decision for a constitutional violation.
        """
        if violation.rule_id == "CONSTITUTION_L4_FAIL":
            return "REJECT"
        return "DEFER"