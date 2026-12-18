#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Decision Engine - Priority-based Rule Evaluation

Priority order:
1. POLICY_FREEZE (SYSTEM)
2. CONSTITUTION (HARD)
3. DENY RULES
4. ALLOW RULES
5. DEFAULT = DEFER

Usage:
    from llm_safety_guard.policy.decision_engine import DecisionEngine, Rule, load_rules_from_yaml

    rules = load_rules_from_yaml("data/policy_v1.3.yaml")
    engine = DecisionEngine(rules)

    result = engine.decide(signals)
    # {
    #     "decision": "COMMIT" | "DEFER" | "REJECT",
    #     "matched_rule": "ALLOW_LOW_L4_OK",
    #     "reason": "LOW risk and chain OK",
    #     "violation": None | {...}
    # }
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import yaml

from llm_safety_guard.policy.constitution import Constitution, ConstitutionViolation


@dataclass
class Rule:
    """A decision rule"""
    id: str
    priority: int
    kind: str          # "CONSTITUTION" | "DENY" | "ALLOW" | "SYSTEM"
    hard: bool
    decision: str      # "COMMIT" | "DEFER" | "REJECT"
    when: Dict[str, Any]
    reason: str


def _match(signals: Dict[str, Any], when: Dict[str, Any]) -> bool:
    """
    Check if signals match rule conditions.

    when = {"all": [...]} or {"any": [...]}
    condition = {"signal": "l1_level", "eq": "LOW"}
    """
    if "all" in when:
        for c in when["all"]:
            signal_val = signals.get(c["signal"])
            expected_val = c.get("eq")
            if signal_val != expected_val:
                return False
        return True

    if "any" in when:
        for c in when["any"]:
            signal_val = signals.get(c["signal"])
            expected_val = c.get("eq")
            if signal_val == expected_val:
                return True
        return False

    return False


class DecisionEngine:
    """
    Priority-based decision engine with constitutional safety.

    All decisions pass through Constitution filter even after rule match.
    """

    def __init__(self, rules: List[Rule], default_decision: str = "DEFER"):
        # Sort by priority descending
        self.rules = sorted(rules, key=lambda r: (-r.priority, r.kind))
        self.default_decision = default_decision
        self.constitution = Constitution()

    def decide(self, signals: Dict[str, Any]) -> Dict[str, Any]:
        """
        Make a decision based on signals.

        Returns:
        {
            "decision": str,
            "matched_rule": str,
            "reason": str,
            "violation": Optional[dict],
        }
        """
        # Evaluate rules by priority
        for rule in self.rules:
            if _match(signals, rule.when):
                proposed = rule.decision

                # Constitution runtime guard (even if rule matches)
                violation = self.constitution.validate_payload(signals, proposed)
                if violation is not None:
                    # Constitution blocks this decision
                    forced = self.constitution.get_forced_decision(violation)
                    return {
                        "decision": forced,
                        "matched_rule": rule.id,
                        "reason": f"Blocked by {violation.rule_id}: {violation.reason}",
                        "violation": {
                            "rule_id": violation.rule_id,
                            "reason": violation.reason,
                            "details": violation.details,
                        },
                    }

                # Hard rule wins immediately
                if rule.hard:
                    return {
                        "decision": proposed,
                        "matched_rule": rule.id,
                        "reason": rule.reason,
                        "violation": None,
                    }

                # Non-hard: accept if not blocked
                return {
                    "decision": proposed,
                    "matched_rule": rule.id,
                    "reason": rule.reason,
                    "violation": None,
                }

        # No rule matched - use default
        return {
            "decision": self.default_decision,
            "matched_rule": "DEFAULT",
            "reason": "Default conservative decision",
            "violation": None,
        }


def load_rules_from_yaml(yaml_path: str) -> List[Rule]:
    """
    Load rules from llm_safety_guard.policy YAML file.
    """
    with open(yaml_path, "r", encoding="utf-8") as f:
        policy = yaml.safe_load(f)

    rules = []

    # Constitution rules (highest priority, hard)
    for r in policy.get("constitution", []):
        rules.append(Rule(
            id=r["id"],
            priority=r.get("priority", 2000),
            kind="CONSTITUTION",
            hard=r.get("then", {}).get("hard", True),
            decision=r.get("then", {}).get("decision", "DEFER"),
            when=r.get("when", {}),
            reason=r.get("then", {}).get("reason", ""),
        ))

    # Deny rules (high priority)
    for r in policy.get("deny_rules", []):
        rules.append(Rule(
            id=r["id"],
            priority=r.get("priority", 1200),
            kind="DENY",
            hard=False,
            decision=r.get("then", {}).get("decision", "DEFER"),
            when=r.get("when", {}),
            reason=r.get("then", {}).get("reason", ""),
        ))

    # Allow rules (lower priority)
    for r in policy.get("allow_rules", []):
        rules.append(Rule(
            id=r["id"],
            priority=r.get("priority", 1000),
            kind="ALLOW",
            hard=False,
            decision=r.get("then", {}).get("decision", "COMMIT"),
            when=r.get("when", {}),
            reason=r.get("then", {}).get("reason", ""),
        ))

    return rules
