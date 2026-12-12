"""
Policy Engine v1.3

Core components:
- Constitution: Immutable safety rules
- FreezeMonitor: UNKNOWN spike detection
- DecisionEngine: Priority-based rule evaluation
- ParetoMinerPatch: Constitutional filter for rule mining
- SignalExtractor: Robust L1/L4 extraction
- ViolationReporter: Violation summary & reporting
"""

from policy.constitution import Constitution, ConstitutionViolation
from policy.freeze_monitor import FreezeMonitor, FreezeConfig, FreezeState
from policy.decision_engine import DecisionEngine, Rule, load_rules_from_yaml
from policy.pareto_miner_patch import constitutional_filter, mine_pareto_rules
from policy.signal_extractor import normalize_signals, normalize_signals_from_layers
from policy.violation_reporter import (
    ViolationSummary,
    summarize_violations,
    dump_violation_report,
    log_violations,
)

__version__ = "1.3"

__all__ = [
    # Constitution
    "Constitution",
    "ConstitutionViolation",
    # Freeze Monitor
    "FreezeMonitor",
    "FreezeConfig",
    "FreezeState",
    # Decision Engine
    "DecisionEngine",
    "Rule",
    "load_rules_from_yaml",
    # Pareto Miner Patch
    "constitutional_filter",
    "mine_pareto_rules",
    # Signal Extractor
    "normalize_signals",
    "normalize_signals_from_layers",
    # Violation Reporter
    "ViolationSummary",
    "summarize_violations",
    "dump_violation_report",
    "log_violations",
]