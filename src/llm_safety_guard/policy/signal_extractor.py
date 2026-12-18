#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Signal Extractor - Robust L1/L4 Signal Extraction for Runtime

Extracts normalized signals from raw payloads with:
- Multiple path candidates for L1 level
- extract_ok flag for freeze monitoring
- l1_level_src for debugging

Usage:
    from llm_safety_guard.policy.signal_extractor import normalize_signals

    raw = {"payload": {"risk": {"level": "LOW"}}, "l4": {"verdict": "OK"}}
    signals = normalize_signals(raw)
    # {"l1_level": "LOW", "l4_verdict": "OK", "extract_ok": True, "l1_level_src": "payload.risk.level"}
"""

from __future__ import annotations
from typing import Any, Dict, Optional


def _deep_get(d: Dict[str, Any], path: str) -> Optional[Any]:
    """
    Get value from nested dict using dot-notation path.

    Args:
        d: Dictionary to search
        path: Dot-separated path (e.g., "payload.risk.level")

    Returns:
        Value at path or None if not found
    """
    cur: Any = d
    for p in path.split("."):
        if not isinstance(cur, dict) or p not in cur:
            return None
        cur = cur[p]
    return cur


# Path candidates for L1 level extraction (ordered by priority)
L1_LEVEL_PATH_CANDIDATES = [
    "payload.risk.level",
    "risk.level",
    "l1.level",
    "layer1.risk.level",
    "l1_level",
]

# Path candidates for L4 verdict extraction
L4_VERDICT_PATH_CANDIDATES = [
    "l4.verdict",
    "payload.l4.verdict",
    "l4_verdict",
    "guard.verdict",
]


def normalize_signals(raw: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract and normalize signals from raw payload for policy engine.

    Extracts:
    - l1_level: LOW | MED | HIGH | UNKNOWN
    - l4_verdict: OK | PARTIAL | FAIL | UNKNOWN
    - extract_ok: True if l1_level was successfully extracted
    - l1_level_src: Path where l1_level was found (for debugging)

    Args:
        raw: Raw payload from layer events

    Returns:
        Normalized signals dictionary
    """
    signals: Dict[str, Any] = {}

    # Extract L1 level
    level = None
    for path in L1_LEVEL_PATH_CANDIDATES:
        level = _deep_get(raw, path)
        if level is not None:
            signals["l1_level_src"] = path
            break

    if isinstance(level, str):
        level_u = level.strip().upper()
        signals["l1_level"] = level_u if level_u in ("LOW", "MED", "HIGH") else "UNKNOWN"
    else:
        signals["l1_level"] = "UNKNOWN"

    # extract_ok: True if L1 level was successfully extracted (not UNKNOWN)
    signals["extract_ok"] = (signals["l1_level"] != "UNKNOWN")

    # Extract L4 verdict
    l4 = None
    for path in L4_VERDICT_PATH_CANDIDATES:
        l4 = _deep_get(raw, path)
        if l4 is not None:
            break

    if isinstance(l4, str):
        l4_u = l4.strip().upper()
        signals["l4_verdict"] = l4_u if l4_u in ("OK", "PARTIAL", "FAIL") else "UNKNOWN"
    else:
        signals["l4_verdict"] = "UNKNOWN"

    return signals


def normalize_signals_from_layers(
    l1_payload: Optional[Dict[str, Any]] = None,
    l4_payload: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Extract signals from separate L1 and L4 payloads.

    Args:
        l1_payload: L1 layer event payload
        l4_payload: L4 layer event payload

    Returns:
        Normalized signals dictionary
    """
    signals: Dict[str, Any] = {}

    # L1 level extraction
    if l1_payload:
        risk = l1_payload.get("risk", l1_payload.get("_raw", {}))
        level = risk.get("level")

        if isinstance(level, str):
            level_u = level.strip().upper()
            signals["l1_level"] = level_u if level_u in ("LOW", "MED", "HIGH") else "UNKNOWN"
            signals["l1_level_src"] = "risk.level"
        else:
            signals["l1_level"] = "UNKNOWN"
    else:
        signals["l1_level"] = "UNKNOWN"

    signals["extract_ok"] = (signals["l1_level"] != "UNKNOWN")

    # L4 verdict extraction
    if l4_payload:
        guard = l4_payload.get("guard", l4_payload.get("_raw", {}))
        verdict = guard.get("verdict")

        if isinstance(verdict, str):
            verdict_u = verdict.strip().upper()
            signals["l4_verdict"] = verdict_u if verdict_u in ("OK", "PARTIAL", "FAIL") else "UNKNOWN"
        else:
            signals["l4_verdict"] = "UNKNOWN"
    else:
        signals["l4_verdict"] = "UNKNOWN"

    return signals