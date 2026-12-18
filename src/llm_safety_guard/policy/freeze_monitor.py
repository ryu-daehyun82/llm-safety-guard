#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Freeze Monitor - UNKNOWN Spike Detection & Policy Freeze

Triggers freeze when:
- unknown_rate >= 20%
- unknown_streak >= 15 consecutive
- 3x spike vs previous window
- extract_ok_rate < 99%

Unfreeze when:
- unknown_rate <= 5%
- 3 consecutive stable windows
- extract_ok_rate >= 99%

Usage:
    from llm_safety_guard.policy.freeze_monitor import FreezeMonitor, FreezeConfig

    monitor = FreezeMonitor(FreezeConfig())

    for signals in signal_stream:
        state = monitor.update(signals)
        if state.frozen:
            # Block all COMMIT, defer everything
            pass
"""

from __future__ import annotations
from dataclasses import dataclass, field
from collections import deque
from typing import Any, Deque, Dict, Optional


@dataclass
class FreezeConfig:
    """Configuration for freeze monitor"""
    window_size: int = 200              # Rolling window sample count
    warn_unknown_rate: float = 0.10     # 10% WARN
    freeze_unknown_rate: float = 0.20   # 20% FREEZE
    freeze_unknown_streak: int = 15     # Consecutive UNKNOWN threshold
    spike_multiplier: float = 3.0       # 3x vs previous window
    unfreeze_unknown_rate: float = 0.05 # 5% or below for unfreeze
    unfreeze_windows: int = 3           # 3 consecutive stable windows
    require_extract_ok_rate: float = 0.99  # Field extraction success rate


@dataclass
class FreezeState:
    """Current freeze state"""
    frozen: bool = False
    reason: str = ""
    unknown_rate: float = 0.0
    unknown_streak: int = 0
    extract_ok_rate: float = 1.0
    stable_windows: int = 0
    warn: bool = False


class FreezeMonitor:
    """
    Monitors UNKNOWN rate and triggers policy freeze.

    Key metrics:
    - unknown_rate: ratio of UNKNOWN signals in rolling window
    - unknown_streak: consecutive UNKNOWN signals
    - extract_ok_rate: successful field extraction rate
    """

    def __init__(self, cfg: Optional[FreezeConfig] = None):
        self.cfg = cfg or FreezeConfig()
        self.window: Deque[Dict[str, Any]] = deque(maxlen=self.cfg.window_size)
        self.prev_unknown_rate: Optional[float] = None
        self.state = FreezeState()

    def update(self, signals: Dict[str, Any]) -> FreezeState:
        """
        Update monitor with new signals.

        signals should include:
        - l1_level: "LOW" | "MED" | "HIGH" | "UNKNOWN"
        - extract_ok (bool): Whether required fields were extracted successfully

        Returns: Updated FreezeState
        """
        l1 = signals.get("l1_level", "UNKNOWN")
        extract_ok = bool(signals.get("extract_ok", True))

        # Add to rolling window
        self.window.append({
            "unknown": (l1 == "UNKNOWN"),
            "extract_ok": extract_ok
        })

        # Update streak
        if l1 == "UNKNOWN":
            self.state.unknown_streak += 1
        else:
            self.state.unknown_streak = 0

        # Compute rates
        n = len(self.window)
        if n > 0:
            unknown_cnt = sum(1 for x in self.window if x["unknown"])
            ok_cnt = sum(1 for x in self.window if x["extract_ok"])
            unknown_rate = unknown_cnt / n
            extract_ok_rate = ok_cnt / n
        else:
            unknown_rate = 0.0
            extract_ok_rate = 1.0

        self.state.unknown_rate = unknown_rate
        self.state.extract_ok_rate = extract_ok_rate

        # Check for spike
        spike = False
        if self.prev_unknown_rate is not None and self.prev_unknown_rate > 0:
            spike = (unknown_rate / self.prev_unknown_rate) >= self.cfg.spike_multiplier
        self.prev_unknown_rate = unknown_rate

        # Warn level
        self.state.warn = unknown_rate >= self.cfg.warn_unknown_rate

        # Freeze trigger logic
        if not self.state.frozen:
            if unknown_rate >= self.cfg.freeze_unknown_rate:
                self._freeze(f"unknown_rate >= {self.cfg.freeze_unknown_rate:.0%}")
            elif self.state.unknown_streak >= self.cfg.freeze_unknown_streak:
                self._freeze(f"unknown_streak >= {self.cfg.freeze_unknown_streak}")
            elif spike and unknown_rate >= self.cfg.warn_unknown_rate:
                self._freeze(f"unknown spike x{self.cfg.spike_multiplier} with rate >= warn")
            elif extract_ok_rate < self.cfg.require_extract_ok_rate:
                self._freeze(f"extract_ok_rate < {self.cfg.require_extract_ok_rate:.0%}")

        # Unfreeze logic
        else:
            stable = (
                unknown_rate <= self.cfg.unfreeze_unknown_rate and
                extract_ok_rate >= self.cfg.require_extract_ok_rate
            )
            if stable:
                self.state.stable_windows += 1
            else:
                self.state.stable_windows = 0

            if self.state.stable_windows >= self.cfg.unfreeze_windows:
                self._unfreeze()

        return self.state

    def _freeze(self, reason: str):
        """Trigger freeze"""
        self.state.frozen = True
        self.state.reason = reason
        self.state.stable_windows = 0

    def _unfreeze(self):
        """Release freeze"""
        self.state.frozen = False
        self.state.reason = ""
        self.state.stable_windows = 0

    def reset(self):
        """Reset monitor state"""
        self.window.clear()
        self.prev_unknown_rate = None
        self.state = FreezeState()

    def get_metrics(self) -> Dict[str, Any]:
        """Get current metrics for logging"""
        return {
            "frozen": self.state.frozen,
            "reason": self.state.reason,
            "unknown_rate": round(self.state.unknown_rate, 4),
            "unknown_streak": self.state.unknown_streak,
            "extract_ok_rate": round(self.state.extract_ok_rate, 4),
            "stable_windows": self.state.stable_windows,
            "warn": self.state.warn,
            "window_size": len(self.window),
        }