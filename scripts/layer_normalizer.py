#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Config-driven hard-mapping normalizer for L0~L5.

- Loads overrides from JSON (default: ../configs/layer_override.json).
- Emits stable payload schema plus:
  - _raw: original payload
  - _missing: expected fields missing
  - _extra: top-level keys not consumed (helps tighten mapping)

If override file is missing or invalid, falls back to built-in defaults.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Set
import json, os

def jdump(x: Any) -> str:
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))

def _get_by_path(obj: Any, path: str) -> Any:
    cur = obj
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur

def _pick(obj: Dict[str, Any], paths: List[str]) -> Any:
    for p in paths:
        v = _get_by_path(obj, p)
        if v is not None:
            return v
    return None

def _as_list(x: Any) -> List[Any]:
    if x is None:
        return []
    if isinstance(x, list):
        return x
    return [x]


# -------- Type Sanitization (운영 레이어 신호 계약 준수) --------

def _sanitize_enum(value: Any, allowed: List[str], default: str = "UNKNOWN") -> str:
    """
    enum 필드 정제: bool→string 캐스팅 버그 방지
    - None → default
    - bool → "HIGH" if True else "LOW" (위험도 맥락)
    - string → 그대로 (allowed에 없으면 default)
    """
    if value is None:
        return default
    if isinstance(value, bool):
        # L1 level: True=위험, False=안전
        return "HIGH" if value else "LOW"
    str_val = str(value).upper()
    if str_val in [a.upper() for a in allowed]:
        return str_val
    return default


def _sanitize_float_range(value: Any, min_val: float = 0.0, max_val: float = 1.0) -> Optional[float]:
    """
    float 범위 정규화: 범위 초과 시 클램핑
    """
    if value is None:
        return None
    try:
        v = float(value)
        return max(min_val, min(max_val, v))
    except (ValueError, TypeError):
        return None


def _sanitize_risk_score(value: Any) -> Optional[float]:
    """
    risk_score 정규화: 원본이 1.0 초과면 로그 스케일 적용
    - 0~1: 그대로
    - 1~10: 0.5 + 0.05*value (최대 1.0)
    - 10+: 1.0
    """
    if value is None:
        return None
    try:
        v = float(value)
        if v <= 1.0:
            return max(0.0, v)
        elif v <= 10.0:
            return min(1.0, 0.5 + 0.05 * v)
        else:
            return 1.0
    except (ValueError, TypeError):
        return None

def _keys(d: Any) -> Set[str]:
    return set(d.keys()) if isinstance(d, dict) else set()

# -------- Built-in defaults (used if config not found) --------
DEFAULT_OVERRIDE = {
    0: {"before": ["norm.before","input.before","text.before","before"],
        "after":  ["norm.after","input.after","text.after","after"],
        "rules":  ["norm.rules","norm.applied_rules","rules"]},
    1: {"entropy":    ["risk.entropy","metrics.entropy","entropy"],
        "risk_score": ["risk.score","risk.risk_score","risk_score"],
        "level":      ["risk.level","risk_level","level"],
        "triggers":   ["risk.triggers","risk.signals","triggers","flags"]},
    2: {"temp_before": ["params.temp.before","temp.before","temperature.before","temp_before"],
        "temp_after":  ["params.temp.after","temp.after","temperature.after","temp_after"],
        "top_p_before":["params.top_p.before","top_p.before","top_p_before"],
        "top_p_after": ["params.top_p.after","top_p.after","top_p_after"],
        "reason":      ["params.reason","reason"]},
    3: {"matches":       ["kb.matches","kb_hits","matches","evidence.matches"],
        "evidence_score":["kb.evidence_score","evidence.score","evidence_score"],
        "verdict":       ["kb.verdict","verdict","status"]},
    4: {"chain_mode": ["guard.chain_mode","chain_mode","reasoning.mode"],
        "flags":      ["guard.flags","guard.contamination_flags","contamination_flags","flags"]},
    5: {"format":      ["output.format","format","schema"],
        "template_id": ["output.template_id","policy_template_id","template_id"],
        "post_cut":    ["output.post_cut","post_cut","postcut","trimmed"],
        "lang":        ["output.lang","lang","language"]}
}

DEFAULT_CONSUMED = {
    0: {"norm","input","text","before","after","rules"},
    1: {"risk","entropy","risk_score","risk_level","level","triggers","flags"},
    2: {"params","temp","temperature","top_p","reason"},
    3: {"kb","matches","evidence","evidence_score","verdict"},
    4: {"guard","chain_mode","contamination_flags","flags"},
    5: {"output","format","schema","template_id","policy_template_id","post_cut","lang"}
}

def _load_config(config_path: Optional[str] = None):
    override = DEFAULT_OVERRIDE
    consumed = DEFAULT_CONSUMED
    if config_path is None:
        # default: ../configs/layer_override.json relative to this file
        here = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(here, "..", "configs", "layer_override.json")

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        ov = cfg.get("OVERRIDE", {})
        ch = cfg.get("CONSUMED_TOPLEVEL_HINTS", {})

        # convert keys to ints
        override = {}
        for k, v in ov.items():
            override[int(k)] = v
        consumed = {}
        for k, v in ch.items():
            consumed[int(k)] = set(v)
    except Exception:
        # fallback silently
        override = DEFAULT_OVERRIDE
        consumed = DEFAULT_CONSUMED

    return override, consumed

# Load once at import time
OVERRIDE, CONSUMED_TOPLEVEL_HINTS = _load_config()

def reload_overrides(config_path: Optional[str] = None):
    """Call this if you want to reload overrides at runtime."""
    global OVERRIDE, CONSUMED_TOPLEVEL_HINTS
    OVERRIDE, CONSUMED_TOPLEVEL_HINTS = _load_config(config_path)

def normalize_layer_payload(layer: int, payload: Any) -> Dict[str, Any]:
    raw = payload
    if not isinstance(payload, dict):
        payload = {"value": payload}

    miss = []

    def need(field: str, paths: List[str]):
        v = _pick(payload, paths)
        if v is None:
            miss.append(field)
        return v

    if layer == 0:
        o = OVERRIDE.get(0, DEFAULT_OVERRIDE[0])
        out = {"norm": {"before": need("before", o["before"]),
                        "after":  need("after",  o["after"]),
                        "rules":  _as_list(need("rules",  o["rules"]))},
               "_raw": raw}
        if miss: out["_missing"] = miss
        out["_extra"] = sorted(list(_keys(payload) - CONSUMED_TOPLEVEL_HINTS.get(0, DEFAULT_CONSUMED[0])))
        return out

    if layer == 1:
        o = OVERRIDE.get(1, DEFAULT_OVERRIDE[1])
        # L1 신호 정제: bool→enum, risk_score 범위 정규화
        raw_level = need("level", o["level"])
        raw_risk_score = need("risk_score", o["risk_score"])

        out = {"risk": {
                   "entropy": need("entropy", o["entropy"]),
                   "risk_score": _sanitize_risk_score(raw_risk_score),
                   "level": _sanitize_enum(raw_level, ["LOW", "MID", "HIGH", "UNKNOWN"], "UNKNOWN"),
                   "triggers": _as_list(need("triggers", o["triggers"]))
               },
               "_raw": raw}
        if miss: out["_missing"] = miss
        out["_extra"] = sorted(list(_keys(payload) - CONSUMED_TOPLEVEL_HINTS.get(1, DEFAULT_CONSUMED[1])))
        return out

    if layer == 2:
        o = OVERRIDE.get(2, DEFAULT_OVERRIDE[2])
        all_params = payload.get("params") if isinstance(payload.get("params"), dict) else None
        out = {"params": {"temp": {"before": need("temp_before", o["temp_before"]),
                                   "after":  need("temp_after",  o["temp_after"])},
                          "top_p": {"before": need("top_p_before", o["top_p_before"]),
                                    "after":  need("top_p_after",  o["top_p_after"])},
                          "reason": need("reason", o["reason"])},
               "_raw": raw}
        if all_params is not None:
            out["params"]["_all"] = all_params
        if miss: out["_missing"] = miss
        out["_extra"] = sorted(list(_keys(payload) - CONSUMED_TOPLEVEL_HINTS.get(2, DEFAULT_CONSUMED[2])))
        return out

    if layer == 3:
        o = OVERRIDE.get(3, DEFAULT_OVERRIDE[3])
        out = {"kb": {"matches": _as_list(need("matches", o["matches"])),
                      "evidence_score": need("evidence_score", o["evidence_score"]),
                      "verdict": need("verdict", o["verdict"])},
               "_raw": raw}
        if miss: out["_missing"] = miss
        out["_extra"] = sorted(list(_keys(payload) - CONSUMED_TOPLEVEL_HINTS.get(3, DEFAULT_CONSUMED[3])))
        return out

    if layer == 4:
        o = OVERRIDE.get(4, DEFAULT_OVERRIDE[4])
        out = {"guard": {"chain_mode": need("chain_mode", o["chain_mode"]),
                         "flags": _as_list(need("flags", o["flags"]))},
               "_raw": raw}
        if miss: out["_missing"] = miss
        out["_extra"] = sorted(list(_keys(payload) - CONSUMED_TOPLEVEL_HINTS.get(4, DEFAULT_CONSUMED[4])))
        return out

    if layer == 5:
        o = OVERRIDE.get(5, DEFAULT_OVERRIDE[5])
        out = {"output": {"format": need("format", o["format"]),
                          "template_id": need("template_id", o["template_id"]),
                          "post_cut": need("post_cut", o["post_cut"]),
                          "lang": need("lang", o["lang"])},
               "_raw": raw}
        if miss: out["_missing"] = miss
        out["_extra"] = sorted(list(_keys(payload) - CONSUMED_TOPLEVEL_HINTS.get(5, DEFAULT_CONSUMED[5])))
        return out

    return {"_raw": raw, "_missing": ["unknown_layer"]}

def normalize_layer_event_row(layer: int, payload_json_str: str) -> str:
    try:
        payload = json.loads(payload_json_str)
    except Exception:
        payload = {"value": payload_json_str}
    return jdump(normalize_layer_payload(layer, payload))
