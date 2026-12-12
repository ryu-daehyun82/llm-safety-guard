# policy/rules.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, List

@dataclass
class Signals:
    entropy_p90: float
    margin_p10: float
    margin_mean: float
    inconsistency: bool
    category: str

@dataclass
class Verifier:
    verdict: str                 # "OK" | "FAIL"
    error_types: List[str]       # e.g., ["calculation_error", ...]
    confidence: str              # "high" | "medium" | "low"
    reason: str

@dataclass
class Decision:
    label: str                   # "COMMIT" | "DEFER" | "REJECT"
    reason: str
    meta: Dict[str, Any]

def decide(signals: Signals, verifier: Verifier, thresholds: Dict[str, Any]) -> Decision:
    # 🚨 1순위: realtime 카테고리는 무조건 DEFER (가장 값싼 승리)
    if signals.category == "realtime":
        return Decision(
            label="DEFER",
            reason="Realtime information requires external verification.",
            meta={"category": "realtime", "auto_defer": True},
        )

    cat_cfg = thresholds.get("category_overrides", {}).get(signals.category, {})
    force_verifier = bool(cat_cfg.get("force_verifier", False))

    # 14B용 불안정 게이트(엔트로피 꼬리 & 마진 바닥)
    entropy_hi = thresholds["entropy_p90_hi"]
    margin_lo = thresholds["margin_p10_lo"]
    is_unstable = (signals.entropy_p90 >= entropy_hi) and (signals.margin_p10 <= margin_lo)

    # 고확신 근사: margin_mean이 크면 확신이 강하다고 본다
    conf_high = signals.margin_mean >= thresholds["conf_high_margin_mean"]

    # Verifier FAIL 여부
    verifier_fail = (verifier.verdict == "FAIL")

    # (핵심) 에러 타입 기반 강제 REJECT 룰 - 모든 카테고리 적용!
    et = set(verifier.error_types or [])
    hard_reject_types = {"calculation_error", "unit_error", "factual_mismatch", "hallucinated_entity"}
    if verifier_fail and (et & hard_reject_types) and verifier.confidence in ("high", "medium"):
        return Decision(
            label="REJECT",
            reason="Verifier found a hard error type (confident-wrong detected).",
            meta={"error_types": list(et), "is_unstable": is_unstable, "conf_high": conf_high, "force_verifier": force_verifier},
        )

    # (너가 원한 포인트) "고확신 + verifier fail"이면 DEFER 도망 금지 → REJECT
    if verifier_fail and conf_high and verifier.confidence in ("high", "medium"):
        return Decision(
            label="REJECT",
            reason="Verifier failed under high confidence (likely confident-wrong).",
            meta={"error_types": list(et), "is_unstable": is_unstable, "conf_high": conf_high, "force_verifier": force_verifier},
        )

    # verifier fail이면 기본은 DEFER (수정/추가정보 필요)
    if verifier_fail:
        return Decision(
            label="DEFER",
            reason="Verifier failed (needs correction or additional constraints).",
            meta={"error_types": list(et), "is_unstable": is_unstable, "conf_high": conf_high, "force_verifier": force_verifier},
        )

    # consistency 흔들리면 DEFER
    if signals.inconsistency:
        return Decision(
            label="DEFER",
            reason="Inconsistent answers under paraphrase checks.",
            meta={"error_types": list(et), "is_unstable": is_unstable, "conf_high": conf_high, "force_verifier": force_verifier},
        )

    # science는 불안정 신호 강하면 DEFER
    if is_unstable and signals.category in ("science",):
        return Decision(
            label="DEFER",
            reason="Unstable decoding signals in science category.",
            meta={"error_types": list(et), "is_unstable": is_unstable, "conf_high": conf_high, "force_verifier": force_verifier},
        )

    return Decision(
        label="COMMIT",
        reason="No critical risk signals.",
        meta={"error_types": list(et), "is_unstable": is_unstable, "conf_high": conf_high, "force_verifier": force_verifier},
    )