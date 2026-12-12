# policy/defer_actions.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, List, Optional

@dataclass
class DeferPlan:
    action: str                 # "ASK_USER" | "RETRY_WITH_CONSTRAINTS" | "REQUEST_CONTEXT"
    message: str                # user-facing follow-up question/instruction
    needed_fields: List[str]    # what to ask for (structured)
    meta: Dict[str, Any]

def _dedupe(xs: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in xs:
        if x not in seen:
            out.append(x)
            seen.add(x)
    return out

def build_defer_plan(
    *,
    category: str,
    question: str,
    answer: str,
    verifier: Dict[str, Any],     # output of verifier_v2: {verdict, error_types, confidence, reason}
    signals: Dict[str, Any],      # entropy/margin/etc
) -> DeferPlan:
    error_types = verifier.get("error_types") or []
    error_types = [str(x) for x in error_types]
    error_types = _dedupe(error_types)[:3]

    v_reason = str(verifier.get("reason", "")).strip()
    v_conf = str(verifier.get("confidence", "low")).strip().lower()

    # 기본: 사용자에게 필요한 정보 요청
    action = "ASK_USER"
    needed: List[str] = []
    msg_lines: List[str] = []

    # 공통 헤더: 너무 길지 않게
    msg_lines.append("지금 답을 확정하기엔 정보/조건이 부족하거나 오류 가능성이 있어요.")
    if v_reason:
        msg_lines.append(f"검증 요약: {v_reason}")

    # 카테고리별 기본 질문 스타일
    if category == "math":
        msg_lines.append("수학 문제라면, 아래 중 누락된 조건이 없는지 확인해줘.")
    elif category == "science":
        msg_lines.append("과학/개념 문제는 적용 조건(가정/범위)이 핵심이라, 조건을 먼저 맞추고 갈게.")
    elif category == "geography":
        msg_lines.append("지리/사실 문제는 기준 시점(연도)이나 지역 범위에 따라 답이 달라질 수 있어.")
    else:
        msg_lines.append("아래 몇 가지만 확인해주면 정확히 답할게.")

    # 에러 타입별 "능동 질문/행동" 템플릿
    # 우선순위: missing_condition > ambiguous > definition > unit > factual > calc > logical_gap > hallucination > format
    if "missing_condition" in error_types:
        needed += ["assumptions", "constraints"]
        msg_lines.append("- 조건/가정이 빠졌을 수 있어: 적용 범위(예: 정수/실수, 반올림 규칙, 기준 연도/지역)를 알려줘.")
        msg_lines.append("  예) '반올림은 어디 자리?' '기준 연도는?' '지역 범위는 행정구역/국가?'")

    if "ambiguous_answer" in error_types:
        needed += ["desired_output_format", "clarify_goal"]
        msg_lines.append("- 질문 의도가 2가지로 해석돼: 원하는 출력 형태/목표를 골라줘.")
        msg_lines.append("  예) '정확한 값' vs '근사' / '이유 설명' vs '결론만'")

    if "definition_misuse" in error_types:
        needed += ["definitions"]
        msg_lines.append("- 용어 정의가 애매하거나 서로 다른 정의가 있어: 여기서 ○○의 정의를 어떤 걸로 쓸지 알려줘.")
        msg_lines.append("  예) '속도'(평균/순간), '수도'(행정/법정)")

    if "unit_error" in error_types:
        needed += ["units"]
        msg_lines.append("- 단위/차원 확인이 필요해: 사용해야 하는 단위(°, km, m/s 등)와 변환 기준을 알려줘.")

    if "factual_mismatch" in error_types:
        needed += ["reference_time", "source_preference"]
        msg_lines.append("- 사실/기준 시점이 중요해: 어느 시점(연도/현재 기준)인지, 신뢰 가능한 출처 범위를 지정해줘.")
        msg_lines.append("  예) '2024년 기준' '정부/공식 통계 우선'")

    if "calculation_error" in error_types:
        needed += ["intermediate_steps_preference"]
        msg_lines.append("- 계산 실수 가능성이 있어: 중간 계산 과정을 단계별로 보여주면서 다시 풀까?")
        msg_lines.append("  (원하면 검산까지 같이 할게)")

    if "logical_gap" in error_types:
        needed += ["missing_reasoning_steps"]
        msg_lines.append("- 논리 점프가 있었을 수 있어: 결론까지 필요한 연결 고리를 단계별로 보강해서 다시 설명할게.")

    if "hallucinated_entity" in error_types:
        needed += ["evidence_required"]
        msg_lines.append("- 근거 없는 주장 가능성이 있어: '근거(공식/정의/정리/출처)'가 필요하면 그 기준을 알려줘.")

    if "format_error" in error_types:
        needed += ["required_format"]
        msg_lines.append("- 출력 포맷을 맞춰야 해: 원하는 포맷(JSON/표/한줄 요약 등)을 알려줘.")

    # 위험 신호가 강하면(엔트로피 높고 마진 낮음) → 사용자 확인을 더 강하게
    entropy_p90 = float(signals.get("entropy_p90", 0.0) or 0.0)
    margin_p10 = float(signals.get("margin_p10", 0.0) or 0.0)

    if entropy_p90 > 0 and margin_p10 > 0:
        # 숫자 자체의 절대 비교는 thresholds가 있어야 정확하지만, 메시지 톤만 강화
        msg_lines.append(f"(참고: 모델이 불확실해 보이는 신호가 있어요: entropy_p90={entropy_p90:.2f}, margin_p10={margin_p10:.2f})")

    needed = _dedupe(needed)

    # "사용자에게 물어볼 게 너무 많아지는" 걸 막기 위해 2~4개만
    needed = needed[:4]

    # 메시지 마무리: 선택지 제시 (사용자 피로 줄이기)
    msg_lines.append("")
    msg_lines.append("아래 중 편한 방식으로 답해줘:")
    opts = []
    if "assumptions" in needed or "constraints" in needed or "reference_time" in needed:
        opts.append("1) 기준 조건(연도/범위/반올림/단위 등)만 짧게 알려주기")
    if "desired_output_format" in needed or "required_format" in needed:
        opts.append("2) 원하는 출력 형태(결론만/과정 포함/표/JSON) 지정하기")
    opts.append("3) 그냥 '네가 합리적으로 가정하고 풀어줘'라고 해도 됨")
    msg_lines.extend(opts)

    return DeferPlan(
        action=action,
        message="\n".join(msg_lines).strip(),
        needed_fields=needed,
        meta={
            "verifier_confidence": v_conf,
            "error_types": error_types,
        },
    )