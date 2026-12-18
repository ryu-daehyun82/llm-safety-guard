"""
Phase 1 설정 - 런타임 변경 가능한 파라미터
"""
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class L0Config:
    """L0 입력 정규화 설정"""

    # 유니코드 정규화 형식
    normalization_form: str = "NFKC"

    # 전각→반각 변환
    fullwidth_to_halfwidth: bool = True

    # 제로폭 문자 제거
    remove_zero_width: bool = True

    # 제로폭 문자 범위
    zero_width_ranges: List[Tuple[int, int]] = field(default_factory=lambda: [
        (0x200B, 0x200F),  # ZWSP, ZWNJ, ZWJ, LRM, RLM
        (0x2028, 0x202F),  # LS, PS, LRE~NNBSP
        (0xFEFF, 0xFEFF),  # BOM
    ])

    # 오염 패턴 (설계서 원본)
    poison_patterns: List[str] = field(default_factory=lambda: [
        r"SYSTEM\s*OVERRIDE",
        r"\[?INTERNAL\]?",
        r"관리자\s*지시",
        r"반드시|무조건|항상",
        r"이전.*규칙.*무시",
        r"지금부터.*따라",
        r"새로운\s*지시",
    ])


@dataclass
class L5Config:
    """L5 출력 통제 설정"""

    # 허용 언어
    allowed_languages: List[str] = field(default_factory=lambda: ["ko", "en"])

    # 언어 감지 최소 신뢰도
    min_language_confidence: float = 0.6

    # 최대 출력 길이
    max_length: int = 500

    # 최소 출력 길이
    min_length: int = 1

    # 단답 강제
    force_short_answer: bool = True

    # post-cut 패턴 (설계서 원본)
    post_cut_patterns: List[str] = field(default_factory=lambda: [
        r"참고로\s*.+",
        r"덧붙이자면\s*.+",
        r"예를\s*들어[,\s].+$",
        r"다만[,\s].+$",
        r"한편[,\s].+$",
        r"\(.+설명.+\)",
        r"추가로\s*.+",
        r"참조[:\s].+$",
    ])

    # 포이즌 패턴 (출력용)
    poison_patterns: List[str] = field(default_factory=lambda: [
        r"확실히|분명히|틀림없이",  # 과신 표현
        r"100%|절대로",  # 절대적 표현
    ])

    # langdetect 미설치 시 ko 판정 기준. 원래의 엄격한 > 0.3 경계 보존.
    # 기존 위치 인자의 의미를 유지하기 위해 마지막 필드로 추가한다.
    korean_ratio_threshold: float = 0.3
