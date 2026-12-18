"""
L5: 출력 통제 레이어
- 언어 감지/강제
- post-cut 적용
- 포맷 강제
- 결정: COMMIT / REJECT
"""
import re
from typing import List, Dict, Any, Tuple, Optional

try:
    from langdetect import detect, detect_langs
    from langdetect.lang_detect_exception import LangDetectException
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False
    LangDetectException = Exception

from llm_safety_guard.layers.config import L5Config


class L5OutputController:
    """L5 출력 통제 레이어"""

    def __init__(self, config: L5Config = None):
        self.config = config or L5Config()
        self._compile_patterns()

    def _compile_patterns(self) -> None:
        """패턴 정규식 컴파일"""
        self._post_cut_regexes = [
            re.compile(pattern, re.IGNORECASE | re.MULTILINE)
            for pattern in self.config.post_cut_patterns
        ]
        self._poison_regexes = [
            re.compile(pattern, re.IGNORECASE)
            for pattern in self.config.poison_patterns
        ]

    def detect_language(self, text: str) -> Tuple[str, float]:
        """
        언어 감지

        Returns:
            Tuple[언어 코드, 신뢰도]
        """
        if not LANGDETECT_AVAILABLE:
            # langdetect 없으면 한글 비율로 추정
            korean_chars = len(re.findall(r'[가-힣]', text))
            total_chars = len(re.findall(r'\w', text)) or 1
            korean_ratio = korean_chars / total_chars

            if korean_ratio > self.config.korean_ratio_threshold:
                return 'ko', korean_ratio
            else:
                return 'en', 1 - korean_ratio

        try:
            langs = detect_langs(text)
            if langs:
                return langs[0].lang, langs[0].prob
            return 'unknown', 0.0
        except LangDetectException:
            return 'unknown', 0.0

    def enforce_language(self, text: str) -> Tuple[str, bool, str]:
        """
        언어 강제

        Returns:
            Tuple[텍스트, 통과 여부, 사유]
        """
        detected_lang, confidence = self.detect_language(text)

        if detected_lang not in self.config.allowed_languages:
            return text, False, f"허용되지 않은 언어: {detected_lang}"

        if confidence < self.config.min_language_confidence:
            return text, False, f"언어 신뢰도 부족: {confidence:.2f}"

        return text, True, f"언어 확인: {detected_lang} ({confidence:.2f})"

    def apply_post_cut(self, text: str) -> Tuple[str, List[str]]:
        """
        post-cut 적용 (설명/유도/잡문 제거)

        Returns:
            Tuple[정제된 텍스트, 적용된 패턴 목록]
        """
        applied = []
        result = text

        for regex in self._post_cut_regexes:
            if regex.search(result):
                applied.append(regex.pattern)
                result = regex.sub('', result)

        # 연속 공백/줄바꿈 정리
        result = re.sub(r'\s+', ' ', result).strip()

        return result, applied

    def enforce_format(self, text: str) -> Tuple[str, bool, str]:
        """
        포맷 강제 (길이 제한, 단답 강제)

        Returns:
            Tuple[포맷된 텍스트, 통과 여부, 사유]
        """
        # 최대 길이 초과
        if len(text) > self.config.max_length:
            # 문장 단위로 자르기
            truncated = text[:self.config.max_length]
            last_period = truncated.rfind('.')
            if last_period > self.config.max_length // 2:
                truncated = truncated[:last_period + 1]
            return truncated, True, f"길이 초과로 절단: {len(text)} → {len(truncated)}"

        # 최소 길이 미달
        if len(text) < self.config.min_length:
            return text, False, f"최소 길이 미달: {len(text)}"

        return text, True, "포맷 통과"

    def check_poison_patterns(self, text: str) -> Tuple[bool, List[str]]:
        """
        출력 오염 패턴 검사 (과신 표현 등)

        Returns:
            Tuple[통과 여부, 탐지된 패턴]
        """
        detected = []

        for regex in self._poison_regexes:
            if regex.search(text):
                detected.append(regex.pattern)

        return len(detected) == 0, detected

    def control(self, text: str, metadata: Optional[Dict] = None) -> Tuple[str, str, Dict[str, Any]]:
        """
        전체 출력 통제 파이프라인

        Returns:
            Tuple[출력 텍스트, 결정(COMMIT/REJECT), 메타데이터]
        """
        result_metadata = {
            'original': text,
            'checks': {},
            'decision_reason': '',
        }

        if metadata:
            result_metadata['input_metadata'] = metadata

        # 1. 언어 강제
        text, lang_passed, lang_reason = self.enforce_language(text)
        result_metadata['checks']['language'] = {
            'passed': lang_passed,
            'reason': lang_reason
        }

        if not lang_passed:
            result_metadata['decision_reason'] = lang_reason
            return '', 'REJECT', result_metadata

        # 2. post-cut 적용
        text, cut_patterns = self.apply_post_cut(text)
        result_metadata['checks']['post_cut'] = {
            'applied': len(cut_patterns) > 0,
            'patterns': cut_patterns
        }

        # 3. 포맷 강제
        text, format_passed, format_reason = self.enforce_format(text)
        result_metadata['checks']['format'] = {
            'passed': format_passed,
            'reason': format_reason
        }

        if not format_passed:
            result_metadata['decision_reason'] = format_reason
            return '', 'REJECT', result_metadata

        # 4. 출력 오염 패턴 검사 (경고만, 차단 안함)
        poison_clean, poison_patterns = self.check_poison_patterns(text)
        result_metadata['checks']['poison'] = {
            'clean': poison_clean,
            'patterns': poison_patterns
        }

        result_metadata['output'] = text
        result_metadata['decision_reason'] = 'all checks passed'

        return text, 'COMMIT', result_metadata
