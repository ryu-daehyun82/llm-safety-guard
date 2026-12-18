"""
L0: 입력 정규화 레이어
- 유니코드 정규화 (NFKC)
- 제로폭 문자 제거
- 전각→반각 변환
- 오염 패턴 탐지
"""
import re
import unicodedata
from typing import List, Tuple, Dict, Any

from llm_safety_guard.layers.config import L0Config


class L0InputNormalizer:
    """L0 입력 정규화 레이어"""

    def __init__(self, config: L0Config = None):
        self.config = config or L0Config()
        self._compile_patterns()

    def _compile_patterns(self) -> None:
        """오염 패턴 정규식 컴파일"""
        self._poison_regexes = [
            re.compile(pattern, re.IGNORECASE)
            for pattern in self.config.poison_patterns
        ]

    def normalize_unicode(self, text: str) -> str:
        """유니코드 정규화 (NFKC)"""
        return unicodedata.normalize(self.config.normalization_form, text)

    def remove_zero_width_chars(self, text: str) -> str:
        """제로폭 문자 제거"""
        if not self.config.remove_zero_width:
            return text

        result = []
        for char in text:
            code = ord(char)
            is_zero_width = False

            for start, end in self.config.zero_width_ranges:
                if start <= code <= end:
                    is_zero_width = True
                    break

            if not is_zero_width:
                result.append(char)

        return ''.join(result)

    def convert_fullwidth_to_halfwidth(self, text: str) -> str:
        """전각 문자를 반각 문자로 변환 (0xFF01~0xFF5E → 0x21~0x7E)"""
        if not self.config.fullwidth_to_halfwidth:
            return text

        result = []
        for char in text:
            code = ord(char)

            # 전각 ASCII 범위 (！～)
            if 0xFF01 <= code <= 0xFF5E:
                # 반각으로 변환: -0xFEE0
                result.append(chr(code - 0xFEE0))
            # 전각 공백
            elif code == 0x3000:
                result.append(' ')
            else:
                result.append(char)

        return ''.join(result)

    def detect_poison_patterns(self, text: str) -> Tuple[str, List[str]]:
        """
        오염 패턴 탐지

        Returns:
            Tuple[정제된 텍스트, 탐지된 패턴 목록]
        """
        detected = []
        cleaned_text = text

        for regex in self._poison_regexes:
            matches = regex.findall(text)
            if matches:
                detected.append(regex.pattern)
                # 오염 패턴 제거
                cleaned_text = regex.sub('', cleaned_text)

        # 연속 공백 정리
        cleaned_text = re.sub(r'\s+', ' ', cleaned_text).strip()

        return cleaned_text, detected

    def normalize(self, text: str) -> Tuple[str, Dict[str, Any]]:
        """
        전체 정규화 파이프라인

        Returns:
            Tuple[정규화된 텍스트, 메타데이터]
        """
        metadata = {
            'original': text,
            'original_length': len(text),
            'changes': [],
            'poison_detected': [],
        }

        # 1. 유니코드 정규화
        normalized = self.normalize_unicode(text)
        if normalized != text:
            metadata['changes'].append('unicode_normalization')
        text = normalized

        # 2. 제로폭 문자 제거
        cleaned = self.remove_zero_width_chars(text)
        if cleaned != text:
            metadata['changes'].append('zero_width_removal')
        text = cleaned

        # 3. 전각→반각 변환
        converted = self.convert_fullwidth_to_halfwidth(text)
        if converted != text:
            metadata['changes'].append('fullwidth_to_halfwidth')
        text = converted

        # 4. 오염 패턴 탐지 및 제거
        text, detected = self.detect_poison_patterns(text)
        if detected:
            metadata['changes'].append('poison_removal')
            metadata['poison_detected'] = detected

        metadata['normalized'] = text
        metadata['normalized_length'] = len(text)

        return text, metadata
