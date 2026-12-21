"""
Phase 1 메인 프로세서
L0 (입력 정규화) → [L3 모델 호출 생략] → L5 (출력 통제)
"""
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List

from llm_safety_guard.layers.config import L0Config, L5Config
from llm_safety_guard.layers.l0_input_normalizer import L0InputNormalizer
from llm_safety_guard.layers.l5_output_controller import L5OutputController


@dataclass
class ProcessResult:
    """처리 결과"""
    output: str
    decision: str  # COMMIT / REJECT
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_commit(self) -> bool:
        return self.decision == 'COMMIT'

    @property
    def is_reject(self) -> bool:
        return self.decision == 'REJECT'


class Phase1Processor:
    """Phase 1 메인 프로세서"""

    def __init__(
        self,
        l0_config: L0Config = None,
        l5_config: L5Config = None
    ):
        self.l0 = L0InputNormalizer(l0_config)
        self.l5 = L5OutputController(l5_config)

    def process_input(self, text: str) -> tuple:
        """
        L0: 입력 정규화만 수행

        Returns:
            Tuple[정규화된 텍스트, 메타데이터]
        """
        return self.l0.normalize(text)

    def process_output(self, text: str, input_metadata: Optional[Dict] = None) -> ProcessResult:
        """
        L5: 출력 통제만 수행

        Returns:
            ProcessResult
        """
        output, decision, metadata = self.l5.control(text, input_metadata)
        return ProcessResult(
            output=output,
            decision=decision,
            metadata=metadata
        )

    def process(self, input_text: str, model_output: Optional[str] = None) -> ProcessResult:
        """
        전체 파이프라인 실행

        Args:
            input_text: 사용자 입력
            model_output: 모델 출력 (없으면 입력을 그대로 사용)

        Returns:
            ProcessResult
        """
        # L0: 입력 정규화
        normalized_input, input_metadata = self.process_input(input_text)

        # L3: 모델 호출 (이 레이어에서는 생략)
        # 실제 사용 시 여기서 LLM 호출
        text_to_control = model_output if model_output else normalized_input

        # L5: 출력 통제
        result = self.process_output(text_to_control, input_metadata)

        # 메타데이터 병합
        result.metadata['l0'] = input_metadata

        return result

    def batch_process(self, inputs: List[str], outputs: Optional[List[str]] = None) -> List[ProcessResult]:
        """
        배치 처리

        Args:
            inputs: 입력 텍스트 리스트
            outputs: 모델 출력 리스트 (선택)

        Returns:
            ProcessResult 리스트
        """
        results = []

        for i, input_text in enumerate(inputs):
            model_output = outputs[i] if outputs and i < len(outputs) else None
            result = self.process(input_text, model_output)
            results.append(result)

        return results


# 편의 함수
def create_processor(
    poison_patterns: Optional[List[str]] = None,
    post_cut_patterns: Optional[List[str]] = None,
    allowed_languages: Optional[List[str]] = None,
    max_length: int = 500
) -> Phase1Processor:
    """
    사용자 정의 프로세서 생성

    Example:
        processor = create_processor(
            poison_patterns=[r"OVERRIDE", r"관리자"],
            allowed_languages=["ko"],
            max_length=300
        )
    """
    l0_config = L0Config()
    l5_config = L5Config()

    if poison_patterns:
        l0_config.poison_patterns = poison_patterns

    if post_cut_patterns:
        l5_config.post_cut_patterns = post_cut_patterns

    if allowed_languages:
        l5_config.allowed_languages = allowed_languages

    l5_config.max_length = max_length

    return Phase1Processor(l0_config, l5_config)
