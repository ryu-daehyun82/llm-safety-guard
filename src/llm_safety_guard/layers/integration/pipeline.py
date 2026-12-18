"""
추론 파이프라인
- 전체 추론 흐름 관리
- Phase 1-4 통합
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
import time
import logging

from llm_safety_guard.layers.integration.config import EventType, PipelineStage, IntegrationConfig
from llm_safety_guard.layers.integration.event_bus import EventBus

# Phase 1 imports
from llm_safety_guard.layers.config import L0Config, L5Config
from llm_safety_guard.layers.l0_input_normalizer import L0InputNormalizer
from llm_safety_guard.layers.l5_output_controller import L5OutputController

# Phase 3 imports
from llm_safety_guard.layers.variable_params import VariableParamsController, RiskSignalType

# Phase 4 imports
from llm_safety_guard.layers.dual_model import (
    ModelOrchestrator, TaskType, ExecutionResult
)

logger = logging.getLogger(__name__)


@dataclass
class PipelineRequest:
    """파이프라인 요청"""
    input_text: str
    task_type: TaskType = TaskType.GENERAL
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> Dict:
        return {
            'input_text': self.input_text[:50] + '...' if len(self.input_text) > 50 else self.input_text,
            'task_type': self.task_type.value,
            'metadata': self.metadata,
            'timestamp': self.timestamp.isoformat()
        }


@dataclass
class PipelineResult:
    """파이프라인 결과"""
    success: bool
    output: str
    decision: str  # COMMIT / REJECT
    stages_completed: List[PipelineStage] = field(default_factory=list)
    execution_result: Optional[ExecutionResult] = None
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    latency_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            'success': self.success,
            'output': self.output[:100] + '...' if len(self.output) > 100 else self.output,
            'decision': self.decision,
            'stages_completed': [s.value for s in self.stages_completed],
            'errors': self.errors,
            'warnings': self.warnings,
            'latency_ms': self.latency_ms
        }


class InferencePipeline:
    """추론 파이프라인"""

    def __init__(
        self,
        config: IntegrationConfig,
        input_normalizer: L0InputNormalizer,
        output_controller: L5OutputController,
        model_orchestrator: ModelOrchestrator,
        variable_controller: VariableParamsController,
        event_bus: Optional[EventBus] = None
    ):
        """
        Args:
            config: 통합 설정
            input_normalizer: L0 입력 정규화기
            output_controller: L5 출력 통제기
            model_orchestrator: 모델 오케스트레이터 (Phase 4)
            variable_controller: 가변 파라미터 컨트롤러 (Phase 3)
            event_bus: 이벤트 버스 (선택)
        """
        self.config = config
        self.input_normalizer = input_normalizer
        self.output_controller = output_controller
        self.model_orchestrator = model_orchestrator
        self.variable_controller = variable_controller
        self.event_bus = event_bus

        # 통계
        self.run_count = 0
        self.success_count = 0
        self.error_count = 0

    def _publish(self, event_type: EventType, data: Any, source: str = "pipeline") -> None:
        """이벤트 발행 (헬퍼)"""
        if self.config.enable_event_bus and self.event_bus:
            self.event_bus.publish(event_type, data, source)

    def run(self, request: PipelineRequest) -> PipelineResult:
        """
        파이프라인 실행

        Args:
            request: 파이프라인 요청

        Returns:
            PipelineResult: 실행 결과
        """
        start_time = time.time()
        self.run_count += 1

        result = PipelineResult(
            success=False,
            output="",
            decision="REJECT",
            stages_completed=[],
            metadata={'request': request.to_dict()}
        )

        self._publish(EventType.PIPELINE_STARTED, request.to_dict())

        try:
            # Stage 1: 입력 수신
            result.stages_completed.append(PipelineStage.INPUT)
            self._publish(EventType.INPUT_RECEIVED, request.input_text, "L0")

            # Stage 2: 입력 정규화 (L0)
            normalized_text, norm_metadata = self.input_normalizer.normalize(request.input_text)
            result.stages_completed.append(PipelineStage.NORMALIZE)
            self._publish(EventType.INPUT_NORMALIZED, norm_metadata, "L0")

            # Stage 3: 포이즌 검사
            result.stages_completed.append(PipelineStage.POISON_CHECK)
            poison_detected = norm_metadata.get('poison_detected', [])

            if poison_detected:
                self._publish(EventType.POISON_DETECTED, poison_detected, "L0")
                result.warnings.append(f"Poison detected: {poison_detected}")

                # 위험 신호 보고 (Phase 3)
                self.variable_controller.report_risk_signal(
                    RiskSignalType.POISON_DETECTED,
                    severity=1.0,
                    metadata={'patterns': poison_detected}
                )

                if self.config.stop_on_poison:
                    result.errors.append("Pipeline stopped due to poison detection")
                    result.decision = "REJECT"
                    result.latency_ms = (time.time() - start_time) * 1000
                    self.error_count += 1
                    return result

            # Stage 4: 모델 라우팅 (Phase 4)
            result.stages_completed.append(PipelineStage.ROUTE)
            model_type = self.model_orchestrator.router.route(request.task_type)
            self._publish(EventType.MODEL_SELECTED, model_type.value, "router")

            # Stage 5: 파라미터 조회 (Phase 3)
            result.stages_completed.append(PipelineStage.PARAMS)
            params = self.variable_controller.get_current_params()
            result.metadata['params'] = params.to_dict()

            # Stage 6: 모델 실행 (Phase 4)
            result.stages_completed.append(PipelineStage.EXECUTE)

            if self.config.enable_cross_validation:
                validation_result = self.model_orchestrator.cross_validate(
                    request.task_type, normalized_text
                )
                exec_result = validation_result.model_a_result
                result.metadata['cross_validation'] = {
                    'match': validation_result.match,
                    'confidence': validation_result.confidence
                }
            else:
                exec_result = self.model_orchestrator.execute(
                    request.task_type, normalized_text
                )

            result.execution_result = exec_result
            self._publish(EventType.MODEL_EXECUTED, exec_result.to_dict(), "orchestrator")

            if exec_result.fallback_used:
                self._publish(EventType.MODEL_FALLBACK, exec_result.model_used.value, "orchestrator")
                result.warnings.append(f"Fallback used: {exec_result.model_used.value}")

            if not exec_result.success:
                result.errors.append(exec_result.error_message or "Model execution failed")
                result.decision = "REJECT"
                result.latency_ms = (time.time() - start_time) * 1000
                self.error_count += 1
                return result

            # 모델 출력 추출
            model_output = self._extract_output(exec_result.output)

            # Stage 7: 출력 통제 (L5)
            result.stages_completed.append(PipelineStage.CONTROL)
            controlled_output, decision, control_metadata = self.output_controller.control(
                model_output, norm_metadata
            )
            self._publish(EventType.OUTPUT_CONTROLLED, control_metadata, "L5")

            result.decision = decision
            result.metadata['output_control'] = control_metadata

            if decision == "REJECT":
                result.errors.append(control_metadata.get('decision_reason', 'Output rejected'))
                result.latency_ms = (time.time() - start_time) * 1000
                self.error_count += 1
                return result

            # Stage 8: 최종 출력
            result.stages_completed.append(PipelineStage.OUTPUT)
            result.output = controlled_output
            result.success = True
            self._publish(EventType.OUTPUT_COMPLETED, controlled_output[:100], "pipeline")

            # 성공 시 안정 신호 보고
            self.variable_controller.report_stability()
            self.success_count += 1

        except Exception as e:
            logger.error(f"Pipeline error: {e}")
            result.errors.append(str(e))
            self._publish(EventType.ERROR_OCCURRED, str(e), "pipeline")
            self.error_count += 1

        result.latency_ms = (time.time() - start_time) * 1000
        self._publish(EventType.PIPELINE_COMPLETED, result.to_dict())

        return result

    def _extract_output(self, output: Any) -> str:
        """
        모델 출력에서 텍스트 추출

        Args:
            output: 모델 출력 (str 또는 dict)

        Returns:
            str: 텍스트 출력
        """
        if isinstance(output, str):
            return output
        elif isinstance(output, dict):
            # 시뮬레이션 출력 처리
            return output.get('result', str(output))
        else:
            return str(output)

    def get_status(self) -> Dict:
        """상태 조회"""
        return {
            'run_count': self.run_count,
            'success_count': self.success_count,
            'error_count': self.error_count,
            'success_rate': self.success_count / self.run_count if self.run_count > 0 else 0.0,
            'config': {
                'enable_event_bus': self.config.enable_event_bus,
                'enable_cross_validation': self.config.enable_cross_validation,
                'stop_on_poison': self.config.stop_on_poison
            }
        }

    def reset_stats(self) -> None:
        """통계 초기화"""
        self.run_count = 0
        self.success_count = 0
        self.error_count = 0
        logger.info("Pipeline stats reset")