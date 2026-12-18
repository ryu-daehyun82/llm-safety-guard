"""
모델 오케스트레이터
- 모델 실행 및 결과 반환
- 폴백 처리
- 교차 검증
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, Any, Optional, Callable, Tuple
import time
import logging

from llm_safety_guard.layers.dual_model.config import ModelType, TaskType, DualModelConfig, ModelStatus
from llm_safety_guard.layers.dual_model.router import DualModelRouter
from llm_safety_guard.layers.dual_model.health import HealthChecker, ModelHealth

logger = logging.getLogger(__name__)


@dataclass
class ExecutionResult:
    """실행 결과"""
    success: bool
    model_used: ModelType
    output: Any
    latency_ms: float
    fallback_used: bool = False
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> Dict:
        """딕셔너리 변환"""
        return {
            'success': self.success,
            'model_used': self.model_used.value,
            'output': self.output,
            'latency_ms': self.latency_ms,
            'fallback_used': self.fallback_used,
            'error_message': self.error_message,
            'metadata': self.metadata,
            'timestamp': self.timestamp.isoformat()
        }


@dataclass
class ValidationResult:
    """교차 검증 결과"""
    match: bool
    confidence: float
    model_a_result: ExecutionResult
    model_b_result: ExecutionResult
    differences: list = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> Dict:
        """딕셔너리 변환"""
        return {
            'match': self.match,
            'confidence': self.confidence,
            'model_a_result': self.model_a_result.to_dict(),
            'model_b_result': self.model_b_result.to_dict(),
            'differences': self.differences,
            'timestamp': self.timestamp.isoformat()
        }


class ModelOrchestrator:
    """모델 오케스트레이터"""

    def __init__(self, config: DualModelConfig,
                 executor_fn: Optional[Callable[[ModelType, Any], Tuple[bool, Any]]] = None):
        """
        Args:
            config: 이원화 모델 설정
            executor_fn: 실제 모델 실행 함수 (None이면 시뮬레이션)
        """
        self.config = config
        self.router = DualModelRouter(config)
        self.health_checker = HealthChecker(config)
        self.executor_fn = executor_fn

        # 통계
        self.execution_count = 0
        self.fallback_count = 0
        self.cross_validation_count = 0

    def execute(self, task_type: TaskType, input_data: Any,
                force_model: Optional[ModelType] = None) -> ExecutionResult:
        """
        작업 실행

        Args:
            task_type: 작업 유형
            input_data: 입력 데이터
            force_model: 강제 모델 지정

        Returns:
            실행 결과
        """
        start_time = time.time()
        self.execution_count += 1

        # 모델 라우팅
        model_type = self.router.route(task_type, force_model)

        # 모델 사용 가능 여부 확인
        if not self.health_checker.is_available(model_type):
            logger.warning(f"Model {model_type} is unavailable, trying fallback")
            return self.execute_with_fallback(task_type, input_data)

        # 모델 실행
        try:
            success, output = self._execute_model(model_type, input_data)
            latency_ms = (time.time() - start_time) * 1000

            # 헬스 체크 업데이트
            if success:
                self.health_checker.report_success(model_type, latency_ms)
            else:
                self.health_checker.report_failure(model_type, "Execution failed")

            return ExecutionResult(
                success=success,
                model_used=model_type,
                output=output,
                latency_ms=latency_ms,
                fallback_used=False,
                error_message=None if success else "Execution failed"
            )

        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            self.health_checker.report_failure(model_type, str(e))
            logger.error(f"Execution error for {model_type}: {e}")

            return ExecutionResult(
                success=False,
                model_used=model_type,
                output=None,
                latency_ms=latency_ms,
                fallback_used=False,
                error_message=str(e)
            )

    def execute_with_fallback(self, task_type: TaskType,
                               input_data: Any) -> ExecutionResult:
        """
        폴백 포함 실행

        Args:
            task_type: 작업 유형
            input_data: 입력 데이터

        Returns:
            실행 결과
        """
        start_time = time.time()

        # 기본 모델 라우팅
        primary_model = self.router.route(task_type)

        # 기본 모델 시도
        if self.health_checker.is_available(primary_model):
            try:
                success, output = self._execute_model(primary_model, input_data)
                latency_ms = (time.time() - start_time) * 1000

                if success:
                    self.health_checker.report_success(primary_model, latency_ms)
                    return ExecutionResult(
                        success=True,
                        model_used=primary_model,
                        output=output,
                        latency_ms=latency_ms,
                        fallback_used=False
                    )
                else:
                    self.health_checker.report_failure(primary_model, "Execution failed")

            except Exception as e:
                self.health_checker.report_failure(primary_model, str(e))
                logger.warning(f"Primary model {primary_model} failed: {e}")

        # 폴백 모델 시도
        fallback_model = self.router.get_fallback(primary_model)
        self.fallback_count += 1

        if fallback_model != primary_model and self.health_checker.is_available(fallback_model):
            try:
                success, output = self._execute_model(fallback_model, input_data)
                latency_ms = (time.time() - start_time) * 1000

                if success:
                    self.health_checker.report_success(fallback_model, latency_ms)

                return ExecutionResult(
                    success=success,
                    model_used=fallback_model,
                    output=output,
                    latency_ms=latency_ms,
                    fallback_used=True,
                    error_message=None if success else "Fallback execution failed"
                )

            except Exception as e:
                self.health_checker.report_failure(fallback_model, str(e))
                logger.error(f"Fallback model {fallback_model} also failed: {e}")

        # 모든 모델 실패
        latency_ms = (time.time() - start_time) * 1000
        return ExecutionResult(
            success=False,
            model_used=primary_model,
            output=None,
            latency_ms=latency_ms,
            fallback_used=True,
            error_message="All models failed"
        )

    def cross_validate(self, task_type: TaskType,
                       input_data: Any) -> ValidationResult:
        """
        교차 검증 실행

        Args:
            task_type: 작업 유형
            input_data: 입력 데이터

        Returns:
            검증 결과
        """
        self.cross_validation_count += 1

        # 양쪽 모델 실행
        model_a, model_b = self.router.get_both_models()

        result_a = self.execute(task_type, input_data, force_model=model_a)
        result_b = self.execute(task_type, input_data, force_model=model_b)

        # 결과 비교
        match, confidence, differences = self._compare_results(result_a, result_b)

        return ValidationResult(
            match=match,
            confidence=confidence,
            model_a_result=result_a,
            model_b_result=result_b,
            differences=differences
        )

    def _execute_model(self, model_type: ModelType,
                       input_data: Any) -> Tuple[bool, Any]:
        """
        모델 실행 (내부)

        Args:
            model_type: 모델 타입
            input_data: 입력 데이터

        Returns:
            (성공 여부, 출력)
        """
        if self.executor_fn:
            return self.executor_fn(model_type, input_data)

        # 시뮬레이션: 기본적으로 성공
        output = {
            'model': model_type.value,
            'input': input_data,
            'result': f"Simulated output from {model_type.value}"
        }
        return (True, output)

    def _compare_results(self, result_a: ExecutionResult,
                         result_b: ExecutionResult) -> Tuple[bool, float, list]:
        """
        결과 비교

        Args:
            result_a: Model-A 결과
            result_b: Model-B 결과

        Returns:
            (일치 여부, 신뢰도, 차이점 목록)
        """
        differences = []

        # 둘 다 실패한 경우
        if not result_a.success and not result_b.success:
            return (True, 0.0, ["Both models failed"])

        # 하나만 실패한 경우
        if result_a.success != result_b.success:
            differences.append("Success status mismatch")
            return (False, 0.0, differences)

        # 출력 비교 (간단한 문자열 비교)
        output_a = str(result_a.output)
        output_b = str(result_b.output)

        if output_a == output_b:
            return (True, 1.0, [])

        # 부분 일치 확인 (간단한 유사도)
        common_chars = sum(1 for a, b in zip(output_a, output_b) if a == b)
        max_len = max(len(output_a), len(output_b))
        similarity = common_chars / max_len if max_len > 0 else 0.0

        if similarity >= self.config.cross_validation_threshold:
            return (True, similarity, ["Minor differences in output"])

        differences.append(f"Output mismatch (similarity: {similarity:.2f})")
        return (False, similarity, differences)

    def get_status(self) -> Dict:
        """
        오케스트레이터 상태 반환

        Returns:
            상태 정보
        """
        return {
            'health': self.health_checker.get_all_status(),
            'routing_rules': {
                task.value: model.value
                for task, model in self.router.get_routing_rules().items()
            },
            'cross_validation_enabled': self.router.is_cross_validation_enabled(),
            'auto_failover_enabled': self.config.enable_auto_failover,
            'statistics': {
                'execution_count': self.execution_count,
                'fallback_count': self.fallback_count,
                'cross_validation_count': self.cross_validation_count
            }
        }

    def reset_stats(self) -> None:
        """통계 초기화"""
        self.execution_count = 0
        self.fallback_count = 0
        self.cross_validation_count = 0
        self.health_checker.reset_stats()
        self.router.clear_fallback_history()
        logger.info("Orchestrator stats reset")