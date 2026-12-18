"""
모델 헬스 체커
- 모델 상태 모니터링
- 장애 감지 및 복구 보고
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, Optional, Callable
import logging

from llm_safety_guard.layers.dual_model.config import ModelType, ModelStatus, DualModelConfig

logger = logging.getLogger(__name__)


@dataclass
class ModelHealth:
    """모델 건강 상태"""
    status: ModelStatus = ModelStatus.HEALTHY
    latency_ms: float = 0.0
    error_rate: float = 0.0
    last_check: datetime = field(default_factory=datetime.now)
    error_count: int = 0
    success_count: int = 0
    total_requests: int = 0
    last_error: Optional[str] = None

    def record_request(self, success: bool, latency_ms: float,
                       error_msg: Optional[str] = None) -> None:
        """
        요청 결과 기록

        Args:
            success: 성공 여부
            latency_ms: 지연 시간 (ms)
            error_msg: 에러 메시지 (실패 시)
        """
        self.total_requests += 1
        self.latency_ms = latency_ms
        self.last_check = datetime.now()

        if success:
            self.success_count += 1
        else:
            self.error_count += 1
            self.last_error = error_msg

        # 에러율 계산
        if self.total_requests > 0:
            self.error_rate = self.error_count / self.total_requests

    def update_status(self, degraded_threshold: float = 0.1,
                      unavailable_threshold: float = 0.5) -> None:
        """
        에러율 기반 상태 업데이트

        Args:
            degraded_threshold: 성능 저하 임계값
            unavailable_threshold: 사용 불가 임계값
        """
        if self.error_rate >= unavailable_threshold:
            self.status = ModelStatus.UNAVAILABLE
        elif self.error_rate >= degraded_threshold:
            self.status = ModelStatus.DEGRADED
        else:
            self.status = ModelStatus.HEALTHY

    def reset(self) -> None:
        """통계 초기화"""
        self.status = ModelStatus.HEALTHY
        self.latency_ms = 0.0
        self.error_rate = 0.0
        self.error_count = 0
        self.success_count = 0
        self.total_requests = 0
        self.last_error = None
        self.last_check = datetime.now()

    def to_dict(self) -> Dict:
        """딕셔너리 변환"""
        return {
            'status': self.status.value,
            'latency_ms': self.latency_ms,
            'error_rate': self.error_rate,
            'last_check': self.last_check.isoformat(),
            'error_count': self.error_count,
            'success_count': self.success_count,
            'total_requests': self.total_requests,
            'last_error': self.last_error
        }


class HealthChecker:
    """모델 헬스 체커"""

    def __init__(self, config: DualModelConfig,
                 health_check_fn: Optional[Callable[[ModelType], bool]] = None):
        """
        Args:
            config: 이원화 모델 설정
            health_check_fn: 실제 헬스 체크 함수 (None이면 시뮬레이션)
        """
        self.config = config
        self.health_check_fn = health_check_fn

        # 각 모델별 건강 상태 초기화
        self.health_status: Dict[ModelType, ModelHealth] = {
            ModelType.INFERENCE: ModelHealth(),
            ModelType.LANGUAGE: ModelHealth()
        }

    def check_model(self, model_type: ModelType) -> ModelHealth:
        """
        단일 모델 헬스 체크

        Args:
            model_type: 체크할 모델 타입

        Returns:
            모델 건강 상태
        """
        import time
        start_time = time.time()

        try:
            if self.health_check_fn:
                # 실제 헬스 체크 함수 호출
                success = self.health_check_fn(model_type)
            else:
                # 시뮬레이션: 기본적으로 성공
                success = True

            latency_ms = (time.time() - start_time) * 1000
            error_msg = None if success else "Health check failed"

        except Exception as e:
            success = False
            latency_ms = (time.time() - start_time) * 1000
            error_msg = str(e)
            logger.error(f"Health check error for {model_type}: {e}")

        # 상태 업데이트
        health = self.health_status[model_type]
        health.record_request(success, latency_ms, error_msg)
        health.update_status(
            self.config.degraded_error_rate,
            self.config.unavailable_error_rate
        )

        logger.debug(f"Health check for {model_type}: {health.status.value}, "
                    f"latency: {latency_ms:.2f}ms, error_rate: {health.error_rate:.2f}")

        return health

    def check_all(self) -> Dict[ModelType, ModelHealth]:
        """
        모든 모델 헬스 체크

        Returns:
            모든 모델의 건강 상태
        """
        results = {}
        for model_type in [ModelType.INFERENCE, ModelType.LANGUAGE]:
            try:
                health = self.check_model(model_type)
                results[model_type] = health
            except Exception as e:
                logger.error(f"Failed to check {model_type}: {e}")
                results[model_type] = self.health_status[model_type]

        return results

    def is_available(self, model_type: ModelType) -> bool:
        """
        모델 사용 가능 여부

        Args:
            model_type: 확인할 모델 타입

        Returns:
            사용 가능하면 True
        """
        health = self.health_status.get(model_type)
        if health is None:
            return False

        return health.status != ModelStatus.UNAVAILABLE

    def is_healthy(self, model_type: ModelType) -> bool:
        """
        모델 정상 상태 여부

        Args:
            model_type: 확인할 모델 타입

        Returns:
            정상 상태면 True
        """
        health = self.health_status.get(model_type)
        if health is None:
            return False

        return health.status == ModelStatus.HEALTHY

    def report_failure(self, model_type: ModelType,
                       error_msg: str = "Request failed") -> None:
        """
        모델 실패 보고

        Args:
            model_type: 실패한 모델 타입
            error_msg: 에러 메시지
        """
        health = self.health_status.get(model_type)
        if health:
            health.record_request(False, 0, error_msg)
            health.update_status(
                self.config.degraded_error_rate,
                self.config.unavailable_error_rate
            )
            logger.warning(f"Reported failure for {model_type}: {error_msg}")

    def report_success(self, model_type: ModelType, latency_ms: float) -> None:
        """
        모델 성공 보고

        Args:
            model_type: 성공한 모델 타입
            latency_ms: 지연 시간 (ms)
        """
        health = self.health_status.get(model_type)
        if health:
            health.record_request(True, latency_ms)
            health.update_status(
                self.config.degraded_error_rate,
                self.config.unavailable_error_rate
            )

    def report_recovery(self, model_type: ModelType) -> None:
        """
        모델 복구 보고

        Args:
            model_type: 복구된 모델 타입
        """
        health = self.health_status.get(model_type)
        if health:
            # 에러 카운트 절반으로 감소 (점진적 복구)
            health.error_count = max(0, health.error_count // 2)
            if health.total_requests > 0:
                health.error_rate = health.error_count / health.total_requests
            health.update_status(
                self.config.degraded_error_rate,
                self.config.unavailable_error_rate
            )
            logger.info(f"Reported recovery for {model_type}")

    def get_status(self, model_type: ModelType) -> ModelHealth:
        """현재 상태 반환"""
        return self.health_status.get(model_type, ModelHealth(status=ModelStatus.UNAVAILABLE))

    def get_all_status(self) -> Dict[ModelType, Dict]:
        """모든 모델 상태 반환"""
        return {
            model_type: health.to_dict()
            for model_type, health in self.health_status.items()
        }

    def reset_stats(self, model_type: Optional[ModelType] = None) -> None:
        """
        통계 초기화

        Args:
            model_type: 초기화할 모델 (None이면 전체)
        """
        if model_type:
            if model_type in self.health_status:
                self.health_status[model_type].reset()
        else:
            for health in self.health_status.values():
                health.reset()

        logger.info(f"Reset stats for {model_type or 'all models'}")