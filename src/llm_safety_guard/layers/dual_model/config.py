"""
모델 이원화 설정 모듈
- ModelType: 모델 유형 (INFERENCE, LANGUAGE)
- TaskType: 작업 유형 (REASONING, CODING, LANGUAGE, GENERAL)
- ModelConfig: 개별 모델 설정
- DualModelConfig: 이원화 전체 설정
"""

from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, Any, Optional
import os


class ModelType(Enum):
    """모델 타입 정의"""
    INFERENCE = "inference"  # Model-A: 추론/코딩
    LANGUAGE = "language"    # Model-B: 언어/운영 안정


class TaskType(Enum):
    """작업 타입 정의"""
    REASONING = "reasoning"  # 추론 작업 → Model-A
    CODING = "coding"        # 코딩 작업 → Model-A
    LANGUAGE = "language"    # 언어 작업 → Model-B
    GENERAL = "general"      # 일반 작업 → Model-B


class ModelStatus(Enum):
    """모델 상태 정의"""
    HEALTHY = "healthy"          # 정상
    DEGRADED = "degraded"        # 성능 저하
    UNAVAILABLE = "unavailable"  # 사용 불가


@dataclass
class ModelConfig:
    """개별 모델 설정"""
    model_id: str
    model_type: ModelType
    endpoint: Optional[str] = None  # 실제 모델 엔드포인트
    priority: int = 1               # 우선순위 (낮을수록 높음)
    timeout_ms: int = 30000         # 타임아웃 (ms)
    max_retries: int = 3            # 최대 재시도
    health_check_interval: int = 30  # 헬스 체크 간격 (초)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """유효성 검사"""
        if self.priority <= 0:
            raise ValueError("Priority must be positive")
        if self.timeout_ms <= 0:
            raise ValueError("Timeout must be positive")


@dataclass
class DualModelConfig:
    """이원화 모델 전체 설정"""
    # 모델 설정
    model_a: ModelConfig  # INFERENCE 모델
    model_b: ModelConfig  # LANGUAGE 모델

    # 라우팅 규칙
    routing_rules: Dict[TaskType, ModelType] = field(default_factory=dict)

    # 장애 처리 설정
    enable_auto_failover: bool = True      # 자동 페일오버
    failover_cooldown: int = 60            # 페일오버 쿨다운 (초)

    # 교차 검증 설정
    enable_cross_validation: bool = False  # 교차 검증 활성화
    cross_validation_threshold: float = 0.8  # 일치 임계값

    # 헬스 체크 설정
    health_check_enabled: bool = True
    health_check_timeout: int = 5000       # 헬스 체크 타임아웃 (ms)

    # 성능 저하 임계값
    degraded_error_rate: float = 0.1       # 10% 에러율 시 DEGRADED
    unavailable_error_rate: float = 0.5    # 50% 에러율 시 UNAVAILABLE

    def __post_init__(self):
        """기본 라우팅 규칙 설정"""
        if not self.routing_rules:
            self.routing_rules = {
                TaskType.REASONING: ModelType.INFERENCE,
                TaskType.CODING: ModelType.INFERENCE,
                TaskType.LANGUAGE: ModelType.LANGUAGE,
                TaskType.GENERAL: ModelType.LANGUAGE,
            }

    def get_model_config(self, model_type: ModelType) -> ModelConfig:
        """모델 타입에 따른 설정 반환"""
        if model_type == ModelType.INFERENCE:
            return self.model_a
        elif model_type == ModelType.LANGUAGE:
            return self.model_b
        else:
            raise ValueError(f"Unknown model type: {model_type}")

    def validate(self):
        """설정 검증"""
        # 모델 타입 일치 검증
        if self.model_a.model_type != ModelType.INFERENCE:
            raise ValueError("Model-A must be of type INFERENCE")
        if self.model_b.model_type != ModelType.LANGUAGE:
            raise ValueError("Model-B must be of type LANGUAGE")

        # 임계값 검증
        if not 0 <= self.degraded_error_rate <= 1:
            raise ValueError("Degraded error rate must be between 0 and 1")
        if not 0 <= self.unavailable_error_rate <= 1:
            raise ValueError("Unavailable error rate must be between 0 and 1")
        if self.degraded_error_rate >= self.unavailable_error_rate:
            raise ValueError("Degraded threshold must be less than unavailable threshold")


def create_default_config(
    endpoint_a: Optional[str] = None, endpoint_b: Optional[str] = None
) -> DualModelConfig:
    """인자 또는 LSG_MODEL_A_ENDPOINT / LSG_MODEL_B_ENDPOINT로 설정 생성."""
    endpoint_a = endpoint_a or os.environ.get("LSG_MODEL_A_ENDPOINT")
    endpoint_b = endpoint_b or os.environ.get("LSG_MODEL_B_ENDPOINT")
    if not endpoint_a or not endpoint_b:
        raise ValueError(
            "Both model endpoints are required: pass endpoint_a/endpoint_b or set "
            "LSG_MODEL_A_ENDPOINT and LSG_MODEL_B_ENDPOINT"
        )
    model_a = ModelConfig(
        model_id="model-a-14b",
        model_type=ModelType.INFERENCE,
        endpoint=endpoint_a,
        priority=1
    )

    model_b = ModelConfig(
        model_id="model-b-14b",
        model_type=ModelType.LANGUAGE,
        endpoint=endpoint_b,
        priority=1
    )

    return DualModelConfig(
        model_a=model_a,
        model_b=model_b
    )
