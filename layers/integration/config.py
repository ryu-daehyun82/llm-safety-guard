"""
Phase 5: 통합 설정
- EventType: 이벤트 타입 정의
- PipelineStage: 파이프라인 단계
- IntegrationConfig: 통합 설정
"""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, Any, List


class EventType(Enum):
    """이벤트 타입"""
    # 입력 처리
    INPUT_RECEIVED = auto()
    INPUT_NORMALIZED = auto()
    POISON_DETECTED = auto()

    # 모델 처리
    MODEL_SELECTED = auto()
    MODEL_EXECUTED = auto()
    MODEL_FALLBACK = auto()

    # 출력 처리
    OUTPUT_CONTROLLED = auto()
    OUTPUT_COMPLETED = auto()

    # 상태 변경
    STATE_CHANGED = auto()
    HEALTH_UPDATED = auto()

    # 에러
    ERROR_OCCURRED = auto()

    # 파이프라인
    PIPELINE_STARTED = auto()
    PIPELINE_COMPLETED = auto()


class PipelineStage(Enum):
    """파이프라인 단계"""
    INPUT = "input"
    NORMALIZE = "normalize"
    POISON_CHECK = "poison_check"
    ROUTE = "route"
    PARAMS = "params"
    EXECUTE = "execute"
    CONTROL = "control"
    OUTPUT = "output"


@dataclass
class IntegrationConfig:
    """통합 설정"""
    # 이벤트 버스
    enable_event_bus: bool = True
    max_event_history: int = 1000

    # 파이프라인
    max_retry: int = 3
    timeout_ms: int = 30000
    enable_cross_validation: bool = False
    stop_on_poison: bool = True

    # 로깅
    enable_logging: bool = True
    log_level: str = "INFO"

    # 폴백
    enable_fallback: bool = True
    fallback_on_error: bool = True