"""
이원화 모델 라우터
- 작업 유형별 모델 라우팅
- 폴백 처리
"""

from typing import Dict, Optional
from datetime import datetime, timedelta
import logging

from llm_safety_guard.layers.dual_model.config import ModelType, TaskType, DualModelConfig

logger = logging.getLogger(__name__)


class DualModelRouter:
    """이원화 모델 라우터"""

    def __init__(self, config: DualModelConfig):
        """
        Args:
            config: 이원화 모델 설정
        """
        self.config = config
        self.routing_rules = config.routing_rules.copy()
        self.fallback_history: Dict[ModelType, datetime] = {}

    def route(self, task_type: TaskType,
              force_model: Optional[ModelType] = None) -> ModelType:
        """
        작업 유형에 따른 모델 라우팅

        Args:
            task_type: 작업 유형
            force_model: 강제 모델 지정 (None이면 자동 라우팅)

        Returns:
            라우팅된 모델 타입
        """
        if force_model is not None:
            logger.debug(f"Force routing to {force_model} for task {task_type}")
            return force_model

        # 라우팅 규칙 적용
        model_type = self.routing_rules.get(task_type)

        if model_type is None:
            # 규칙이 없으면 기본값 (Model-B)
            logger.warning(f"No routing rule for {task_type}, defaulting to LANGUAGE")
            model_type = ModelType.LANGUAGE

        logger.debug(f"Routed {task_type} to {model_type}")
        return model_type

    def get_fallback(self, model_type: ModelType) -> ModelType:
        """
        장애 시 폴백 모델 반환

        Args:
            model_type: 현재 모델 타입

        Returns:
            폴백 모델 타입
        """
        if not self.config.enable_auto_failover:
            logger.warning("Auto failover is disabled")
            return model_type

        # 쿨다운 체크
        if self._is_in_cooldown(model_type):
            logger.debug(f"Failover cooldown active for {model_type}")
            return model_type

        # 폴백 매핑 (반대 모델로)
        fallback_map = {
            ModelType.INFERENCE: ModelType.LANGUAGE,
            ModelType.LANGUAGE: ModelType.INFERENCE,
        }

        fallback = fallback_map.get(model_type, model_type)

        # 폴백 기록
        self.fallback_history[model_type] = datetime.now()
        logger.info(f"Failover from {model_type} to {fallback}")

        return fallback

    def _is_in_cooldown(self, model_type: ModelType) -> bool:
        """쿨다운 상태 확인"""
        last_fallback = self.fallback_history.get(model_type)
        if last_fallback is None:
            return False

        cooldown_end = last_fallback + timedelta(seconds=self.config.failover_cooldown)
        return datetime.now() < cooldown_end

    def is_cross_validation_enabled(self) -> bool:
        """교차 검증 활성화 여부"""
        return self.config.enable_cross_validation

    def get_routing_rules(self) -> Dict[TaskType, ModelType]:
        """현재 라우팅 규칙 반환"""
        return self.routing_rules.copy()

    def update_routing_rule(self, task_type: TaskType, model_type: ModelType) -> None:
        """
        라우팅 규칙 업데이트

        Args:
            task_type: 작업 유형
            model_type: 새 모델 타입
        """
        old_model = self.routing_rules.get(task_type)
        self.routing_rules[task_type] = model_type
        logger.info(f"Updated routing: {task_type} from {old_model} to {model_type}")

    def clear_fallback_history(self) -> None:
        """폴백 기록 초기화"""
        self.fallback_history.clear()
        logger.debug("Cleared fallback history")

    def get_both_models(self) -> tuple:
        """
        교차 검증용 양쪽 모델 반환

        Returns:
            (Model-A 타입, Model-B 타입)
        """
        return (ModelType.INFERENCE, ModelType.LANGUAGE)
