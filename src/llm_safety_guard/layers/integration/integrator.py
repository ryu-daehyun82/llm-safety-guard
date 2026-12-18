"""
레이어 통합기
- 모든 Phase 통합 관리
- 초기화 및 상태 관리
"""

from typing import Dict, Any, Optional
import logging

from llm_safety_guard.layers.integration.config import IntegrationConfig
from llm_safety_guard.layers.integration.event_bus import EventBus
from llm_safety_guard.layers.integration.pipeline import InferencePipeline, PipelineRequest, PipelineResult

# Phase 1 imports
from llm_safety_guard.layers.config import L0Config, L5Config
from llm_safety_guard.layers.l0_input_normalizer import L0InputNormalizer
from llm_safety_guard.layers.l5_output_controller import L5OutputController

# Phase 3 imports
from llm_safety_guard.layers.variable_params import VariableParamsController, VariableParamsConfig

# Phase 4 imports
from llm_safety_guard.layers.dual_model import (
    ModelOrchestrator, DualModelConfig, ModelConfig, ModelType, TaskType
)

logger = logging.getLogger(__name__)


class LayerIntegrator:
    """레이어 통합기 - 모든 Phase 통합"""

    def __init__(self, config: IntegrationConfig = None):
        """
        Args:
            config: 통합 설정 (None이면 기본값)
        """
        self.config = config or IntegrationConfig()
        self.event_bus = EventBus(max_history=self.config.max_event_history)
        self._initialized = False

        # Phase 1: 입력/출력
        self.input_normalizer: Optional[L0InputNormalizer] = None
        self.output_controller: Optional[L5OutputController] = None

        # Phase 3: 가변 파라미터
        self.variable_controller: Optional[VariableParamsController] = None

        # Phase 4: 모델 오케스트레이터
        self.model_orchestrator: Optional[ModelOrchestrator] = None

        # 파이프라인
        self.pipeline: Optional[InferencePipeline] = None

    def initialize(
        self,
        l0_config: Optional[L0Config] = None,
        l5_config: Optional[L5Config] = None,
        dual_model_config: Optional[DualModelConfig] = None,
        variable_params_config: Optional[VariableParamsConfig] = None
    ) -> None:
        """
        전체 초기화

        Args:
            l0_config: L0 입력 정규화 설정
            l5_config: L5 출력 통제 설정
            dual_model_config: 이원화 모델 설정
            variable_params_config: 가변 파라미터 설정
        """
        logger.info("Initializing LayerIntegrator...")

        # Phase 1 초기화
        self.input_normalizer = L0InputNormalizer(l0_config)
        self.output_controller = L5OutputController(l5_config)
        logger.debug("Phase 1 initialized: L0, L5")

        # Phase 3 초기화
        self.variable_controller = VariableParamsController(variable_params_config)
        logger.debug("Phase 3 initialized: VariableParamsController")

        # Phase 4 초기화
        if dual_model_config is None:
            # 기본 설정 생성
            dual_model_config = self._create_default_dual_model_config()

        self.model_orchestrator = ModelOrchestrator(dual_model_config)
        logger.debug("Phase 4 initialized: ModelOrchestrator")

        # 파이프라인 생성
        self.pipeline = InferencePipeline(
            config=self.config,
            input_normalizer=self.input_normalizer,
            output_controller=self.output_controller,
            model_orchestrator=self.model_orchestrator,
            variable_controller=self.variable_controller,
            event_bus=self.event_bus if self.config.enable_event_bus else None
        )

        self._initialized = True
        logger.info("LayerIntegrator initialization complete")

    def _create_default_dual_model_config(self) -> DualModelConfig:
        """기본 이원화 모델 설정 생성"""
        model_a = ModelConfig(
            model_id="model-a-default",
            model_type=ModelType.INFERENCE
        )
        model_b = ModelConfig(
            model_id="model-b-default",
            model_type=ModelType.LANGUAGE
        )
        return DualModelConfig(
            model_a=model_a,
            model_b=model_b,
            enable_cross_validation=self.config.enable_cross_validation
        )

    def run_inference(
        self,
        text: str,
        task_type: TaskType = TaskType.GENERAL,
        metadata: Optional[Dict] = None
    ) -> PipelineResult:
        """
        추론 실행

        Args:
            text: 입력 텍스트
            task_type: 작업 타입
            metadata: 추가 메타데이터

        Returns:
            PipelineResult: 실행 결과

        Raises:
            RuntimeError: 초기화되지 않은 경우
        """
        if not self._initialized:
            raise RuntimeError("LayerIntegrator not initialized. Call initialize() first.")

        request = PipelineRequest(
            input_text=text,
            task_type=task_type,
            metadata=metadata or {}
        )

        return self.pipeline.run(request)

    def get_status(self) -> Dict[str, Any]:
        """
        전체 상태 조회

        Returns:
            Dict: 모든 컴포넌트 상태
        """
        status = {
            'initialized': self._initialized,
            'config': {
                'enable_event_bus': self.config.enable_event_bus,
                'enable_cross_validation': self.config.enable_cross_validation,
                'stop_on_poison': self.config.stop_on_poison
            }
        }

        if self._initialized:
            status['event_bus'] = self.event_bus.get_status()
            status['pipeline'] = self.pipeline.get_status()
            status['variable_params'] = self.variable_controller.get_status()
            status['model_orchestrator'] = self.model_orchestrator.get_status()

        return status

    def reset(self) -> None:
        """상태 초기화"""
        if self._initialized:
            self.pipeline.reset_stats()
            self.event_bus.clear_history()
            # StateMachine 카운터 리셋
            self.variable_controller.state_machine._reset_counters()
            self.model_orchestrator.reset_stats()
            logger.info("LayerIntegrator reset complete")

    def is_initialized(self) -> bool:
        """초기화 여부"""
        return self._initialized

    def get_event_history(self, event_type=None, limit: int = 100):
        """이벤트 히스토리 조회"""
        return self.event_bus.get_history(event_type, limit)