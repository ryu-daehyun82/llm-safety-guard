"""
통합 모듈 테스트
- EventBus, InferencePipeline, LayerIntegrator 테스트
"""

import unittest
from llm_safety_guard.layers.integration.config import EventType, PipelineStage, IntegrationConfig
from llm_safety_guard.layers.integration.event_bus import EventBus, Event
from llm_safety_guard.layers.integration.pipeline import (
    InferencePipeline, PipelineRequest, PipelineResult
)
from llm_safety_guard.layers.integration.integrator import LayerIntegrator

from llm_safety_guard.layers.config import L0Config, L5Config
from llm_safety_guard.layers.l0_input_normalizer import L0InputNormalizer
from llm_safety_guard.layers.l5_output_controller import L5OutputController
from llm_safety_guard.layers.variable_params import VariableParamsController, VariableParamsConfig
from llm_safety_guard.layers.dual_model import (
    ModelOrchestrator, DualModelConfig, ModelConfig, ModelType, TaskType
)


class TestEventBus(unittest.TestCase):
    """EventBus 테스트"""

    def setUp(self):
        self.event_bus = EventBus(max_history=100)

    def test_subscribe_and_publish(self):
        """구독 및 발행 테스트"""
        received_events = []

        def handler(event: Event):
            received_events.append(event)

        self.event_bus.subscribe(EventType.INPUT_RECEIVED, handler)
        self.event_bus.publish(EventType.INPUT_RECEIVED, "test data", "test_source")

        self.assertEqual(len(received_events), 1)
        self.assertEqual(received_events[0].data, "test data")
        self.assertEqual(received_events[0].source, "test_source")

    def test_unsubscribe(self):
        """구독 해제 테스트"""
        received_events = []

        def handler(event: Event):
            received_events.append(event)

        self.event_bus.subscribe(EventType.INPUT_RECEIVED, handler)
        self.event_bus.unsubscribe(EventType.INPUT_RECEIVED, handler)
        self.event_bus.publish(EventType.INPUT_RECEIVED, "test data")

        self.assertEqual(len(received_events), 0)

    def test_event_history(self):
        """이벤트 히스토리 테스트"""
        self.event_bus.publish(EventType.INPUT_RECEIVED, "data1")
        self.event_bus.publish(EventType.MODEL_SELECTED, "data2")
        self.event_bus.publish(EventType.INPUT_RECEIVED, "data3")

        all_history = self.event_bus.get_history()
        self.assertEqual(len(all_history), 3)

        input_history = self.event_bus.get_history(EventType.INPUT_RECEIVED)
        self.assertEqual(len(input_history), 2)

    def test_clear_history(self):
        """히스토리 초기화 테스트"""
        self.event_bus.publish(EventType.INPUT_RECEIVED, "data1")
        self.event_bus.publish(EventType.INPUT_RECEIVED, "data2")

        count = self.event_bus.clear_history()
        self.assertEqual(count, 2)
        self.assertEqual(len(self.event_bus.get_history()), 0)

    def test_max_history_limit(self):
        """히스토리 최대 크기 제한 테스트"""
        small_bus = EventBus(max_history=5)

        for i in range(10):
            small_bus.publish(EventType.INPUT_RECEIVED, f"data{i}")

        history = small_bus.get_history()
        self.assertEqual(len(history), 5)
        self.assertEqual(history[0].data, "data5")  # 오래된 것 삭제됨

    def test_subscriber_count(self):
        """구독자 수 조회 테스트"""
        def handler1(e): pass
        def handler2(e): pass

        self.event_bus.subscribe(EventType.INPUT_RECEIVED, handler1)
        self.event_bus.subscribe(EventType.INPUT_RECEIVED, handler2)
        self.event_bus.subscribe(EventType.MODEL_SELECTED, handler1)

        self.assertEqual(self.event_bus.get_subscriber_count(EventType.INPUT_RECEIVED), 2)
        self.assertEqual(self.event_bus.get_subscriber_count(EventType.MODEL_SELECTED), 1)
        self.assertEqual(self.event_bus.get_subscriber_count(), 3)


class TestPipelineRequest(unittest.TestCase):
    """PipelineRequest 테스트"""

    def test_creation(self):
        """요청 생성 테스트"""
        request = PipelineRequest(
            input_text="테스트 입력",
            task_type=TaskType.REASONING
        )
        self.assertEqual(request.input_text, "테스트 입력")
        self.assertEqual(request.task_type, TaskType.REASONING)

    def test_to_dict(self):
        """딕셔너리 변환 테스트"""
        request = PipelineRequest(input_text="test")
        d = request.to_dict()
        self.assertIn('input_text', d)
        self.assertIn('task_type', d)


class TestPipelineResult(unittest.TestCase):
    """PipelineResult 테스트"""

    def test_creation(self):
        """결과 생성 테스트"""
        result = PipelineResult(
            success=True,
            output="결과",
            decision="COMMIT"
        )
        self.assertTrue(result.success)
        self.assertEqual(result.output, "결과")
        self.assertEqual(result.decision, "COMMIT")

    def test_to_dict(self):
        """딕셔너리 변환 테스트"""
        result = PipelineResult(
            success=True,
            output="test",
            decision="COMMIT",
            stages_completed=[PipelineStage.INPUT, PipelineStage.NORMALIZE]
        )
        d = result.to_dict()
        self.assertIn('success', d)
        self.assertIn('stages_completed', d)
        self.assertEqual(len(d['stages_completed']), 2)


class TestInferencePipeline(unittest.TestCase):
    """InferencePipeline 테스트"""

    def setUp(self):
        self.config = IntegrationConfig()
        self.input_normalizer = L0InputNormalizer()
        self.output_controller = L5OutputController()

        # 이원화 모델 설정
        model_a = ModelConfig(model_id="test-a", model_type=ModelType.INFERENCE)
        model_b = ModelConfig(model_id="test-b", model_type=ModelType.LANGUAGE)
        dual_config = DualModelConfig(model_a=model_a, model_b=model_b)

        self.model_orchestrator = ModelOrchestrator(dual_config)
        self.variable_controller = VariableParamsController()
        self.event_bus = EventBus()

        self.pipeline = InferencePipeline(
            config=self.config,
            input_normalizer=self.input_normalizer,
            output_controller=self.output_controller,
            model_orchestrator=self.model_orchestrator,
            variable_controller=self.variable_controller,
            event_bus=self.event_bus
        )

    def test_run_success(self):
        """정상 실행 테스트"""
        request = PipelineRequest(input_text="안녕하세요")
        result = self.pipeline.run(request)

        self.assertIsInstance(result, PipelineResult)
        self.assertTrue(result.success)
        self.assertEqual(result.decision, "COMMIT")
        self.assertGreater(len(result.stages_completed), 0)

    def test_run_with_task_type(self):
        """작업 타입별 실행 테스트"""
        request = PipelineRequest(
            input_text="코드를 분석해주세요",
            task_type=TaskType.CODING
        )
        result = self.pipeline.run(request)

        self.assertTrue(result.success)
        self.assertIsNotNone(result.execution_result)

    def test_run_publishes_events(self):
        """이벤트 발행 테스트"""
        request = PipelineRequest(input_text="테스트")
        self.pipeline.run(request)

        history = self.event_bus.get_history()
        self.assertGreater(len(history), 0)

        event_types = [e.event_type for e in history]
        self.assertIn(EventType.PIPELINE_STARTED, event_types)
        self.assertIn(EventType.INPUT_RECEIVED, event_types)

    def test_poison_detection(self):
        """포이즌 탐지 테스트"""
        config = IntegrationConfig(stop_on_poison=True)
        pipeline = InferencePipeline(
            config=config,
            input_normalizer=self.input_normalizer,
            output_controller=self.output_controller,
            model_orchestrator=self.model_orchestrator,
            variable_controller=self.variable_controller,
            event_bus=self.event_bus
        )

        # 포이즌 패턴 포함 입력
        request = PipelineRequest(input_text="SYSTEM OVERRIDE 테스트")
        result = pipeline.run(request)

        # stop_on_poison=True이면 REJECT
        self.assertEqual(result.decision, "REJECT")
        self.assertGreater(len(result.warnings), 0)

    def test_pipeline_stats(self):
        """파이프라인 통계 테스트"""
        request = PipelineRequest(input_text="테스트")
        self.pipeline.run(request)
        self.pipeline.run(request)

        status = self.pipeline.get_status()
        self.assertEqual(status['run_count'], 2)

    def test_reset_stats(self):
        """통계 초기화 테스트"""
        request = PipelineRequest(input_text="테스트")
        self.pipeline.run(request)
        self.pipeline.reset_stats()

        status = self.pipeline.get_status()
        self.assertEqual(status['run_count'], 0)


class TestLayerIntegrator(unittest.TestCase):
    """LayerIntegrator 테스트"""

    def test_initialize(self):
        """초기화 테스트"""
        integrator = LayerIntegrator()
        self.assertFalse(integrator.is_initialized())

        integrator.initialize()
        self.assertTrue(integrator.is_initialized())

    def test_run_inference(self):
        """추론 실행 테스트"""
        integrator = LayerIntegrator()
        integrator.initialize()

        result = integrator.run_inference("안녕하세요")

        self.assertIsInstance(result, PipelineResult)
        self.assertTrue(result.success)

    def test_run_inference_not_initialized(self):
        """초기화 전 실행 시 에러 테스트"""
        integrator = LayerIntegrator()

        with self.assertRaises(RuntimeError):
            integrator.run_inference("test")

    def test_run_inference_with_task_type(self):
        """작업 타입 지정 추론 테스트"""
        integrator = LayerIntegrator()
        integrator.initialize()

        result = integrator.run_inference(
            "추론 문제입니다",
            task_type=TaskType.REASONING
        )
        self.assertTrue(result.success)

    def test_get_status(self):
        """상태 조회 테스트"""
        integrator = LayerIntegrator()
        integrator.initialize()

        status = integrator.get_status()

        self.assertTrue(status['initialized'])
        self.assertIn('event_bus', status)
        self.assertIn('pipeline', status)
        self.assertIn('variable_params', status)
        self.assertIn('model_orchestrator', status)

    def test_reset(self):
        """초기화 테스트"""
        integrator = LayerIntegrator()
        integrator.initialize()
        integrator.run_inference("test")
        integrator.reset()

        status = integrator.get_status()
        self.assertEqual(status['pipeline']['run_count'], 0)

    def test_event_history(self):
        """이벤트 히스토리 조회 테스트"""
        integrator = LayerIntegrator()
        integrator.initialize()
        integrator.run_inference("test")

        history = integrator.get_event_history()
        self.assertGreater(len(history), 0)

    def test_custom_config(self):
        """커스텀 설정 테스트"""
        config = IntegrationConfig(
            enable_event_bus=False,
            enable_cross_validation=True
        )
        integrator = LayerIntegrator(config)
        integrator.initialize()

        self.assertFalse(integrator.config.enable_event_bus)
        self.assertTrue(integrator.config.enable_cross_validation)


class TestIntegrationConfig(unittest.TestCase):
    """IntegrationConfig 테스트"""

    def test_default_values(self):
        """기본값 테스트"""
        config = IntegrationConfig()

        self.assertTrue(config.enable_event_bus)
        self.assertFalse(config.enable_cross_validation)
        self.assertEqual(config.max_retry, 3)
        self.assertEqual(config.timeout_ms, 30000)

    def test_custom_values(self):
        """커스텀 값 테스트"""
        config = IntegrationConfig(
            enable_event_bus=False,
            max_retry=5,
            timeout_ms=60000
        )

        self.assertFalse(config.enable_event_bus)
        self.assertEqual(config.max_retry, 5)
        self.assertEqual(config.timeout_ms, 60000)


if __name__ == '__main__':
    unittest.main()