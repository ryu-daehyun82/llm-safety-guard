"""
이원화 모델 테스트
- Router, HealthChecker, Orchestrator 테스트
"""

import unittest
from llm_safety_guard.layers.dual_model.config import (
    ModelType, TaskType, ModelStatus, ModelConfig, DualModelConfig
)
from llm_safety_guard.layers.dual_model.router import DualModelRouter
from llm_safety_guard.layers.dual_model.health import HealthChecker, ModelHealth
from llm_safety_guard.layers.dual_model.orchestrator import (
    ModelOrchestrator, ExecutionResult, ValidationResult
)


class TestDualModelConfig(unittest.TestCase):
    """설정 테스트"""

    def test_model_config_creation(self):
        """ModelConfig 생성 테스트"""
        config = ModelConfig(
            model_id="test-model",
            model_type=ModelType.INFERENCE
        )
        self.assertEqual(config.model_id, "test-model")
        self.assertEqual(config.model_type, ModelType.INFERENCE)
        self.assertEqual(config.priority, 1)
        self.assertEqual(config.timeout_ms, 30000)

    def test_model_config_validation_priority(self):
        """ModelConfig 우선순위 검증"""
        with self.assertRaises(ValueError):
            ModelConfig(
                model_id="test",
                model_type=ModelType.INFERENCE,
                priority=0  # 0 이하 불가
            )

    def test_dual_model_config_default_routing(self):
        """DualModelConfig 기본 라우팅 규칙"""
        model_a = ModelConfig(model_id="a", model_type=ModelType.INFERENCE)
        model_b = ModelConfig(model_id="b", model_type=ModelType.LANGUAGE)
        config = DualModelConfig(model_a=model_a, model_b=model_b)

        # 기본 라우팅 규칙 확인
        self.assertEqual(
            config.routing_rules[TaskType.REASONING],
            ModelType.INFERENCE
        )
        self.assertEqual(
            config.routing_rules[TaskType.CODING],
            ModelType.INFERENCE
        )
        self.assertEqual(
            config.routing_rules[TaskType.LANGUAGE],
            ModelType.LANGUAGE
        )
        self.assertEqual(
            config.routing_rules[TaskType.GENERAL],
            ModelType.LANGUAGE
        )


class TestDualModelRouter(unittest.TestCase):
    """라우터 테스트"""

    def setUp(self):
        model_a = ModelConfig(model_id="model-a", model_type=ModelType.INFERENCE)
        model_b = ModelConfig(model_id="model-b", model_type=ModelType.LANGUAGE)
        self.config = DualModelConfig(model_a=model_a, model_b=model_b)
        self.router = DualModelRouter(self.config)

    def test_route_reasoning_to_model_a(self):
        """REASONING → INFERENCE (Model-A)"""
        result = self.router.route(TaskType.REASONING)
        self.assertEqual(result, ModelType.INFERENCE)

    def test_route_coding_to_model_a(self):
        """CODING → INFERENCE (Model-A)"""
        result = self.router.route(TaskType.CODING)
        self.assertEqual(result, ModelType.INFERENCE)

    def test_route_language_to_model_b(self):
        """LANGUAGE → LANGUAGE (Model-B)"""
        result = self.router.route(TaskType.LANGUAGE)
        self.assertEqual(result, ModelType.LANGUAGE)

    def test_route_general_to_model_b(self):
        """GENERAL → LANGUAGE (Model-B)"""
        result = self.router.route(TaskType.GENERAL)
        self.assertEqual(result, ModelType.LANGUAGE)

    def test_force_model_override(self):
        """force_model 파라미터로 라우팅 강제"""
        # REASONING은 기본적으로 INFERENCE로 가지만,
        # force_model로 LANGUAGE 강제
        result = self.router.route(
            TaskType.REASONING,
            force_model=ModelType.LANGUAGE
        )
        self.assertEqual(result, ModelType.LANGUAGE)

    def test_fallback_returns_opposite_model(self):
        """폴백은 반대 모델 반환"""
        fallback = self.router.get_fallback(ModelType.INFERENCE)
        self.assertEqual(fallback, ModelType.LANGUAGE)

        fallback = self.router.get_fallback(ModelType.LANGUAGE)
        self.assertEqual(fallback, ModelType.INFERENCE)

    def test_get_both_models(self):
        """양쪽 모델 반환"""
        model_a, model_b = self.router.get_both_models()
        self.assertEqual(model_a, ModelType.INFERENCE)
        self.assertEqual(model_b, ModelType.LANGUAGE)

    def test_update_routing_rule(self):
        """라우팅 규칙 업데이트"""
        # REASONING을 LANGUAGE로 변경
        self.router.update_routing_rule(TaskType.REASONING, ModelType.LANGUAGE)
        result = self.router.route(TaskType.REASONING)
        self.assertEqual(result, ModelType.LANGUAGE)


class TestHealthChecker(unittest.TestCase):
    """헬스 체커 테스트"""

    def setUp(self):
        model_a = ModelConfig(model_id="model-a", model_type=ModelType.INFERENCE)
        model_b = ModelConfig(model_id="model-b", model_type=ModelType.LANGUAGE)
        self.config = DualModelConfig(model_a=model_a, model_b=model_b)
        self.health_checker = HealthChecker(self.config)

    def test_health_check_initial_healthy(self):
        """초기 상태는 HEALTHY"""
        health = self.health_checker.get_status(ModelType.INFERENCE)
        self.assertEqual(health.status, ModelStatus.HEALTHY)

        health = self.health_checker.get_status(ModelType.LANGUAGE)
        self.assertEqual(health.status, ModelStatus.HEALTHY)

    def test_is_available_initially(self):
        """초기에는 모두 사용 가능"""
        self.assertTrue(self.health_checker.is_available(ModelType.INFERENCE))
        self.assertTrue(self.health_checker.is_available(ModelType.LANGUAGE))

    def test_is_healthy_initially(self):
        """초기에는 모두 정상"""
        self.assertTrue(self.health_checker.is_healthy(ModelType.INFERENCE))
        self.assertTrue(self.health_checker.is_healthy(ModelType.LANGUAGE))

    def test_report_success_updates_latency(self):
        """성공 보고 시 지연시간 업데이트"""
        self.health_checker.report_success(ModelType.INFERENCE, 100.0)
        health = self.health_checker.get_status(ModelType.INFERENCE)
        self.assertEqual(health.latency_ms, 100.0)
        self.assertEqual(health.success_count, 1)

    def test_health_degraded_on_errors(self):
        """에러율 10% 이상 시 DEGRADED"""
        # 10번 중 2번 실패 = 20% 에러율 → DEGRADED
        for i in range(10):
            if i < 2:
                self.health_checker.report_failure(ModelType.INFERENCE, "error")
            else:
                self.health_checker.report_success(ModelType.INFERENCE, 50.0)

        health = self.health_checker.get_status(ModelType.INFERENCE)
        self.assertEqual(health.status, ModelStatus.DEGRADED)

    def test_health_unavailable_on_many_errors(self):
        """에러율 50% 이상 시 UNAVAILABLE"""
        # 10번 중 6번 실패 = 60% 에러율 → UNAVAILABLE
        for i in range(10):
            if i < 6:
                self.health_checker.report_failure(ModelType.INFERENCE, "error")
            else:
                self.health_checker.report_success(ModelType.INFERENCE, 50.0)

        health = self.health_checker.get_status(ModelType.INFERENCE)
        self.assertEqual(health.status, ModelStatus.UNAVAILABLE)

    def test_reset_stats(self):
        """통계 초기화"""
        self.health_checker.report_failure(ModelType.INFERENCE, "error")
        self.health_checker.reset_stats(ModelType.INFERENCE)

        health = self.health_checker.get_status(ModelType.INFERENCE)
        self.assertEqual(health.error_count, 0)
        self.assertEqual(health.status, ModelStatus.HEALTHY)


class TestModelOrchestrator(unittest.TestCase):
    """오케스트레이터 테스트"""

    def setUp(self):
        model_a = ModelConfig(model_id="model-a", model_type=ModelType.INFERENCE)
        model_b = ModelConfig(model_id="model-b", model_type=ModelType.LANGUAGE)
        self.config = DualModelConfig(model_a=model_a, model_b=model_b)
        self.orchestrator = ModelOrchestrator(self.config)

    def test_execute_success(self):
        """정상 실행 테스트"""
        result = self.orchestrator.execute(TaskType.REASONING, "test input")

        self.assertIsInstance(result, ExecutionResult)
        self.assertTrue(result.success)
        self.assertEqual(result.model_used, ModelType.INFERENCE)
        self.assertFalse(result.fallback_used)
        self.assertIsNone(result.error_message)

    def test_execute_routes_correctly(self):
        """태스크별 라우팅 테스트"""
        # REASONING → INFERENCE
        result = self.orchestrator.execute(TaskType.REASONING, "test")
        self.assertEqual(result.model_used, ModelType.INFERENCE)

        # LANGUAGE → LANGUAGE
        result = self.orchestrator.execute(TaskType.LANGUAGE, "test")
        self.assertEqual(result.model_used, ModelType.LANGUAGE)

    def test_execute_with_force_model(self):
        """강제 모델 지정 테스트"""
        result = self.orchestrator.execute(
            TaskType.REASONING,
            "test",
            force_model=ModelType.LANGUAGE
        )
        self.assertEqual(result.model_used, ModelType.LANGUAGE)

    def test_execute_with_fallback(self):
        """폴백 실행 테스트"""
        result = self.orchestrator.execute_with_fallback(TaskType.CODING, "test")

        self.assertIsInstance(result, ExecutionResult)
        self.assertTrue(result.success)

    def test_cross_validate(self):
        """교차 검증 테스트"""
        result = self.orchestrator.cross_validate(TaskType.REASONING, "test")

        self.assertIsInstance(result, ValidationResult)
        self.assertIsInstance(result.match, bool)
        self.assertIsInstance(result.confidence, float)
        self.assertIsInstance(result.model_a_result, ExecutionResult)
        self.assertIsInstance(result.model_b_result, ExecutionResult)

    def test_orchestrator_status(self):
        """상태 조회 테스트"""
        status = self.orchestrator.get_status()

        self.assertIn('health', status)
        self.assertIn('routing_rules', status)
        self.assertIn('statistics', status)
        self.assertIn('cross_validation_enabled', status)
        self.assertIn('auto_failover_enabled', status)

    def test_orchestrator_statistics(self):
        """통계 업데이트 테스트"""
        # 실행 전 통계
        self.assertEqual(self.orchestrator.execution_count, 0)

        # 실행 후 통계
        self.orchestrator.execute(TaskType.REASONING, "test")
        self.assertEqual(self.orchestrator.execution_count, 1)

    def test_reset_stats(self):
        """통계 초기화 테스트"""
        self.orchestrator.execute(TaskType.REASONING, "test")
        self.orchestrator.reset_stats()

        self.assertEqual(self.orchestrator.execution_count, 0)
        self.assertEqual(self.orchestrator.fallback_count, 0)


class TestExecutionResult(unittest.TestCase):
    """ExecutionResult 테스트"""

    def test_to_dict(self):
        """딕셔너리 변환 테스트"""
        result = ExecutionResult(
            success=True,
            model_used=ModelType.INFERENCE,
            output={"data": "test"},
            latency_ms=100.0
        )
        d = result.to_dict()

        self.assertEqual(d['success'], True)
        self.assertEqual(d['model_used'], 'inference')
        self.assertEqual(d['latency_ms'], 100.0)
        self.assertIn('timestamp', d)


class TestValidationResult(unittest.TestCase):
    """ValidationResult 테스트"""

    def test_to_dict(self):
        """딕셔너리 변환 테스트"""
        exec_a = ExecutionResult(
            success=True,
            model_used=ModelType.INFERENCE,
            output="a",
            latency_ms=50.0
        )
        exec_b = ExecutionResult(
            success=True,
            model_used=ModelType.LANGUAGE,
            output="b",
            latency_ms=60.0
        )
        result = ValidationResult(
            match=True,
            confidence=0.95,
            model_a_result=exec_a,
            model_b_result=exec_b
        )
        d = result.to_dict()

        self.assertEqual(d['match'], True)
        self.assertEqual(d['confidence'], 0.95)
        self.assertIn('model_a_result', d)
        self.assertIn('model_b_result', d)


if __name__ == '__main__':
    unittest.main()