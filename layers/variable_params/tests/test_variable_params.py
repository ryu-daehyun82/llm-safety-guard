"""
Phase 3 테스트 케이스
- StateMachine 테스트
- VariableParamsController 테스트
- 히스테리시스 테스트
"""

import unittest
import time
import sys
from pathlib import Path

# layers 모듈 경로 추가
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from layers.variable_params import (
    VariableParamsConfig,
    SystemState,
    StateParams,
    RiskSignalType,
    HysteresisConfig,
    StateMachine,
    VariableParamsController
)


class TestSystemState(unittest.TestCase):
    """SystemState Enum 테스트"""

    def test_state_values(self):
        """상태 값 확인"""
        self.assertEqual(SystemState.STABLE.value, "STABLE")
        self.assertEqual(SystemState.SUSPECT.value, "SUSPECT")
        self.assertEqual(SystemState.QUARANTINE.value, "QUARANTINE")


class TestStateParams(unittest.TestCase):
    """StateParams 테스트"""

    def test_default_values(self):
        """기본값 확인"""
        params = StateParams()
        self.assertEqual(params.decoding_temp, 0.7)
        self.assertEqual(params.commit_threshold, 0.7)
        self.assertEqual(params.write_gate_trust, 0.7)

    def test_to_dict(self):
        """딕셔너리 변환"""
        params = StateParams(decoding_temp=0.5)
        d = params.to_dict()
        self.assertIn('decoding', d)
        self.assertIn('decision', d)
        self.assertIn('write_gate', d)
        self.assertEqual(d['decoding']['temperature'], 0.5)


class TestStateMachine(unittest.TestCase):
    """StateMachine 테스트"""

    def setUp(self):
        """테스트용 설정 (빠른 테스트를 위해 쿨다운 1초)"""
        self.config = VariableParamsConfig(
            hysteresis=HysteresisConfig(
                stable_to_suspect_count=3,
                suspect_to_stable_count=5,
                poison_threshold=1,
                trust_violation_threshold=2,
                cooldown_seconds=1,  # 테스트용 1초
                require_approval=True
            ),
            enable_logging=False
        )
        self.sm = StateMachine(self.config)

    def test_initial_state_is_stable(self):
        """초기 상태는 STABLE"""
        self.assertEqual(self.sm.current_state, SystemState.STABLE)

    def test_transition_stable_to_suspect(self):
        """STABLE → SUSPECT: 위험 신호 3회"""
        for i in range(2):
            self.sm.add_signal(RiskSignalType.QUALITY_DROP)
            self.assertEqual(self.sm.current_state, SystemState.STABLE)

        self.sm.add_signal(RiskSignalType.QUALITY_DROP)
        self.assertEqual(self.sm.current_state, SystemState.SUSPECT)

    def test_hysteresis_suspect_to_stable(self):
        """히스테리시스: SUSPECT → STABLE은 5회 필요 (3회로는 부족)"""
        # STABLE → SUSPECT
        for _ in range(3):
            self.sm.add_signal(RiskSignalType.QUALITY_DROP)
        self.assertEqual(self.sm.current_state, SystemState.SUSPECT)

        # 4회 안정 신호 - 아직 SUSPECT
        for _ in range(4):
            self.sm.add_signal(RiskSignalType.STABILITY_SIGNAL)
        self.assertEqual(self.sm.current_state, SystemState.SUSPECT)

        # 5회째 - STABLE로 복귀
        self.sm.add_signal(RiskSignalType.STABILITY_SIGNAL)
        self.assertEqual(self.sm.current_state, SystemState.STABLE)

    def test_transition_suspect_to_quarantine_poison(self):
        """SUSPECT → QUARANTINE: 오염 감지"""
        # STABLE → SUSPECT
        for _ in range(3):
            self.sm.add_signal(RiskSignalType.QUALITY_DROP)

        # 오염 감지 → QUARANTINE
        self.sm.add_signal(RiskSignalType.POISON_DETECTED)
        self.assertEqual(self.sm.current_state, SystemState.QUARANTINE)

    def test_transition_suspect_to_quarantine_trust(self):
        """SUSPECT → QUARANTINE: 신뢰 위반 2회"""
        # STABLE → SUSPECT
        for _ in range(3):
            self.sm.add_signal(RiskSignalType.QUALITY_DROP)

        # 신뢰 위반 1회 - 아직 SUSPECT
        self.sm.add_signal(RiskSignalType.TRUST_VIOLATION)
        self.assertEqual(self.sm.current_state, SystemState.SUSPECT)

        # 신뢰 위반 2회 → QUARANTINE
        self.sm.add_signal(RiskSignalType.TRUST_VIOLATION)
        self.assertEqual(self.sm.current_state, SystemState.QUARANTINE)

    def test_quarantine_requires_approval(self):
        """QUARANTINE → SUSPECT: 승인 필요"""
        self.sm.force_quarantine()
        self.assertEqual(self.sm.current_state, SystemState.QUARANTINE)

        # 쿨다운 대기
        time.sleep(1.1)

        # 안정 신호만으로는 전이 안됨
        self.sm.add_signal(RiskSignalType.STABILITY_SIGNAL)
        self.assertEqual(self.sm.current_state, SystemState.QUARANTINE)

        # 승인 후 전이
        self.sm.approve_recovery()
        self.assertEqual(self.sm.current_state, SystemState.SUSPECT)

    def test_force_quarantine(self):
        """강제 격리"""
        self.sm.force_quarantine()
        self.assertEqual(self.sm.current_state, SystemState.QUARANTINE)

    def test_statistics_tracking(self):
        """통계 추적"""
        self.sm.add_signal(RiskSignalType.QUALITY_DROP)
        self.sm.add_signal(RiskSignalType.QUALITY_DROP)

        stats = self.sm.get_statistics()
        self.assertEqual(stats['current_state'], 'STABLE')
        self.assertEqual(stats['counters']['consecutive_risk'], 2)

    def test_transition_history(self):
        """전이 이력 기록"""
        for _ in range(3):
            self.sm.add_signal(RiskSignalType.QUALITY_DROP)

        history = self.sm.get_transition_history()
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]['from_state'], 'STABLE')
        self.assertEqual(history[0]['to_state'], 'SUSPECT')


class TestVariableParamsController(unittest.TestCase):
    """VariableParamsController 테스트"""

    def setUp(self):
        self.config = VariableParamsConfig(
            hysteresis=HysteresisConfig(
                stable_to_suspect_count=3,
                suspect_to_stable_count=5,
                cooldown_seconds=1,
                require_approval=False  # 테스트용 승인 불필요
            ),
            enable_logging=False
        )
        self.ctrl = VariableParamsController(self.config)

    def test_initial_params(self):
        """초기 파라미터는 STABLE 파라미터"""
        params = self.ctrl.get_current_params()
        self.assertEqual(params.decoding_temp, 0.7)

    def test_params_change_by_state(self):
        """상태 변경 시 파라미터 변경"""
        # STABLE 상태
        stable_params = self.ctrl.get_current_params()
        self.assertEqual(stable_params.decoding_temp, 0.7)

        # 강제 격리 → QUARANTINE 파라미터
        self.ctrl.force_quarantine()
        quarantine_params = self.ctrl.get_current_params()
        self.assertEqual(quarantine_params.decoding_temp, 0.3)

    def test_get_decoding_params(self):
        """디코딩 파라미터 조회"""
        params = self.ctrl.get_decoding_params()
        self.assertIn('temperature', params)
        self.assertIn('top_p', params)
        self.assertEqual(params['temperature'], 0.7)

    def test_get_decision_params(self):
        """결정 임계값 파라미터 조회"""
        params = self.ctrl.get_decision_params()
        self.assertIn('commit_threshold', params)
        self.assertIn('reject_threshold', params)

    def test_get_write_gate_params(self):
        """Write-Gate 파라미터 조회 (Phase 2 연동)"""
        params = self.ctrl.get_write_gate_params()
        self.assertIn('trust_threshold', params)
        self.assertIn('quarantine_threshold', params)
        self.assertEqual(params['trust_threshold'], 0.7)

    def test_report_risk_signal(self):
        """위험 신호 보고"""
        # 3회 보고 후 SUSPECT로 전이
        for _ in range(3):
            self.ctrl.report_risk_signal(RiskSignalType.QUALITY_DROP)

        self.assertEqual(self.ctrl.current_state, SystemState.SUSPECT)

    def test_report_stability(self):
        """안정 신호 보고 편의 메서드"""
        # SUSPECT 상태로 전이
        for _ in range(3):
            self.ctrl.report_risk_signal(RiskSignalType.QUALITY_DROP)

        # 5회 안정 신호
        for _ in range(5):
            self.ctrl.report_stability()

        self.assertEqual(self.ctrl.current_state, SystemState.STABLE)

    def test_get_status(self):
        """상태 정보 조회"""
        status = self.ctrl.get_status()
        self.assertIn('state', status)
        self.assertIn('params', status)
        self.assertIn('statistics', status)
        self.assertEqual(status['state'], 'STABLE')

    def test_get_all_params_by_state(self):
        """모든 상태별 파라미터 조회"""
        all_params = self.ctrl.get_all_params_by_state()
        self.assertIn('stable', all_params)
        self.assertIn('suspect', all_params)
        self.assertIn('quarantine', all_params)


class TestHysteresisConfig(unittest.TestCase):
    """HysteresisConfig 테스트"""

    def test_default_values(self):
        """기본값 확인"""
        h = HysteresisConfig()
        self.assertEqual(h.stable_to_suspect_count, 3)
        self.assertEqual(h.suspect_to_stable_count, 5)
        self.assertTrue(h.require_approval)

    def test_validation_passes(self):
        """유효한 설정은 검증 통과"""
        h = HysteresisConfig(
            stable_to_suspect_count=3,
            suspect_to_stable_count=5
        )
        h.validate()  # 예외 없음

    def test_validation_fails_on_invalid_hysteresis(self):
        """히스테리시스 조건 위반 시 검증 실패"""
        h = HysteresisConfig(
            stable_to_suspect_count=5,  # 진입 > 탈출
            suspect_to_stable_count=3
        )
        with self.assertRaises(AssertionError):
            h.validate()


class TestIntegration(unittest.TestCase):
    """통합 테스트"""

    def test_full_state_cycle(self):
        """전체 상태 순환 테스트"""
        config = VariableParamsConfig(
            hysteresis=HysteresisConfig(
                stable_to_suspect_count=2,
                suspect_to_stable_count=3,
                poison_threshold=1,
                cooldown_seconds=0,  # 즉시 탈출 가능
                require_approval=False
            ),
            enable_logging=False
        )
        ctrl = VariableParamsController(config)

        # 1. STABLE 시작
        self.assertEqual(ctrl.current_state, SystemState.STABLE)

        # 2. STABLE → SUSPECT (위험 신호 2회)
        ctrl.report_risk_signal(RiskSignalType.ANOMALY_DETECTED)
        ctrl.report_risk_signal(RiskSignalType.ANOMALY_DETECTED)
        self.assertEqual(ctrl.current_state, SystemState.SUSPECT)

        # 3. SUSPECT → QUARANTINE (오염 감지)
        ctrl.report_risk_signal(RiskSignalType.POISON_DETECTED)
        self.assertEqual(ctrl.current_state, SystemState.QUARANTINE)

        # 4. QUARANTINE → SUSPECT (쿨다운 완료, 승인 불필요)
        ctrl.report_stability()
        self.assertEqual(ctrl.current_state, SystemState.SUSPECT)

        # 5. SUSPECT → STABLE (안정 신호 3회)
        for _ in range(3):
            ctrl.report_stability()
        self.assertEqual(ctrl.current_state, SystemState.STABLE)


if __name__ == '__main__':
    unittest.main(verbosity=2)