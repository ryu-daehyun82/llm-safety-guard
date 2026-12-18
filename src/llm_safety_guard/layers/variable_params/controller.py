"""
가변 파라미터 컨트롤러
- 상태에 따른 파라미터 제공
- Phase 2 WriteGate와 연동
"""

from typing import Dict, Optional
import logging

from llm_safety_guard.layers.variable_params.config import (
    VariableParamsConfig,
    SystemState,
    StateParams,
    RiskSignalType
)
from llm_safety_guard.layers.variable_params.state_machine import StateMachine

logger = logging.getLogger(__name__)


class VariableParamsController:
    """가변 파라미터 컨트롤러"""

    def __init__(self, config: VariableParamsConfig = None):
        """
        Args:
            config: 가변 파라미터 설정 (None이면 기본값 사용)
        """
        self.config = config or VariableParamsConfig()
        self.state_machine = StateMachine(self.config)

    @property
    def current_state(self) -> SystemState:
        """현재 상태"""
        return self.state_machine.current_state

    def get_current_params(self) -> StateParams:
        """현재 상태에 따른 파라미터 반환"""
        return self.config.get_params(self.state_machine.current_state)

    def get_decoding_params(self) -> Dict:
        """
        디코딩 파라미터 반환

        Returns:
            Dict: temperature, top_p, top_k
        """
        params = self.get_current_params()
        return {
            'temperature': params.decoding_temp,
            'top_p': params.decoding_top_p,
            'top_k': params.decoding_top_k
        }

    def get_decision_params(self) -> Dict:
        """
        결정 임계값 파라미터 반환

        Returns:
            Dict: commit_threshold, reject_threshold
        """
        params = self.get_current_params()
        return {
            'commit_threshold': params.commit_threshold,
            'reject_threshold': params.reject_threshold
        }

    def get_write_gate_params(self) -> Dict:
        """
        Write-Gate 파라미터 반환 (Phase 2 연동)

        Returns:
            Dict: trust_threshold, quarantine_threshold
        """
        params = self.get_current_params()
        return {
            'trust_threshold': params.write_gate_trust,
            'quarantine_threshold': params.write_gate_quarantine
        }

    def report_risk_signal(
        self,
        signal_type: RiskSignalType,
        severity: float = 1.0,
        metadata: Optional[Dict] = None
    ) -> bool:
        """
        위험 신호 보고

        Args:
            signal_type: 신호 타입
            severity: 심각도 (0.0 ~ 1.0)
            metadata: 추가 메타데이터

        Returns:
            bool: 상태 전이가 발생했으면 True
        """
        if self.config.enable_logging:
            logger.debug(f"Risk signal reported: {signal_type.value}, severity={severity}")

        return self.state_machine.add_signal(signal_type, severity, metadata)

    def report_stability(self) -> bool:
        """
        안정 신호 보고 (편의 메서드)

        Returns:
            bool: 상태 전이가 발생했으면 True
        """
        return self.report_risk_signal(RiskSignalType.STABILITY_SIGNAL)

    def force_quarantine(self) -> bool:
        """
        강제 격리 (관리자 권한)

        Returns:
            bool: 상태 전이 성공 시 True
        """
        if self.config.enable_logging:
            logger.warning("Force quarantine triggered")
        return self.state_machine.force_quarantine()

    def approve_recovery(self) -> bool:
        """
        책임자 승인으로 격리 해제

        Returns:
            bool: 상태 전이 발생 시 True
        """
        if self.config.enable_logging:
            logger.info("Recovery approved by administrator")
        return self.state_machine.approve_recovery()

    def get_status(self) -> Dict:
        """
        현재 상태 및 파라미터 정보 반환

        Returns:
            Dict: state, params, statistics
        """
        return {
            'state': self.state_machine.current_state.value,
            'params': self.get_current_params().to_dict(),
            'statistics': self.state_machine.get_statistics()
        }

    def get_all_params_by_state(self) -> Dict[str, Dict]:
        """
        모든 상태별 파라미터 조회

        Returns:
            Dict: 각 상태별 파라미터
        """
        return {
            'stable': self.config.stable_params.to_dict(),
            'suspect': self.config.suspect_params.to_dict(),
            'quarantine': self.config.quarantine_params.to_dict()
        }

    def integrate_with_write_gate(self, write_gate) -> None:
        """
        Phase 2 WriteGate와 연동

        Args:
            write_gate: WriteGate 인스턴스

        Note:
            WriteGate의 config를 현재 상태에 맞게 동적으로 업데이트
        """
        params = self.get_write_gate_params()
        write_gate.config.trust_threshold = params['trust_threshold']
        write_gate.config.quarantine_threshold = params['quarantine_threshold']

        if self.config.enable_logging:
            logger.debug(f"WriteGate config updated: {params}")
