"""
상태 기계 모듈
- 히스테리시스를 포함한 상태 전이 관리
- STABLE ↔ SUSPECT ↔ QUARANTINE
"""

import time
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from datetime import datetime
import logging

from llm_safety_guard.layers.variable_params.config import SystemState, RiskSignalType, VariableParamsConfig

logger = logging.getLogger(__name__)


@dataclass
class StateTransition:
    """상태 전이 기록"""
    timestamp: datetime
    from_state: SystemState
    to_state: SystemState
    reason: str
    triggered_by: Optional[RiskSignalType] = None


@dataclass
class RiskSignal:
    """위험 신호 기록"""
    timestamp: datetime
    signal_type: RiskSignalType
    severity: float = 1.0
    metadata: Dict = field(default_factory=dict)


class StateMachine:
    """히스테리시스를 포함한 상태 기계"""

    def __init__(self, config: VariableParamsConfig = None):
        self.config = config or VariableParamsConfig()
        self.current_state = SystemState.STABLE
        self.previous_state: Optional[SystemState] = None
        self.state_start_time = time.time()

        # 카운터
        self.consecutive_risk_count = 0
        self.consecutive_stable_count = 0
        self.poison_count = 0
        self.trust_violation_count = 0

        # 격리 상태 관리
        self.quarantine_start_time: Optional[float] = None
        self.human_approval = False

        # 기록
        self.signal_history: List[RiskSignal] = []
        self.transition_history: List[StateTransition] = []

        if self.config.enable_logging:
            logger.info(f"StateMachine initialized. Initial state: {self.current_state.value}")

    def add_signal(self, signal_type: RiskSignalType, severity: float = 1.0,
                   metadata: Optional[Dict] = None) -> bool:
        """
        신호 추가 및 상태 전이 평가

        Args:
            signal_type: 신호 타입
            severity: 심각도 (0.0 ~ 1.0)
            metadata: 추가 메타데이터

        Returns:
            bool: 상태 전이가 발생했으면 True
        """
        signal = RiskSignal(
            timestamp=datetime.now(),
            signal_type=signal_type,
            severity=severity,
            metadata=metadata or {}
        )
        self.signal_history.append(signal)

        # 신호 타입별 카운터 업데이트
        if signal_type == RiskSignalType.STABILITY_SIGNAL:
            self.consecutive_stable_count += 1
            self.consecutive_risk_count = 0  # 안정 신호는 위험 카운터 리셋
        else:
            self.consecutive_risk_count += 1
            self.consecutive_stable_count = 0  # 위험 신호는 안정 카운터 리셋

            # 특수 신호 카운팅
            if signal_type == RiskSignalType.POISON_DETECTED:
                self.poison_count += 1
            elif signal_type == RiskSignalType.TRUST_VIOLATION:
                self.trust_violation_count += 1

        # 상태 전이 평가
        return self._evaluate_transition(signal_type)

    def _evaluate_transition(self, signal_type: RiskSignalType) -> bool:
        """신호에 기반한 상태 전이 평가"""
        h = self.config.hysteresis

        if self.current_state == SystemState.STABLE:
            return self._evaluate_stable_transition(h)
        elif self.current_state == SystemState.SUSPECT:
            return self._evaluate_suspect_transition(h)
        elif self.current_state == SystemState.QUARANTINE:
            return self._evaluate_quarantine_transition(h)

        return False

    def _evaluate_stable_transition(self, h) -> bool:
        """STABLE 상태에서의 전이 평가"""
        # STABLE → SUSPECT: 연속 위험 신호 임계값 초과
        if self.consecutive_risk_count >= h.stable_to_suspect_count:
            return self.transition_to(
                SystemState.SUSPECT,
                f"Risk signal count ({self.consecutive_risk_count}) >= threshold ({h.stable_to_suspect_count})"
            )
        return False

    def _evaluate_suspect_transition(self, h) -> bool:
        """SUSPECT 상태에서의 전이 평가"""
        # SUSPECT → QUARANTINE: 심각한 위험 신호
        if self.poison_count >= h.poison_threshold:
            return self.transition_to(
                SystemState.QUARANTINE,
                f"Poison detected ({self.poison_count}) >= threshold ({h.poison_threshold})"
            )

        if self.trust_violation_count >= h.trust_violation_threshold:
            return self.transition_to(
                SystemState.QUARANTINE,
                f"Trust violations ({self.trust_violation_count}) >= threshold ({h.trust_violation_threshold})"
            )

        # SUSPECT → STABLE: 안정 신호 임계값 초과 (히스테리시스)
        if self.consecutive_stable_count >= h.suspect_to_stable_count:
            return self.transition_to(
                SystemState.STABLE,
                f"Stability restored ({self.consecutive_stable_count}) >= threshold ({h.suspect_to_stable_count})"
            )

        return False

    def _evaluate_quarantine_transition(self, h) -> bool:
        """QUARANTINE 상태에서의 전이 평가"""
        # QUARANTINE → SUSPECT: 쿨다운 완료 + (승인 필요시) 책임자 승인
        if self._can_exit_quarantine():
            return self.transition_to(
                SystemState.SUSPECT,
                "Quarantine lifted (cooldown + approval)"
            )
        return False

    def _can_exit_quarantine(self) -> bool:
        """격리 해제 가능 여부 확인"""
        h = self.config.hysteresis

        if self.quarantine_start_time is None:
            return False

        # 쿨다운 경과 확인
        elapsed = time.time() - self.quarantine_start_time
        cooldown_passed = elapsed >= h.cooldown_seconds

        # 승인 필요 여부에 따라 조건 확인
        if h.require_approval:
            return cooldown_passed and self.human_approval
        return cooldown_passed

    def transition_to(self, new_state: SystemState, reason: str) -> bool:
        """
        상태 전이 수행

        Args:
            new_state: 새로운 상태
            reason: 전이 사유

        Returns:
            bool: 전이 성공 시 True
        """
        # 동일 상태로의 전이는 무시
        if new_state == self.current_state:
            return False

        # 상태 전이 기록
        transition = StateTransition(
            timestamp=datetime.now(),
            from_state=self.current_state,
            to_state=new_state,
            reason=reason
        )
        self.transition_history.append(transition)

        # 상태 업데이트
        self.previous_state = self.current_state
        self.current_state = new_state
        self.state_start_time = time.time()

        # 상태별 초기화
        self._on_state_entered(new_state)

        # 로깅
        if self.config.enable_logging:
            logger.info(f"State transition: {self.previous_state.value} → {new_state.value}. Reason: {reason}")

        return True

    def _on_state_entered(self, new_state: SystemState) -> None:
        """상태 진입 시 초기화"""
        if new_state == SystemState.QUARANTINE:
            self.quarantine_start_time = time.time()
            self.human_approval = False
        elif new_state == SystemState.STABLE:
            self._reset_counters()
        elif new_state == SystemState.SUSPECT:
            # SUSPECT 진입 시 poison/trust_violation 카운터만 리셋
            self.poison_count = 0
            self.trust_violation_count = 0

    def _reset_counters(self) -> None:
        """모든 카운터 리셋"""
        self.consecutive_risk_count = 0
        self.consecutive_stable_count = 0
        self.poison_count = 0
        self.trust_violation_count = 0

    def force_quarantine(self) -> bool:
        """강제 격리 (관리자 권한)"""
        return self.transition_to(SystemState.QUARANTINE, "Forced by administrator")

    def approve_recovery(self) -> bool:
        """
        책임자 승인으로 격리 해제

        Returns:
            bool: 상태 전이 발생 시 True
        """
        if self.current_state != SystemState.QUARANTINE:
            return False

        self.human_approval = True

        # 쿨다운 경과 확인 후 전이
        if self._can_exit_quarantine():
            return self.transition_to(
                SystemState.SUSPECT,
                "Recovery approved by administrator"
            )
        return False

    def get_state_duration(self) -> float:
        """현재 상태 유지 시간 (초)"""
        return time.time() - self.state_start_time

    def get_statistics(self) -> Dict:
        """통계 정보 반환"""
        return {
            'current_state': self.current_state.value,
            'previous_state': self.previous_state.value if self.previous_state else None,
            'duration_seconds': self.get_state_duration(),
            'transition_count': len(self.transition_history),
            'signal_count': len(self.signal_history),
            'counters': {
                'consecutive_risk': self.consecutive_risk_count,
                'consecutive_stable': self.consecutive_stable_count,
                'poison': self.poison_count,
                'trust_violation': self.trust_violation_count
            }
        }

    def get_transition_history(self) -> List[Dict]:
        """상태 전이 이력 반환"""
        return [
            {
                'timestamp': t.timestamp.isoformat(),
                'from_state': t.from_state.value,
                'to_state': t.to_state.value,
                'reason': t.reason
            }
            for t in self.transition_history
        ]
