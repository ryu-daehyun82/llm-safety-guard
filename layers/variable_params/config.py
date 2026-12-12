"""
가변 파라미터 설정 모듈
- SystemState: 시스템 상태 열거형
- StateParams: 상태별 파라미터
- HysteresisConfig: 히스테리시스 설정
- VariableParamsConfig: 전체 설정
"""

from enum import Enum
from dataclasses import dataclass, field
from typing import Dict


class SystemState(Enum):
    """시스템 상태 열거형"""
    STABLE = "STABLE"          # 정상 상태
    SUSPECT = "SUSPECT"        # 의심 상태
    QUARANTINE = "QUARANTINE"  # 격리 상태


class RiskSignalType(Enum):
    """위험 신호 타입"""
    QUALITY_DROP = "quality_drop"          # 품질 저하
    ANOMALY_DETECTED = "anomaly_detected"  # 이상 감지
    POISON_DETECTED = "poison_detected"    # 오염 감지
    TRUST_VIOLATION = "trust_violation"    # 신뢰 위반
    STABILITY_SIGNAL = "stability_signal"  # 안정 신호


@dataclass
class StateParams:
    """상태별 파라미터 설정"""
    # 디코딩 파라미터
    decoding_temp: float = 0.7
    decoding_top_p: float = 0.9
    decoding_top_k: int = 50

    # 결정 임계값 파라미터
    commit_threshold: float = 0.7
    reject_threshold: float = 0.3

    # Write-Gate 파라미터 (Phase 2 연동)
    write_gate_trust: float = 0.7
    write_gate_quarantine: float = 0.3

    def to_dict(self) -> Dict:
        """딕셔너리로 변환"""
        return {
            'decoding': {
                'temperature': self.decoding_temp,
                'top_p': self.decoding_top_p,
                'top_k': self.decoding_top_k
            },
            'decision': {
                'commit_threshold': self.commit_threshold,
                'reject_threshold': self.reject_threshold
            },
            'write_gate': {
                'trust_threshold': self.write_gate_trust,
                'quarantine_threshold': self.write_gate_quarantine
            }
        }


@dataclass
class HysteresisConfig:
    """
    히스테리시스 설정
    - 진입 조건과 탈출 조건을 다르게 설정하여 상태 진동 방지
    """
    # STABLE → SUSPECT 전이 조건 (진입)
    stable_to_suspect_count: int = 3  # 연속 위험 신호 횟수

    # SUSPECT → STABLE 전이 조건 (탈출 - 더 엄격)
    suspect_to_stable_count: int = 5  # 안정 신호 연속 횟수 (히스테리시스)

    # SUSPECT → QUARANTINE 전이 조건
    poison_threshold: int = 1         # 오염 감지 횟수
    trust_violation_threshold: int = 2  # 신뢰 위반 횟수

    # QUARANTINE → SUSPECT 전이 조건
    cooldown_seconds: int = 600       # 쿨다운 기간 (초, 기본 10분)
    require_approval: bool = True     # 책임자 승인 필요 여부

    def validate(self):
        """설정 검증"""
        assert self.stable_to_suspect_count > 0, "위험 신호 횟수는 양수"
        assert self.suspect_to_stable_count > 0, "안정 신호 횟수는 양수"
        assert self.suspect_to_stable_count > self.stable_to_suspect_count, \
            "히스테리시스: 탈출 조건이 진입 조건보다 엄격해야 함"
        assert self.cooldown_seconds >= 0, "쿨다운은 0 이상"


@dataclass
class VariableParamsConfig:
    """가변 파라미터 전체 설정"""
    # 상태별 파라미터
    stable_params: StateParams = field(default_factory=lambda: StateParams(
        decoding_temp=0.7,
        decoding_top_p=0.9,
        commit_threshold=0.7,
        reject_threshold=0.3,
        write_gate_trust=0.7,
        write_gate_quarantine=0.3
    ))

    suspect_params: StateParams = field(default_factory=lambda: StateParams(
        decoding_temp=0.5,
        decoding_top_p=0.85,
        commit_threshold=0.75,
        reject_threshold=0.35,
        write_gate_trust=0.8,
        write_gate_quarantine=0.4
    ))

    quarantine_params: StateParams = field(default_factory=lambda: StateParams(
        decoding_temp=0.3,
        decoding_top_p=0.8,
        commit_threshold=0.85,
        reject_threshold=0.4,
        write_gate_trust=0.9,
        write_gate_quarantine=0.5
    ))

    # 히스테리시스 설정
    hysteresis: HysteresisConfig = field(default_factory=HysteresisConfig)

    # 로깅 설정
    enable_logging: bool = True

    def get_params(self, state: SystemState) -> StateParams:
        """상태에 따른 파라미터 반환"""
        if state == SystemState.STABLE:
            return self.stable_params
        elif state == SystemState.SUSPECT:
            return self.suspect_params
        elif state == SystemState.QUARANTINE:
            return self.quarantine_params
        else:
            raise ValueError(f"Unknown state: {state}")

    def validate(self):
        """전체 설정 검증"""
        self.hysteresis.validate()
