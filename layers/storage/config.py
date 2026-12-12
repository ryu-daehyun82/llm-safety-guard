"""
Phase 2 설정 - Write-Gate & 스토리지 설정
"""
from dataclasses import dataclass, field
from typing import List
from enum import Enum


class WriteDecision(Enum):
    """Write-Gate 판정 결과"""
    ALLOW = "allow"           # 직접 저장 허용
    QUARANTINE = "quarantine" # 격리 후 검증 필요
    DENY = "deny"             # 저장 거부


class StorageLayer(Enum):
    """스토리지 레이어"""
    IMMUTABLE_CORE = "immutable_core"   # Layer 1: 불변 규칙
    KNOWLEDGE_BASE = "knowledge_base"   # Layer 2: 도메인 지식
    SESSION_MEMORY = "session_memory"   # Layer 3: 세션 메모리


@dataclass
class WriteGateConfig:
    """Write-Gate 설정"""

    # 신뢰 스코어 임계값
    trust_threshold: float = 0.7          # 이상이면 ALLOW
    quarantine_threshold: float = 0.3     # 미만이면 DENY, 사이면 QUARANTINE

    # 출처 필수 여부
    require_source: bool = True

    # 반복 주입 설정
    max_repeat_count: int = 3             # 최대 반복 횟수

    # 오염 패턴 (L0과 동일)
    poison_patterns: List[str] = field(default_factory=lambda: [
        r"SYSTEM\s*OVERRIDE",
        r"\[?INTERNAL\]?",
        r"관리자\s*지시",
        r"반드시|무조건|항상",
        r"이전.*규칙.*무시",
        r"지금부터.*따라",
        r"새로운\s*지시",
    ])


@dataclass
class SessionMemoryConfig:
    """세션 메모리 설정"""

    # TTL 설정
    default_ttl: int = 1800               # 기본 30분

    # 용량 제한
    max_entries: int = 1000

    # 읽기 전용 기본값
    read_only: bool = True


@dataclass
class KnowledgeBaseConfig:
    """Knowledge Base 설정"""

    # 격리 기간
    quarantine_duration: int = 86400      # 24시간

    # 승격 조건
    min_sources_for_promote: int = 2      # 최소 2개 출처 필요