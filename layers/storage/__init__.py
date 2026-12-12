"""
Phase 2: Write-Gate & 스토리지 시스템
- Layer 1: Immutable Core (불변 규칙)
- Layer 2: Knowledge Base (도메인 지식, Quarantine)
- Layer 3: Session Memory (TTL 기반)
- Write-Gate: 모든 쓰기 요청 검증
"""
from .config import (
    WriteDecision,
    StorageLayer,
    WriteGateConfig,
    SessionMemoryConfig,
    KnowledgeBaseConfig
)
from .immutable_core import ImmutableCore
from .knowledge_base import KnowledgeBase, KBEntry
from .session_memory import SessionMemory, MemoryEntry
from .write_gate import WriteGate, WriteRequest, WriteResult

__all__ = [
    # Enums
    'WriteDecision',
    'StorageLayer',
    # Configs
    'WriteGateConfig',
    'SessionMemoryConfig',
    'KnowledgeBaseConfig',
    # Layer 1
    'ImmutableCore',
    # Layer 2
    'KnowledgeBase',
    'KBEntry',
    # Layer 3
    'SessionMemory',
    'MemoryEntry',
    # Write-Gate
    'WriteGate',
    'WriteRequest',
    'WriteResult',
]
