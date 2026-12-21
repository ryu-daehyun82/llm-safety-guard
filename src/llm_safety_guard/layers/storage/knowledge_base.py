"""
Layer 2: Knowledge Base - 도메인 지식 저장소
- Quarantine(검역) 후 승격
- 다중 출처 검증 필요
"""
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
import time

from llm_safety_guard.layers.storage.config import KnowledgeBaseConfig


@dataclass
class KBEntry:
    """Knowledge Base 항목"""
    key: str
    value: Any
    source: str
    trust_score: float
    status: str  # "quarantine" | "active" | "rejected"
    created_at: float
    sources: List[str] = field(default_factory=list)
    last_updated: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        """딕셔너리 형태로 변환"""
        return {
            'key': self.key,
            'value': self.value,
            'source': self.source,
            'trust_score': self.trust_score,
            'status': self.status,
            'created_at': self.created_at,
            'sources': self.sources,
            'last_updated': self.last_updated
        }


class KnowledgeBase:
    """도메인 지식 저장소 - Quarantine 후 승격"""

    def __init__(self, config: KnowledgeBaseConfig = None):
        self.config = config or KnowledgeBaseConfig()
        self._quarantine: Dict[str, KBEntry] = {}
        self._active: Dict[str, KBEntry] = {}
        self._rejected: Dict[str, KBEntry] = {}

    def add_to_quarantine(
        self,
        key: str,
        value: Any,
        source: str,
        trust_score: float
    ) -> KBEntry:
        """격리 구역에 항목 추가"""
        if key in self._active:
            raise ValueError(f"Key '{key}' already exists in active storage")

        entry = KBEntry(
            key=key,
            value=value,
            source=source,
            trust_score=trust_score,
            status="quarantine",
            created_at=time.time(),
            sources=[source]
        )

        self._quarantine[key] = entry
        return entry

    def promote(self, key: str, force: bool = False) -> bool:
        """
        격리된 항목을 활성화 구역으로 승격

        Args:
            key: 항목 키
            force: 강제 승격 (검증 무시)

        Returns:
            승격 성공 여부
        """
        if key not in self._quarantine:
            return False

        entry = self._quarantine[key]

        if not force:
            # 다중 출처 검증
            if len(entry.sources) < self.config.min_sources_for_promote:
                return False

            # 격리 시간 검증 (최소 기간 경과 필요)
            quarantine_time = time.time() - entry.created_at
            if quarantine_time < self.config.quarantine_duration:
                return False

        entry.status = "active"
        entry.last_updated = time.time()

        self._active[key] = entry
        del self._quarantine[key]

        return True

    def reject(self, key: str) -> bool:
        """격리된 항목 거부"""
        if key not in self._quarantine:
            return False

        entry = self._quarantine[key]
        entry.status = "rejected"
        entry.last_updated = time.time()

        self._rejected[key] = entry
        del self._quarantine[key]

        return True

    def get(self, key: str) -> Optional[Any]:
        """활성화된 항목 값 조회"""
        if key in self._active:
            return self._active[key].value
        return None

    def get_entry(self, key: str) -> Optional[KBEntry]:
        """항목 전체 정보 조회 (모든 구역에서)"""
        if key in self._active:
            return self._active[key]
        elif key in self._quarantine:
            return self._quarantine[key]
        elif key in self._rejected:
            return self._rejected[key]
        return None

    def add_source(self, key: str, source: str) -> bool:
        """항목에 추가 출처 등록 (승격 조건 충족용)"""
        entry = None

        if key in self._quarantine:
            entry = self._quarantine[key]
        elif key in self._active:
            entry = self._active[key]

        if entry and source not in entry.sources:
            entry.sources.append(source)
            entry.last_updated = time.time()
            return True

        return False

    def list_quarantine(self) -> List[str]:
        """격리된 항목 목록"""
        return list(self._quarantine.keys())

    def list_active(self) -> List[str]:
        """활성화된 항목 목록"""
        return list(self._active.keys())

    def list_rejected(self) -> List[str]:
        """거부된 항목 목록"""
        return list(self._rejected.keys())

    def cleanup_old_quarantine(self, max_age: Optional[int] = None) -> int:
        """오래된 격리 항목 정리 (자동 거부)"""
        if max_age is None:
            max_age = self.config.quarantine_duration * 2

        current_time = time.time()
        keys_to_reject = []

        for key, entry in self._quarantine.items():
            if current_time - entry.created_at > max_age:
                keys_to_reject.append(key)

        for key in keys_to_reject:
            self.reject(key)

        return len(keys_to_reject)

    def get_quarantine_time_remaining(self, key: str) -> Optional[float]:
        """격리 남은 시간 조회"""
        if key not in self._quarantine:
            return None

        entry = self._quarantine[key]
        elapsed = time.time() - entry.created_at
        remaining = self.config.quarantine_duration - elapsed

        return max(0, remaining)
