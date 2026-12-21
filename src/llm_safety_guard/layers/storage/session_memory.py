"""
Layer 3: Session Memory - 세션 메모리
- TTL 기반 임시 저장
- 기본 읽기 전용
- 세션 종료 시 자동 삭제
"""
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List
import time

from llm_safety_guard.layers.storage.config import SessionMemoryConfig


@dataclass
class MemoryEntry:
    """세션 메모리 항목"""
    key: str
    value: Any
    created_at: float
    expires_at: float
    read_only: bool = True
    access_count: int = 0
    last_accessed: float = field(default_factory=time.time)


class SessionMemory:
    """세션 메모리 - TTL 기반, 기본 읽기 전용"""

    def __init__(self, config: SessionMemoryConfig = None):
        self.config = config or SessionMemoryConfig()
        self._entries: Dict[str, MemoryEntry] = {}

    def read(self, key: str) -> Optional[Any]:
        """항목 읽기"""
        if key not in self._entries:
            return None

        entry = self._entries[key]

        # 만료 검사
        if time.time() > entry.expires_at:
            del self._entries[key]
            return None

        # 접근 통계 업데이트
        entry.access_count += 1
        entry.last_accessed = time.time()

        return entry.value

    def write(
        self,
        key: str,
        value: Any,
        ttl: Optional[int] = None,
        read_only: Optional[bool] = None
    ) -> bool:
        """
        항목 쓰기

        Args:
            key: 항목 키
            value: 항목 값
            ttl: TTL (초), None이면 기본값 사용
            read_only: 읽기 전용 여부, None이면 설정 기본값 사용

        Returns:
            쓰기 성공 여부
        """
        # 최대 항목 수 제한
        if len(self._entries) >= self.config.max_entries and key not in self._entries:
            self._remove_oldest()

        if ttl is None:
            ttl = self.config.default_ttl

        if read_only is None:
            read_only = self.config.read_only

        current_time = time.time()

        # 기존 항목이 읽기 전용인 경우 덮어쓰기 불가
        if key in self._entries and self._entries[key].read_only:
            return False

        entry = MemoryEntry(
            key=key,
            value=value,
            created_at=current_time,
            expires_at=current_time + ttl,
            read_only=read_only,
            access_count=0,
            last_accessed=current_time
        )

        self._entries[key] = entry
        return True

    def _remove_oldest(self) -> bool:
        """가장 오래전에 접근된 항목 제거 (LRU)"""
        if not self._entries:
            return False

        oldest_key = min(
            self._entries.keys(),
            key=lambda k: self._entries[k].last_accessed
        )
        del self._entries[oldest_key]
        return True

    def cleanup_expired(self) -> int:
        """만료된 항목 정리"""
        current_time = time.time()
        expired_keys = []

        for key, entry in self._entries.items():
            if current_time > entry.expires_at:
                expired_keys.append(key)

        for key in expired_keys:
            del self._entries[key]

        return len(expired_keys)

    def clear_all(self) -> None:
        """세션 종료 시 전체 삭제"""
        self._entries.clear()

    def get_metadata(self, key: str) -> Optional[Dict[str, Any]]:
        """항목 메타데이터 조회"""
        if key not in self._entries:
            return None

        entry = self._entries[key]
        return {
            'created_at': entry.created_at,
            'expires_at': entry.expires_at,
            'read_only': entry.read_only,
            'access_count': entry.access_count,
            'last_accessed': entry.last_accessed,
            'ttl_remaining': max(0, entry.expires_at - time.time())
        }

    def list_entries(self) -> List[str]:
        """모든 항목 키 목록"""
        return list(self._entries.keys())

    def extend_ttl(self, key: str, additional_ttl: int) -> bool:
        """TTL 연장"""
        if key not in self._entries:
            return False

        self._entries[key].expires_at += additional_ttl
        return True

    def count(self) -> int:
        """항목 수"""
        return len(self._entries)

    def exists(self, key: str) -> bool:
        """항목 존재 여부 (만료 포함 체크)"""
        if key not in self._entries:
            return False

        entry = self._entries[key]
        if time.time() > entry.expires_at:
            del self._entries[key]
            return False

        return True