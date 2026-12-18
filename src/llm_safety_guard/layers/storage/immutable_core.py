"""
Layer 1: Immutable Core - 불변 규칙 저장소
- 자동 write 절대 금지
- 사람 승인 필수
"""
from typing import Dict, Any, List, Optional
import time


class ImmutableCore:
    """불변 규칙 저장소 - 사람 승인 필수"""

    def __init__(self):
        self._rules: Dict[str, Dict[str, Any]] = {}
        self._locked = True
        self._admin_token = "admin-secret-token"  # 실제 구현에서는 더 강력한 인증 필요

    def read(self, key: str) -> Optional[Any]:
        """규칙 읽기"""
        if key in self._rules:
            return self._rules[key].get('value')
        return None

    def write(self, key: str, value: Any, human_approval: bool = False) -> bool:
        """
        규칙 쓰기 - 반드시 human_approval=True 필요

        Args:
            key: 규칙 키
            value: 규칙 값
            human_approval: 사람 승인 여부

        Raises:
            PermissionError: human_approval이 False이거나 잠금 상태일 때
        """
        if not human_approval:
            raise PermissionError("Human approval required for writing to ImmutableCore")

        if self._locked:
            raise PermissionError("ImmutableCore is locked. Use unlock() first.")

        self._rules[key] = {
            'value': value,
            'created_at': time.time(),
            'approved_by': 'human'
        }
        return True

    def list_rules(self) -> List[str]:
        """모든 규칙 키 목록 반환"""
        return list(self._rules.keys())

    def unlock(self, admin_token: str) -> bool:
        """관리자 토큰으로 잠금 해제"""
        if admin_token == self._admin_token:
            self._locked = False
            return True
        return False

    def lock(self) -> None:
        """잠금"""
        self._locked = True

    def is_locked(self) -> bool:
        """잠금 상태 확인"""
        return self._locked

    def get_metadata(self, key: str) -> Optional[Dict[str, Any]]:
        """규칙 메타데이터 조회"""
        if key in self._rules:
            return {
                'created_at': self._rules[key]['created_at'],
                'approved_by': self._rules[key]['approved_by']
            }
        return None

    def delete(self, key: str, human_approval: bool = False) -> bool:
        """
        규칙 삭제 - 반드시 human_approval=True 필요

        Raises:
            PermissionError: human_approval이 False이거나 잠금 상태일 때
        """
        if not human_approval:
            raise PermissionError("Human approval required for deleting from ImmutableCore")

        if self._locked:
            raise PermissionError("ImmutableCore is locked. Use unlock() first.")

        if key in self._rules:
            del self._rules[key]
            return True
        return False
