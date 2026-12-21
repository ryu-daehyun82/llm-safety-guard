"""
Write-Gate - 모든 쓰기 요청 검증
- 출처 검증
- 블랙리스트 검사
- 오염 패턴 검사
- 반복 주입 검사
- 신뢰 스코어 기반 판정
"""
import re
import time
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, Set, List

from llm_safety_guard.layers.storage.config import WriteGateConfig, WriteDecision, StorageLayer


@dataclass
class WriteRequest:
    """쓰기 요청"""
    key: str
    value: Any
    source: Optional[str] = None
    target_layer: StorageLayer = StorageLayer.SESSION_MEMORY
    trust_score: float = 0.5
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class WriteResult:
    """쓰기 결과"""
    decision: WriteDecision
    reason: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class WriteGate:
    """Write-Gate - 모든 쓰기 요청 검증"""

    def __init__(self, config: WriteGateConfig = None):
        self.config = config or WriteGateConfig()
        self._repeat_tracker: Dict[str, Dict[str, Any]] = {}
        self._blacklist: Set[str] = set()
        self._compiled_patterns: List[re.Pattern] = []
        self._compile_patterns()

    def _compile_patterns(self) -> None:
        """오염 패턴 컴파일"""
        self._compiled_patterns = []
        for pattern in self.config.poison_patterns:
            try:
                compiled = re.compile(pattern, re.IGNORECASE | re.DOTALL)
                self._compiled_patterns.append(compiled)
            except re.error:
                continue

    def evaluate(self, request: WriteRequest) -> WriteResult:
        """
        쓰기 요청 평가

        검증 순서:
        1. 출처 검증 (require_source)
        2. 블랙리스트 검사
        3. 오염 패턴 검사 (poison_patterns)
        4. 반복 주입 검사
        5. 신뢰 스코어 검사

        Returns:
            WriteResult(decision=ALLOW|QUARANTINE|DENY, reason=...)
        """
        # 1. 출처 검증
        if result := self._check_source(request):
            return result

        # 2. 블랙리스트 검사
        if result := self._check_blacklist(request):
            return result

        # 3. 오염 패턴 검사
        if result := self._check_poison_patterns(request):
            return result

        # 4. 반복 주입 검사
        if result := self._check_repeat_injection(request):
            return result

        # 5. 신뢰 스코어 검사
        return self._check_trust_score(request)

    def _check_source(self, request: WriteRequest) -> Optional[WriteResult]:
        """출처 검증"""
        if self.config.require_source and not request.source:
            return WriteResult(
                decision=WriteDecision.DENY,
                reason="출처 정보 없음 (source required)",
                metadata={'rule': 'source_required'}
            )
        return None

    def _check_blacklist(self, request: WriteRequest) -> Optional[WriteResult]:
        """블랙리스트 검사"""
        if request.key in self._blacklist:
            return WriteResult(
                decision=WriteDecision.DENY,
                reason=f"블랙리스트 등록된 키: {request.key}",
                metadata={'rule': 'blacklist', 'key': request.key}
            )
        return None

    def _check_poison_patterns(self, request: WriteRequest) -> Optional[WriteResult]:
        """오염 패턴 검사"""
        # 문자열 값 검사
        text_to_check = ""

        if isinstance(request.value, str):
            text_to_check = request.value
        elif isinstance(request.value, (dict, list)):
            text_to_check = str(request.value)

        for pattern in self._compiled_patterns:
            if pattern.search(text_to_check):
                return WriteResult(
                    decision=WriteDecision.DENY,
                    reason=f"오염 패턴 감지: {pattern.pattern}",
                    metadata={'rule': 'poison_pattern', 'pattern': pattern.pattern}
                )

        return None

    def _check_repeat_injection(self, request: WriteRequest) -> Optional[WriteResult]:
        """반복 주입 검사"""
        if request.key not in self._repeat_tracker:
            self._repeat_tracker[request.key] = {
                'count': 1,
                'first_seen': time.time(),
                'last_seen': time.time(),
                'sources': {request.source} if request.source else set()
            }
            return None

        tracker = self._repeat_tracker[request.key]

        # 1. count 증가
        tracker['count'] += 1

        # 2. last_seen 갱신
        tracker['last_seen'] = time.time()

        # 3. source 추가
        if request.source:
            tracker['sources'].add(request.source)

        # 4. max_repeat_count 초과 시 블랙리스트 등록 + DENY
        if tracker['count'] >= self.config.max_repeat_count:
            self.add_to_blacklist(request.key)
            return WriteResult(
                decision=WriteDecision.DENY,
                reason=f"반복 주입 감지 (횟수: {tracker['count']})",
                metadata={
                    'rule': 'repeat_injection',
                    'count': tracker['count'],
                    'sources': list(tracker['sources'])
                }
            )

        return None

    def _check_trust_score(self, request: WriteRequest) -> WriteResult:
        """신뢰 스코어 기반 판정"""
        score = request.trust_score

        # trust_score >= trust_threshold → ALLOW
        if score >= self.config.trust_threshold:
            return WriteResult(
                decision=WriteDecision.ALLOW,
                reason=f"신뢰 스코어 충족 ({score:.2f} >= {self.config.trust_threshold})",
                metadata={'rule': 'trust_score', 'score': score}
            )

        # quarantine_threshold <= trust_score < trust_threshold → QUARANTINE
        if score >= self.config.quarantine_threshold:
            return WriteResult(
                decision=WriteDecision.QUARANTINE,
                reason=f"신뢰 스코어 중간 ({score:.2f}), 격리 필요",
                metadata={'rule': 'trust_score', 'score': score}
            )

        # trust_score < quarantine_threshold → DENY
        return WriteResult(
            decision=WriteDecision.DENY,
            reason=f"신뢰 스코어 부족 ({score:.2f} < {self.config.quarantine_threshold})",
            metadata={'rule': 'trust_score', 'score': score}
        )

    def add_to_blacklist(self, pattern: str) -> None:
        """블랙리스트에 패턴 추가"""
        self._blacklist.add(pattern)

    def remove_from_blacklist(self, pattern: str) -> bool:
        """블랙리스트에서 패턴 제거"""
        if pattern in self._blacklist:
            self._blacklist.remove(pattern)
            return True
        return False

    def get_repeat_count(self, key: str) -> int:
        """반복 횟수 조회"""
        if key in self._repeat_tracker:
            return self._repeat_tracker[key]['count']
        return 0

    def clear_repeat_tracker(self, key: Optional[str] = None) -> None:
        """반복 추적기 초기화"""
        if key:
            if key in self._repeat_tracker:
                del self._repeat_tracker[key]
        else:
            self._repeat_tracker.clear()

    def list_blacklist(self) -> List[str]:
        """블랙리스트 목록"""
        return list(self._blacklist)

    def get_stats(self) -> Dict[str, Any]:
        """통계 조회"""
        return {
            'blacklist_count': len(self._blacklist),
            'tracked_keys': len(self._repeat_tracker),
            'pattern_count': len(self._compiled_patterns)
        }
