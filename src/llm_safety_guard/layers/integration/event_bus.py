"""
이벤트 버스
- 구독/발행 패턴
- 이벤트 히스토리 관리
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Callable, Optional, Any
import logging

from llm_safety_guard.layers.integration.config import EventType

logger = logging.getLogger(__name__)


@dataclass
class Event:
    """이벤트 데이터"""
    event_type: EventType
    data: Any
    source: str = ""
    timestamp: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> Dict:
        """딕셔너리 변환"""
        return {
            'event_type': self.event_type.name,
            'data': str(self.data)[:100],  # 데이터 요약
            'source': self.source,
            'timestamp': self.timestamp.isoformat()
        }


class EventBus:
    """이벤트 버스 - 구독/발행 패턴"""

    def __init__(self, max_history: int = 1000):
        """
        Args:
            max_history: 히스토리 최대 크기
        """
        self.max_history = max_history
        self._subscribers: Dict[EventType, List[Callable]] = {}
        self._event_history: List[Event] = []

    def subscribe(self, event_type: EventType, handler: Callable[[Event], None]) -> None:
        """
        이벤트 구독

        Args:
            event_type: 이벤트 타입
            handler: 핸들러 함수 (Event를 받음)
        """
        if event_type not in self._subscribers:
            self._subscribers[event_type] = []

        if handler not in self._subscribers[event_type]:
            self._subscribers[event_type].append(handler)
            logger.debug(f"Subscribed to {event_type.name}")

    def unsubscribe(self, event_type: EventType, handler: Callable[[Event], None]) -> bool:
        """
        구독 해제

        Args:
            event_type: 이벤트 타입
            handler: 핸들러 함수

        Returns:
            bool: 해제 성공 여부
        """
        if event_type in self._subscribers:
            if handler in self._subscribers[event_type]:
                self._subscribers[event_type].remove(handler)
                logger.debug(f"Unsubscribed from {event_type.name}")
                return True
        return False

    def publish(self, event_type: EventType, data: Any, source: str = "") -> Event:
        """
        이벤트 발행

        Args:
            event_type: 이벤트 타입
            data: 이벤트 데이터
            source: 이벤트 소스 (발신자)

        Returns:
            Event: 생성된 이벤트
        """
        event = Event(
            event_type=event_type,
            data=data,
            source=source
        )

        # 히스토리 추가
        self._event_history.append(event)

        # 히스토리 크기 제한
        if len(self._event_history) > self.max_history:
            self._event_history = self._event_history[-self.max_history:]

        # 구독자에게 전달
        handlers = self._subscribers.get(event_type, [])
        for handler in handlers:
            try:
                handler(event)
            except Exception as e:
                logger.error(f"Error in event handler: {e}")

        logger.debug(f"Published {event_type.name} from {source}")
        return event

    def get_history(self, event_type: Optional[EventType] = None,
                    limit: int = 100) -> List[Event]:
        """
        이벤트 히스토리 조회

        Args:
            event_type: 필터할 이벤트 타입 (None이면 전체)
            limit: 최대 개수

        Returns:
            List[Event]: 이벤트 목록
        """
        if event_type is None:
            return self._event_history[-limit:]
        else:
            filtered = [e for e in self._event_history if e.event_type == event_type]
            return filtered[-limit:]

    def clear_history(self) -> int:
        """
        히스토리 초기화

        Returns:
            int: 삭제된 이벤트 수
        """
        count = len(self._event_history)
        self._event_history.clear()
        logger.debug(f"Cleared {count} events from history")
        return count

    def get_subscriber_count(self, event_type: Optional[EventType] = None) -> int:
        """
        구독자 수 조회

        Args:
            event_type: 이벤트 타입 (None이면 전체)

        Returns:
            int: 구독자 수
        """
        if event_type is None:
            return sum(len(handlers) for handlers in self._subscribers.values())
        return len(self._subscribers.get(event_type, []))

    def get_status(self) -> Dict:
        """상태 조회"""
        return {
            'event_types_subscribed': list(self._subscribers.keys()),
            'total_subscribers': self.get_subscriber_count(),
            'history_size': len(self._event_history),
            'max_history': self.max_history
        }