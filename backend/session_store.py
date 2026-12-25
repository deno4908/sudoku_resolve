"""Thread-safe LRU session cache storing original images & inverse homographies for /api/re-solve."""

from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class SessionRecord:
    original_bgr: np.ndarray
    warped_bgr: Optional[np.ndarray]
    m_inv: Optional[np.ndarray]
    quad_points: Optional[np.ndarray]
    dark_mode: bool
    board_px: int
    created_at: float
    killer_cages: Optional[list[dict]] = None


class SessionStore:
    """In-memory LRU cache with TTL for recent solve sessions."""

    def __init__(self, max_items: int = 30, ttl_seconds: float = 3600.0) -> None:
        self.max_items = max_items
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._store: OrderedDict[str, SessionRecord] = OrderedDict()

    def _evict_expired(self) -> None:
        now = time.time()
        expired = [k for k, rec in self._store.items() if (now - rec.created_at) > self.ttl_seconds]
        for k in expired:
            del self._store[k]

    def put(
        self,
        original_bgr: np.ndarray,
        warped_bgr: Optional[np.ndarray],
        m_inv: Optional[np.ndarray],
        quad_points: Optional[np.ndarray],
        dark_mode: bool,
        board_px: int = 540,
        killer_cages: Optional[list[dict]] = None,
    ) -> str:
        session_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._evict_expired()
            while len(self._store) >= self.max_items:
                self._store.popitem(last=False)
            self._store[session_id] = SessionRecord(
                original_bgr=original_bgr,
                warped_bgr=warped_bgr,
                m_inv=m_inv,
                quad_points=quad_points,
                dark_mode=dark_mode,
                board_px=board_px,
                created_at=time.time(),
                killer_cages=killer_cages,
            )
        return session_id

    def get(self, session_id: str) -> Optional[SessionRecord]:
        with self._lock:
            self._evict_expired()
            rec = self._store.get(session_id)
            if rec is not None:
                self._store.move_to_end(session_id)
            return rec

    def count(self) -> int:
        with self._lock:
            self._evict_expired()
            return len(self._store)
