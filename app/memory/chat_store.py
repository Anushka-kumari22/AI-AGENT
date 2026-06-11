"""
memory/chat_store.py
--------------------
In-memory chat history store.
Stores conversation turns per session_id.
Future upgrade: replace with Redis for persistence across restarts.
"""

import uuid
from datetime import datetime
from app.core.logger import logger


class ChatSession:
    def __init__(self, session_id: str):
        self.session_id  = session_id
        self.created_at  = datetime.now().isoformat()
        self.turns: list = []

    def add_turn(self, role: str, content: str):
        self.turns.append({
            "role":      role,
            "content":   content,
            "timestamp": datetime.now().isoformat(),
        })

    def get_history(self, max_turns: int = 10) -> list:
        """Return last N turns for context injection."""
        return self.turns[-max_turns:]

    def clear(self):
        self.turns = []

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "created_at": self.created_at,
            "turn_count": len(self.turns),
            "turns":      self.turns,
        }


class ChatStore:
    """
    In-memory store for all chat sessions.
    Sessions are keyed by session_id (UUID).
    """

    def __init__(self):
        self._sessions: dict[str, ChatSession] = {}

    def create_session(self) -> str:
        """Create a new session and return its ID."""
        session_id = str(uuid.uuid4())
        self._sessions[session_id] = ChatSession(session_id)
        logger.info(f"ChatStore | new session={session_id}")
        return session_id

    def get_session(self, session_id: str) -> ChatSession | None:
        return self._sessions.get(session_id)

    def get_or_create(self, session_id: str | None) -> ChatSession:
        """Get existing session or create new one if not found."""
        if session_id and session_id in self._sessions:
            return self._sessions[session_id]
        new_id = self.create_session()
        return self._sessions[new_id]

    def delete_session(self, session_id: str) -> bool:
        if session_id in self._sessions:
            del self._sessions[session_id]
            logger.info(f"ChatStore | deleted session={session_id}")
            return True
        return False

    def list_sessions(self) -> list:
        return [s.to_dict() for s in self._sessions.values()]

    def session_count(self) -> int:
        return len(self._sessions)


# Singleton
chat_store = ChatStore()