from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import PROFILE_FIELDS, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model

_RECALL_TRIGGERS = (
    "?",
    "là gì",
    "tên gì",
    "ở đâu",
    "nghề gì",
    "con gì",
    "món gì",
    "như thế nào",
    "nhắc lại",
    "tóm tắt",
    "mô tả",
    "có biết",
    "bạn biết",
    "có nhớ",
    "thử nhớ",
    "phải không",
    "đúng không",
    "còn ở",
    "đâu mới là",
)

_FIELD_QUERY_CUES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("name", ("tên mình", "tên gì", "tên là gì", "tên,", "tên và", "là ai")),
    ("location", ("ở đâu", "nơi ở", "còn ở", "đang sống ở", "sống ở", "đang ở")),
    ("profession", ("nghề", "làm gì", "công việc")),
    ("response_style", ("style", "kiểu trả lời", "cách trả lời", "phong cách trả lời")),
    ("interests", ("quan tâm", "sở thích", "chủ đề kỹ thuật")),
    ("favorite_drink", ("đồ uống", "thức uống", "uống gì")),
    ("favorite_food", ("món ăn", "ăn gì")),
    ("pet", ("nuôi", "thú cưng", "con gì")),
)


def _fold(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def _is_recall_query(message: str) -> bool:
    folded = _fold(message).strip()
    if not folded:
        return False
    return any(trigger in folded for trigger in _RECALL_TRIGGERS)


def _requested_fields(message: str) -> list[str]:
    folded = _fold(message)
    fields: list[str] = []
    for key, cues in _FIELD_QUERY_CUES:
        if any(cue in folded for cue in cues):
            fields.append(key)
    if not fields and any(cue in folded for cue in ("tóm tắt", "mô tả", "là ai", "nhắc lại")):
        fields = list(PROFILE_FIELDS.keys())
    return fields


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A / Baseline Agent.

    - Within-session memory only (isolated per thread_id)
    - No persistent `User.md`
    - Forgets long-term facts across new threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return the agent response and token accounting for one turn.

        Note: `user_id` is accepted by the shared interface, but BaselineAgent intentionally
        scopes memory strictly to `thread_id` with no cross-thread or persistent storage.
        """

        _ = user_id
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session is not None else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session is not None else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _thread_facts(self, messages: list[dict[str, str]]) -> dict[str, str]:
        """Extract facts strictly from earlier user messages within the same thread."""
        facts: dict[str, str] = {}
        for msg in messages:
            if msg.get("role") != "user":
                continue
            updates = extract_profile_updates(msg.get("content", ""))
            for key, value in updates.items():
                facts[key] = value
        return facts

    def _offline_response(self, session: SessionState, message: str) -> str:
        # Inspect only prior messages in this thread (excluding the current turn).
        prior_messages = session.messages[:-1]
        if _is_recall_query(message):
            facts = self._thread_facts(prior_messages)
            requested = _requested_fields(message)
            found = [
                f"{PROFILE_FIELDS.get(k, k)}: {facts[k]}"
                for k in requested
                if k in facts and facts[k]
            ]
            if found:
                return "Trong phiên này, mình ghi nhận: " + "; ".join(found) + "."
            if facts and not requested:
                summary = "; ".join(f"{PROFILE_FIELDS.get(k, k)}: {v}" for k, v in facts.items())
                return "Trong phiên này, mình ghi nhận: " + summary + "."
            return "Mình chưa có thông tin về điều này trong phiên hội thoại hiện tại."

        return "Mình đã ghi nhận chia sẻ của bạn trong phiên hội thoại hiện tại."

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        # Uncompacted baseline processes the full thread history + current user message once.
        turn_prompt_tokens = sum(
            estimate_tokens(m.get("content", "")) for m in session.messages
        )
        response_text = self._offline_response(session, message)

        session.messages.append({"role": "assistant", "content": response_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response_text)
        session.prompt_tokens_processed += turn_prompt_tokens

        return {
            "response": response_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "offline",
        }

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError
