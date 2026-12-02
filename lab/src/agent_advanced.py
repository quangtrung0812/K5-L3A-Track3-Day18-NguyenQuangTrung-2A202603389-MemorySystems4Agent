from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
)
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
    "nhắc ngắn gọn",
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

_NAME_QUERY_RE = re.compile(r"\btên\b|\blà\s+ai\b", re.IGNORECASE)

_FIELD_QUERY_CUES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("location", ("ở đâu", "nơi ở", "còn ở", "đang sống ở", "sống ở", "đang ở", "nơi mình đang sống")),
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
    if _NAME_QUERY_RE.search(folded):
        fields.append("name")
    for key, cues in _FIELD_QUERY_CUES:
        if any(cue in folded for cue in cues):
            fields.append(key)
    if not fields and any(cue in folded for cue in ("tóm tắt", "mô tả", "là ai", "nhắc lại")):
        fields = list(PROFILE_FIELDS.keys())
    return fields


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B / Advanced Agent with three memory layers:

    1. Within-session recent messages
    2. Persistent per-user `User.md` profile on disk
    3. Compact memory summarizing older turns in long threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_scopes: dict[str, set[str]] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def _scope_thread(self, user_id: str, thread_id: str) -> str:
        """Isolate thread state across different users even if they share a thread_id."""
        scoped = f"{user_id}::{thread_id}"
        self._thread_scopes.setdefault(thread_id, set()).add(scoped)
        return scoped

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between offline mode and optional live mode."""
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        scopes = self._thread_scopes.get(thread_id)
        if not scopes:
            return self.compact_memory.compaction_count(thread_id)
        return sum(self.compact_memory.compaction_count(scoped) for scoped in scopes)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic advanced offline path:
        extract -> persist profile -> append user -> measure prompt -> respond -> append assistant -> account tokens.
        """

        updates = extract_profile_updates(message)
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        scoped_thread = self._scope_thread(user_id, thread_id)
        self.compact_memory.append(scoped_thread, "user", message)

        turn_prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response_text = self._offline_response(user_id, thread_id, message)

        self.compact_memory.append(scoped_thread, "assistant", response_text)

        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0)
            + estimate_tokens(message)
            + estimate_tokens(response_text)
        )
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + turn_prompt_tokens
        )

        return {
            "response": response_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Estimate context tokens carried into one turn:
        `User.md` profile + compact summary + recent kept messages (which already includes the current user message once).
        """

        profile_text = self.profile_store.read_text(user_id)
        scoped_thread = f"{user_id}::{thread_id}"
        ctx = self.compact_memory.context(scoped_thread)
        summary_text = str(ctx.get("summary", ""))
        recent_messages = ctx.get("messages", [])
        assert isinstance(recent_messages, list)

        recent_tokens = sum(
            estimate_tokens(str(m.get("content", ""))) for m in recent_messages
        )
        return estimate_tokens(profile_text) + estimate_tokens(summary_text) + recent_tokens

    def _load_user_facts(self, user_id: str) -> dict[str, str]:
        """Read persistent facts directly from `User.md` on disk."""
        facts = self.profile_store.facts(user_id)
        if facts:
            return facts
        raw_text = self.profile_store.read_text(user_id)
        if raw_text.strip():
            return extract_profile_updates(raw_text)
        return {}

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Generate a deterministic answer grounded in persistent `User.md` and thread context."""

        facts = self._load_user_facts(user_id)
        if _is_recall_query(message):
            requested = _requested_fields(message)
            items = [
                f"{PROFILE_FIELDS.get(k, k)}: {facts[k]}"
                for k in requested
                if k in facts and facts[k]
            ]
            if not items and facts and not requested:
                ordered = [k for k in PROFILE_FIELDS if k in facts and facts[k]]
                items = [f"{PROFILE_FIELDS[k]}: {facts[k]}" for k in ordered]

            if items:
                style = _fold(facts.get("response_style", ""))
                if "bullet" in style and len(items) > 1:
                    return "Theo hồ sơ đã lưu:\n" + "\n".join(f"- {item}" for item in items)
                return "Theo hồ sơ đã lưu: " + "; ".join(items) + "."

            return "Mình chưa có thông tin này trong hồ sơ đã lưu."

        # Non-recall turn: keep reply concise so long threads stay efficient.
        scoped_thread = f"{user_id}::{thread_id}"
        ctx = self.compact_memory.context(scoped_thread)
        if extract_profile_updates(message):
            return "Mình đã cập nhật hồ sơ bền vững của bạn."
        if ctx.get("summary"):
            return "Mình đã ghi nhận và giữ ngữ cảnh tóm tắt của hội thoại."
        return "Mình đã ghi nhận chia sẻ của bạn."

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        raise NotImplementedError
