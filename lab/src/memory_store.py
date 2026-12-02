from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_MERGEABLE_FIELDS = {"interests", "response_style"}
_WINDOWS_RESERVED_NAMES = {
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}
_SAFE_USER_ID_RE = re.compile(r"^[a-z0-9_-]+$")
_PROFILE_LINE_RE = re.compile(r"^\s*-\s*\*\*[^*]+\*\*\s*\(`([a-z_]+)`\)\s*:\s*(.+?)\s*$")
_SIMPLE_LINE_RE = re.compile(r"^\s*-\s*([a-z_]+)\s*:\s*(.+?)\s*$")
_SUMMARY_FACTS_PREFIX = "- Thông tin ổn định: "

_QUESTION_MARKERS = (
    "phải không",
    "đúng không",
    "hay không",
    "có phải",
    "là gì",
    "ở đâu",
    "tên gì",
    "nghề gì",
    "con gì",
    "món gì",
    "như thế nào",
    "thử nhớ lại",
    "bạn có biết",
    "bạn biết",
    "thử mô tả",
    "đâu mới là",
    "nhắc lại giúp",
    "nhắc lại style",
    "có thể nhắc lại",
)

_CLAUSE_SPLIT_RE = re.compile(
    r"(?:\s*[,;]\s*|\s+(?:nhưng|chứ|dù|tuy|trong khi|còn)\s+)",
    re.IGNORECASE,
)

_NOISE_OR_NEGATION_MARKERS = (
    "chỉ là câu đùa",
    "chỉ là đùa",
    "câu đùa",
    "nói đùa",
    "đùa với",
    "đùa thôi",
    "chỉ là nơi đi họp",
    "nơi đi họp",
    "đi họp",
    "bay ra họp",
    "bay vào họp",
    "ra họp",
    "sang họp",
    "đi công tác",
    "công tác",
    "không còn",
    "không phải",
    "không sống",
    "không ở",
    "không làm",
    "đừng nói",
    "đừng lấy",
    "thông tin cũ",
    "ví dụ cũ",
    "lúc đầu",
    "trước đó",
    "trước đây",
    "trước kia",
    "giống case",
)

_LOCATION_CUES = (
    "sống ở",
    "sống tại",
    "đang ở",
    "hiện ở",
    "hiện tại ở",
    "hiện đang ở",
    "mình ở",
    "tôi ở",
    "em ở",
    "vẫn ở",
    "chuyển sang",
    "chuyển về",
    "chuyển tới",
    "chuyển đến",
    "nơi ở",
    "đang làm việc ở",
    "làm việc ở",
    "ở tại",
)

_TEMP_LOCATION_MARKERS = (
    "đi họp",
    "ra họp",
    "vào họp",
    "công tác",
    "du lịch",
    "ghé qua",
    "chỉ là",
    "không sống",
    "không ở",
    "không phải nơi ở",
    "ví dụ cũ",
    "nhắc lại",
    "có nhắc",
)

_NON_PROFESSION_PREFIXES = (
    "việc",
    "sạch",
    "đẹp",
    "rõ",
    "quen",
    "chủ",
    "bài",
    "lab",
    "test",
    "gì",
    "sao",
    "nơi ở",
    "người",
    "một",
    "thêm",
    "hết",
    "xong",
    "lại",
    "cho",
    "theo",
    "được",
    "đúng",
    "sai",
    "nghiệp",
    "mới",
    "cũ",
    "của",
    "hiện tại",
)

_STYLE_KEYWORDS = (
    "ngắn gọn",
    "ngắn",
    "gọn",
    "bullet",
    "ví dụ thực tế",
    "ví dụ thực chiến",
    "trade-off",
    "có cấu trúc",
    "rõ ý",
    "định lượng",
    "rút pattern",
)


def _fold(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def _clean_value(value: str) -> str:
    cleaned = normalize_text(value).strip(" \t\r\n.,;:!?\"'()[]")
    cleaned = re.sub(r"\s+(?:nhé|nha|ạ|nhỉ|nữa|đấy|đó|không đổi)$", "", cleaned, flags=re.IGNORECASE).strip(" ,.;:!?")
    return cleaned


def _clip_text(text: str, max_chars: int = 120) -> str:
    cleaned = normalize_text(text)
    if len(cleaned) <= max_chars:
        return cleaned
    clipped = cleaned[:max_chars].rsplit(" ", 1)[0].strip(" ,.;:")
    return (clipped or cleaned[:max_chars].strip()) + "..."


def _is_question_sentence(sentence: str) -> bool:
    s = normalize_text(sentence)
    if not s:
        return True
    if s.endswith("?"):
        return True
    folded = _fold(s)
    if any(marker in folded for marker in _QUESTION_MARKERS):
        return True
    return False


def _has_any(text_folded: str, markers: tuple[str, ...]) -> bool:
    return any(m in text_folded for m in markers)


def _merge_field_values(existing: str, incoming: str) -> str:
    """Merge multi-aspect fields (interests, response_style) without duplicating tokens."""
    existing_clean = _clean_value(existing)
    incoming_clean = _clean_value(incoming)
    if not existing_clean:
        return incoming_clean
    if not incoming_clean:
        return existing_clean
    if _fold(incoming_clean) in _fold(existing_clean):
        return existing_clean
    if _fold(existing_clean) in _fold(incoming_clean):
        return incoming_clean

    parts: list[str] = []
    seen: list[str] = []
    for chunk in re.split(r"\s*[;,]\s*", f"{existing_clean}; {incoming_clean}"):
        item = _clean_value(chunk)
        if not item:
            continue
        item_f = _fold(item)
        if any(item_f in s for s in seen):
            continue
        parts.append(item)
        seen.append(item_f)
    merged = "; ".join(parts)
    if len(merged) > 260:
        merged = _clip_text(merged, 260)
    return merged


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically using a shared character heuristic.

    - Normalizes Unicode to NFC and strips leading/trailing whitespace.
    - Returns 0 for empty/whitespace-only text.
    - Approximates ~4 characters per token (rounded up, minimum 1 for non-empty text).
    """

    cleaned = unicodedata.normalize("NFC", text or "").strip()
    if not cleaned:
        return 0
    return (len(cleaned) + 3) // 4


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        if not isinstance(user_id, str):
            raise ValueError("user_id must be a string")
        raw = unicodedata.normalize("NFC", user_id).strip()
        if not raw:
            raise ValueError("user_id must not be empty")
        if any(ch in raw for ch in ("/", "\\", "\x00", ":")) or raw in {".", ".."} or ".." in raw:
            raise ValueError(f"Unsafe user_id: {user_id!r}")

        if _SAFE_USER_ID_RE.fullmatch(raw) and raw not in _WINDOWS_RESERVED_NAMES:
            safe_dir = raw
        else:
            slug = re.sub(r"[^a-z0-9_-]+", "_", raw.casefold()).strip("._-") or "user"
            if slug in _WINDOWS_RESERVED_NAMES:
                slug = f"u_{slug}"
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]
            safe_dir = f"{slug}_{digest}"

        root_resolved = self.root_dir.resolve()
        target = self.root_dir / safe_dir / "User.md"
        target_resolved = target.resolve()
        if not target_resolved.is_relative_to(root_resolved) or target_resolved == root_resolved:
            raise ValueError(f"Resolved profile path escapes root_dir for user_id={user_id!r}")
        return target

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        path = self.path_for(user_id)
        if not path.exists():
            return False
        current = path.read_text(encoding="utf-8")
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        if updated == current:
            return False
        path.write_text(updated, encoding="utf-8")
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def facts(self, user_id: str) -> dict[str, str]:
        """Parse structured facts currently stored in `User.md`."""
        text = self.read_text(user_id)
        parsed: dict[str, str] = {}
        for line in text.splitlines():
            match = _PROFILE_LINE_RE.match(line) or _SIMPLE_LINE_RE.match(line)
            if match:
                key, value = match.group(1).strip(), _clean_value(match.group(2))
                if key and value:
                    parsed[key] = value
        return parsed

    def format_profile(self, facts: dict[str, str]) -> str:
        """Render structured facts into deterministic Markdown for `User.md`."""
        lines = ["# User Profile", ""]
        ordered_keys = [k for k in PROFILE_FIELDS if k in facts and facts[k]]
        extra_keys = sorted(k for k in facts if k not in PROFILE_FIELDS and facts[k])
        for key in ordered_keys + extra_keys:
            label = PROFILE_FIELDS.get(key, key)
            lines.append(f"- **{label}** (`{key}`): {facts[key]}")
        return "\n".join(lines) + "\n"

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> bool:
        """Persist new or corrected facts into `User.md`. Returns True if file changed."""
        if not updates:
            return False
        current_facts = self.facts(user_id)
        merged = dict(current_facts)
        changed = False
        for key, raw_value in updates.items():
            value = _clean_value(raw_value)
            if not key or not value:
                continue
            if key in _MERGEABLE_FIELDS and key in merged:
                new_value = _merge_field_values(merged[key], value)
            else:
                new_value = value
            if merged.get(key) != new_value:
                merged[key] = new_value
                changed = True
        if not changed:
            return False
        self.write_text(user_id, self.format_profile(merged))
        return True


def _extract_name(clause: str) -> str | None:
    folded = _fold(clause)
    if _has_any(folded, _NOISE_OR_NEGATION_MARKERS):
        return None
    if any(w in folded for w in ("corgi", "thú cưng", "con chó", "con mèo", "bé ", "phi hành gia")):
        # Avoid confusing a pet's name or unrelated noun with the user's name.
        if not re.search(r"\b(?:mình|tôi|em)\s+tên\b|\btên\s+(?:của\s+)?(?:mình|tôi|em)\b", folded):
            return None

    patterns = (
        r"\b(?:mình|tôi|em|anh|chị)\s+(?:tên\s+là|tên|gọi\s+là)\s+([^,.;!?()]+)",
        r"\btên\s+(?:của\s+)?(?:mình|tôi|em)\s*(?:là|:)\s*([^,.;!?()]+)",
        r"(?:^|[:\-]\s*)tên\s+([A-ZÀ-Ỹ][^\s,.;!?]*(?:\s+[A-ZÀ-Ỹ][^\s,.;!?]*){0,3})",
    )
    for pattern in patterns:
        flags = 0 if "A-Z" in pattern else re.IGNORECASE
        match = re.search(pattern, clause, flags)
        if not match:
            continue
        candidate = match.group(1)
        candidate = re.split(
            r"\s+(?:và|ở|hiện|đang|làm|thích|muốn|nhé|nha|ạ)\b",
            candidate,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        candidate = _clean_value(candidate)
        if not candidate or len(candidate.split()) > 5:
            continue
        if _fold(candidate) in {"gì", "nào", "là", "của", "ai", "bạn", "mình", "tôi"}:
            continue
        return candidate
    return None


def _extract_location(clause: str) -> str | None:
    folded = _fold(clause)

    # Handle explicit update transitions first, e.g. "cập nhật từ Huế sang Đà Nẵng"
    transition = re.search(
        r"(?:nơi ở|chuyển|cập nhật|đổi|dọn)[^,.;!?]*?\btừ\s+(.+?)\s+(?:sang|về|đến|tới|thành)\s+(.+)",
        clause,
        re.IGNORECASE,
    )
    if transition and not _has_any(folded, ("giống case", "câu đùa", "đi họp", "đừng lấy")):
        target_part = transition.group(2)
        known = find_known_locations(target_part)
        if known:
            return known[0][0]
        fallback = re.match(r"([A-ZÀ-Ỹ][^\s,.;!?]*(?:\s+[A-ZÀ-Ỹ][^\s,.;!?]*){0,3})", target_part.strip())
        if fallback:
            return _clean_value(fallback.group(1))

    if _has_any(folded, _NOISE_OR_NEGATION_MARKERS) or _has_any(folded, _TEMP_LOCATION_MARKERS):
        return None
    if not _has_any(folded, _LOCATION_CUES):
        return None

    known = find_known_locations(clause)
    if known:
        # Pick the location closest to a positive location cue (or last known in the positive clause).
        return known[-1][0]

    # Fallback for cities/places not in KNOWN_LOCATIONS (require explicit residence preposition
    # so job switches like "chuyển sang AI researcher" are never misclassified as locations).
    fallback = re.search(
        r"(?:đang\s+sống\s+ở|sống\s+ở|sống\s+tại|hiện\s+(?:đang\s+)?ở|đang\s+ở|chuyển\s+(?:sang|về|đến|tới)\s+(?:sống\s+)?(?:ở|tại)|nơi\s+ở\s+(?:hiện\s+tại\s+)?(?:là|:)\s*)\s*([A-ZÀ-Ỹ][^\s,.;!?]*(?:\s+[A-ZÀ-Ỹ][^\s,.;!?]*){0,3})",
        clause,
    )
    if fallback:
        candidate = _clean_value(fallback.group(1))
        if candidate and _fold(candidate) not in {"đó", "đây", "đâu", "quán"}:
            return candidate
    return None


def _extract_profession(clause: str) -> str | None:
    folded = _fold(clause)
    if _has_any(folded, _NOISE_OR_NEGATION_MARKERS):
        return None

    patterns = (
        r"\bnghề(?:\s+nghiệp)?(?:\s+(?:của\s+)?(?:mình|tôi|em)|\s+hiện\s+tại|\s+mới){0,2}\s*(?:thì\s+)?(?:vẫn\s+|hiện\s+tại\s+)?(?:là|:)\s*([^,.;!?]+)",
        r"(?:^|[:\-]\s*)nghề\s+([A-Za-zÀ-ỹ][^\s,.;!?]*(?:\s+[A-Za-zÀ-ỹ][^\s,.;!?]*){0,4})",
        r"\b(?:mình|tôi|em|vẫn|đang|hiện\s+đang|giờ|hiện|và)\s+(?:đang\s+)?làm\s+([^,.;!?]+)",
        r"\b(?:giờ\s+)?chuyển\s+sang\s+(?:làm\s+)?([^,.;!?]+)",
    )
    for pattern in patterns:
        match = re.search(pattern, clause, re.IGNORECASE)
        if not match:
            continue
        candidate = match.group(1)
        candidate = re.split(
            r"\s+(?:cho\s+|tại\s+|ở\s+|với\s+|từ\s+xa|vì\s+|nên\s+|để\s+|vài\s+tháng|trong\s+)",
            candidate,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        candidate = _clean_value(candidate)
        if not candidate:
            continue
        cand_f = _fold(candidate)
        # Skip locations or generic non-profession phrases
        if find_known_locations(candidate):
            continue
        if any(cand_f == p or cand_f.startswith(p + " ") for p in _NON_PROFESSION_PREFIXES):
            continue
        if any(w in cand_f for w in ("sống ở", "ở ", "chuẩn bị", "benchmark", "hồ sơ", "người dùng")):
            continue
        if len(candidate.split()) > 6:
            continue
        return candidate
    return None


def _extract_response_style(sentence: str) -> str | None:
    folded = _fold(sentence)
    if _has_any(folded, ("thông tin cũ", "ví dụ cũ", "câu đùa", "đừng nói")):
        return None
    has_style_intent = any(
        cue in folded
        for cue in (
            "style trả lời",
            "kiểu trả lời",
            "cách giải thích",
            "cách trình bày",
            "trả lời ngắn",
            "trả lời thành",
            "trả lời theo",
            "câu trả lời ngắn",
            "câu trả lời gọn",
            "câu trả lời theo dạng",
            "giữ câu trả lời gọn",
            "3 bullet",
            "bullet ngắn",
            "đừng lan man",
        )
    )
    if not has_style_intent:
        return None
    if not _has_any(folded, _STYLE_KEYWORDS):
        return None

    # Strip leading negated clause such as "Mình không thích câu trả lời quá lan man, ..."
    cleaned_sentence = re.sub(
        r"[^,.;!?]*không\s+thích[^,.;!?]*[,;]\s*",
        "",
        sentence,
        flags=re.IGNORECASE,
    )

    match = re.search(
        r"(?:style\s+trả\s+lời(?:\s+mình\s+thích|\s+cũng\s+vẫn\s+giữ\s+nguyên)?\s*(?:là|:)?|hãy\s+trả\s+lời|trả\s+lời|câu\s+trả\s+lời(?:\s+theo\s+dạng)?|cách\s+giải\s+thích|cách\s+trình\s+bày)\s*([^.!?]+)",
        cleaned_sentence,
        re.IGNORECASE,
    )
    if not match:
        return None
    raw = match.group(1)
    raw = re.split(
        r"\s+(?:như\s+mình\s+từng|hơn\s+là\s+nói|khi\s+nói\s+về|vào\s+lúc|khi\s+có\s+thể|chứ\s+đừng\s+né)",
        raw,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    cleaned = _clean_value(raw)
    if not cleaned or not _has_any(_fold(cleaned), _STYLE_KEYWORDS):
        return None
    if len(cleaned) > 120:
        cleaned = _clip_text(cleaned, 120)
    return cleaned


def _extract_drink(clause: str) -> str | None:
    folded = _fold(clause)
    if _has_any(folded, _NOISE_OR_NEGATION_MARKERS):
        return None
    match = re.search(
        r"đồ\s+uống\s+yêu\s+thích(?:\s+của\s+mình)?\s*(?:vẫn\s+)?(?:là|:)\s*([^,.;!?]+)",
        clause,
        re.IGNORECASE,
    )
    if match:
        return _clean_value(match.group(1))

    match = re.search(
        r"\b(?:mình|tôi)\s+(?:vẫn\s+|thích\s+|hay\s+|thường\s+)?uống\s+((?:cà\s+phê|trà|matcha|nước\s+ép|sinh\s+tố|sữa)[^,.;!?]*)",
        clause,
        re.IGNORECASE,
    )
    if match:
        val = re.split(r"\s+(?:như\s+cũ|mỗi\s+ngày|buổi\s+|nhưng\s+)", match.group(1), maxsplit=1, flags=re.IGNORECASE)[0]
        return _clean_value(val)
    return None


def _extract_food(clause: str) -> str | None:
    folded = _fold(clause)
    if _has_any(folded, _NOISE_OR_NEGATION_MARKERS):
        return None
    match = re.search(
        r"(?:món\s+ăn\s+yêu\s+thích|món\s+ruột|món\s+khoái\s+khẩu)(?:\s+của\s+mình)?\s*(?:vẫn\s+)?(?:là|:)\s*([^,.;!?]+)",
        clause,
        re.IGNORECASE,
    )
    if match:
        return _clean_value(match.group(1))
    match = re.search(
        r"\băn\s+([^,.;!?]+?)\s+và\s+thấy\s+(?:đúng\s+là\s+)?món\s+(?:ruột|khoái\s+khẩu|yêu\s+thích)",
        clause,
        re.IGNORECASE,
    )
    if match:
        return _clean_value(match.group(1))
    return None


def _extract_pet(clause: str) -> str | None:
    folded = _fold(clause)
    if _has_any(folded, _NOISE_OR_NEGATION_MARKERS):
        return None
    patterns = (
        r"\b(?:mình|tôi|em)\s+(?:đang\s+)?nuôi\s+(?:một\s+)?([^,.;!?]+)",
        r"\bthú\s+cưng(?:\s+của\s+mình)?\s*(?:là|:)\s*([^,.;!?]+)",
        r"\b(?:nhớ\s+)(con\s+(?:corgi|chó|mèo|cún|thỏ|hamster)[^,.;!?]*)",
    )
    for pattern in patterns:
        match = re.search(pattern, clause, re.IGNORECASE)
        if not match:
            continue
        val = re.split(r"\s+(?:vì\s+|nên\s+|dạo\s+này|hôm\s+nay)", match.group(1), maxsplit=1, flags=re.IGNORECASE)[0]
        val = _clean_value(val)
        if val:
            return val
    return None


def _extract_interests(sentence: str) -> str | None:
    folded = _fold(sentence)
    if _has_any(folded, _NOISE_OR_NEGATION_MARKERS):
        return None
    if any(
        w in folded
        for w in (
            "style trả lời",
            "kiểu trả lời",
            "câu trả lời",
            "tin này",
            "kiểu khái quát",
            "cách mình thích",
            "markdown vì",
            "so sánh",
            "không thích",
        )
    ):
        return None

    patterns = (
        r"\b(?:mình|tôi)\s+(?:còn\s+|vẫn\s+|rất\s+)?thích\s+([^.!?]+)",
        r"\b(?:mình|tôi)\s+(?:đang\s+)?quan\s+tâm(?:\s+nhiều|\s+nhất)?\s+(?:đến|tới)\s+([^.!?]+)",
        r"\b(?:mình|tôi)\s+đang\s+(?:học\s+thêm|ôn\s+lại)\s+(?:về\s+)?([^.!?]+)",
    )
    for pattern in patterns:
        match = re.search(pattern, sentence, re.IGNORECASE)
        if not match:
            continue
        raw = re.split(
            r"\s+(?:và\s+cách\s+(?:giải\s+thích|trình\s+bày)|hơn\s+là|vì\s+|nên\s+|để\s+)",
            match.group(1),
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        cleaned = _clean_value(raw)
        if not cleaned or len(cleaned) > 120:
            continue
        if any(w in _fold(cleaned) for w in ("trả lời", "bullet", "cách giải thích")):
            continue
        return cleaned
    return None


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable profile facts.

    - Splits text into sentences and skips questions.
    - Evaluates clauses to handle corrections and filter noise (jokes, temporary meetings,
      negated old facts).
    - Returns only confident, stable facts as a `dict[str, str]`.
    """

    updates: dict[str, str] = {}
    for sentence in split_sentences(message):
        if _is_question_sentence(sentence):
            continue

        # Check full sentence for list-valued fields (style, interests) so comma lists stay intact
        style_full = _extract_response_style(sentence)
        if style_full:
            updates["response_style"] = (
                _merge_field_values(updates["response_style"], style_full)
                if "response_style" in updates
                else style_full
            )

        interests_full = _extract_interests(sentence)
        if interests_full:
            updates["interests"] = (
                _merge_field_values(updates["interests"], interests_full)
                if "interests" in updates
                else interests_full
            )

        clauses = [normalize_text(c) for c in _CLAUSE_SPLIT_RE.split(sentence) if normalize_text(c)]
        for clause in clauses:
            name = _extract_name(clause)
            if name:
                updates["name"] = name

            location = _extract_location(clause)
            if location:
                updates["location"] = location

            profession = _extract_profession(clause)
            if profession:
                updates["profession"] = profession

            drink = _extract_drink(clause)
            if drink:
                updates["favorite_drink"] = drink

            food = _extract_food(clause)
            if food:
                updates["favorite_food"] = food

            pet = _extract_pet(clause)
            if pet:
                updates["pet"] = pet

    return updates


def _parse_summary_block(summary: str) -> tuple[dict[str, str], list[str]]:
    """Parse pinned facts and bullet points from an existing compact summary."""
    facts: dict[str, str] = {}
    items: list[str] = []
    for raw_line in (summary or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(_SUMMARY_FACTS_PREFIX):
            body = line[len(_SUMMARY_FACTS_PREFIX):]
            for part in body.split(";"):
                if ":" in part:
                    k, v = part.split(":", 1)
                    k_clean, v_clean = k.strip(), _clean_value(v)
                    if k_clean and v_clean:
                        facts[k_clean] = v_clean
            continue
        if line.startswith("- "):
            line = line[2:].strip()
        if line:
            items.append(line)
    return facts, items


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact, bounded summary of older messages while preserving stable facts."""

    if not messages:
        return ""

    pinned_facts: dict[str, str] = {}
    gist_items: list[str] = []
    seen_keys: set[str] = set()

    def _add_gist(text: str) -> None:
        snippet = _clip_text(text, max_chars=110)
        if not snippet:
            return
        dedup_key = _fold(snippet[:48])
        if dedup_key in seen_keys:
            return
        seen_keys.add(dedup_key)
        gist_items.append(snippet)

    for msg in messages:
        role = str(msg.get("role", "user")).strip() or "user"
        content = normalize_text(str(msg.get("content", "")))
        if not content:
            continue

        if role == "summary":
            prev_facts, prev_items = _parse_summary_block(content)
            for k, v in prev_facts.items():
                if k in _MERGEABLE_FIELDS and k in pinned_facts:
                    pinned_facts[k] = _merge_field_values(pinned_facts[k], v)
                else:
                    pinned_facts[k] = v
            for item in prev_items:
                _add_gist(item)
            continue

        if role == "user":
            extracted = extract_profile_updates(content)
            for k, v in extracted.items():
                if k in _MERGEABLE_FIELDS and k in pinned_facts:
                    pinned_facts[k] = _merge_field_values(pinned_facts[k], v)
                else:
                    pinned_facts[k] = v

        first_sentence = split_sentences(content)[0] if split_sentences(content) else content
        _add_gist(f"{role}: {first_sentence}")

    lines: list[str] = []
    if pinned_facts:
        ordered = [k for k in PROFILE_FIELDS if k in pinned_facts] + [
            k for k in pinned_facts if k not in PROFILE_FIELDS
        ]
        fact_str = "; ".join(f"{k}: {pinned_facts[k]}" for k in ordered)
        lines.append(f"{_SUMMARY_FACTS_PREFIX}{fact_str}")

    limit = max(1, int(max_items))
    remaining_slots = max(0, limit - len(lines))
    if remaining_slots > 0 and gist_items:
        if len(gist_items) > remaining_slots:
            if remaining_slots == 1:
                selected = [gist_items[-1]]
            else:
                selected = [gist_items[0], *gist_items[-(remaining_slots - 1):]]
        else:
            selected = gist_items
        for item in selected:
            lines.append(f"- {item}")

    return "\n".join(lines)


@dataclass
class CompactMemoryManager:
    """Compact memory manager for long threads.

    - Keeps recent messages in full (up to `keep_messages` after compaction).
    - Compacts older messages into a bounded summary when context exceeds `threshold_tokens`.
    - Tracks compaction count independently per thread.
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def _context_tokens(self, entry: dict[str, object]) -> int:
        summary = str(entry["summary"])
        messages = entry["messages"]
        assert isinstance(messages, list)
        return estimate_tokens(summary) + sum(
            estimate_tokens(str(m.get("content", ""))) for m in messages
        )

    def append(self, thread_id: str, role: str, content: str) -> None:
        entry = self._ensure_thread(thread_id)
        messages = entry["messages"]
        assert isinstance(messages, list)
        messages.append({"role": role, "content": content})

        keep = max(0, int(self.keep_messages))
        if self._context_tokens(entry) > self.threshold_tokens and len(messages) > keep:
            if keep == 0:
                older = list(messages)
                recent: list[dict[str, str]] = []
            else:
                older = list(messages[:-keep])
                recent = list(messages[-keep:])

            if older:
                to_summarize: list[dict[str, str]] = []
                existing_summary = str(entry["summary"])
                if existing_summary.strip():
                    to_summarize.append({"role": "summary", "content": existing_summary})
                to_summarize.extend(older)
                entry["summary"] = summarize_messages(to_summarize)
                entry["messages"] = recent
                entry["compactions"] = int(entry["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        entry = self.state.get(thread_id)
        if entry is None:
            return {"messages": [], "summary": "", "compactions": 0}
        messages = entry["messages"]
        assert isinstance(messages, list)
        return {
            "messages": [dict(m) for m in messages],
            "summary": str(entry["summary"]),
            "compactions": int(entry["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        entry = self.state.get(thread_id)
        if entry is None:
            return 0
        return int(entry["compactions"])
