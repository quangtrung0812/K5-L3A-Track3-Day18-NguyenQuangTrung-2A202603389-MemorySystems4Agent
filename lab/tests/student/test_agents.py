from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config
from memory_store import UserProfileStore


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path) -> LabConfig:
    """Build an isolated offline LabConfig backed by tmp_path with a low compact threshold."""

    base = load_config()
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        base,
        state_dir=state_dir,
        compact_threshold_tokens=120,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` supports create, read, edit-once, size tracking, isolation, and path safety."""

    store = UserProfileStore(tmp_path / "profiles")

    # Missing user starts empty with 0 bytes
    assert store.read_text("alice") == ""
    assert store.file_size("alice") == 0

    # Write & read back
    written_path = store.write_text("alice", "# User Profile\n- Thành phố: Đà Nẵng, Đà Nẵng\n")
    assert written_path == store.path_for("alice")
    assert written_path.exists()
    assert store.file_size("alice") == len(written_path.read_bytes())

    # Edit replaces exactly one occurrence; missing search string returns False
    assert store.edit_text("alice", "Đà Nẵng", "Huế") is True
    content = store.read_text("alice")
    assert "Huế, Đà Nẵng" in content
    assert store.edit_text("alice", "chuỗi không tồn tại", "X") is False

    # Separate user does not overwrite alice
    store.write_text("bob", "# User Profile\n- Thành phố: Cần Thơ\n")
    assert "Cần Thơ" in store.read_text("bob")
    assert "Cần Thơ" not in store.read_text("alice")

    # Path traversal is rejected or strictly contained inside root_dir
    for unsafe_id in ("../escape", "..\\escape", "C:/escape"):
        with pytest.raises(ValueError):
            store.path_for(unsafe_id)


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction, preserve recent messages and earlier facts, and isolate threads."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("student_u", "long_thread", "Mình tên là Minh Thư. Mình đang ở Quy Nhơn.")
    for i in range(12):
        long_turn = (f"Bối cảnh hệ thống phân tán và đo lường bộ nhớ lượt {i}. " * 8).strip()
        agent.reply("student_u", "long_thread", long_turn)

    assert agent.compaction_count("long_thread") >= 2

    scoped = "student_u::long_thread"
    ctx = agent.compact_memory.context(scoped)
    assert isinstance(ctx["summary"], str) and ctx["summary"].strip()
    assert "minh thư" in _norm(ctx["summary"])
    assert len(ctx["messages"]) <= cfg.compact_keep_messages

    # Independent short thread does not share compaction state
    agent.reply("student_u", "short_thread", "Xin chào.")
    assert agent.compaction_count("short_thread") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify Advanced recalls across fresh threads and instance restarts while Baseline forgets."""

    cfg_base = make_config(tmp_path / "base")
    cfg_adv = make_config(tmp_path / "adv")

    base = BaselineAgent(cfg_base, force_offline=True)
    adv = AdvancedAgent(cfg_adv, force_offline=True)

    intro = "Mình tên là Thảo Vy. Mình đang sống ở Cần Thơ và làm data analyst."
    base.reply("vy", "session_1", intro)
    adv.reply("vy", "session_1", intro)

    # Same thread: Baseline can still recall within-session
    base_same = _norm(base.reply("vy", "session_1", "Mình tên gì và ở đâu?")["response"])
    assert "thảo vy" in base_same and "cần thơ" in base_same

    # Fresh thread: Baseline must forget and create no persistent User.md
    base_fresh = _norm(base.reply("vy", "session_2", "Mình tên gì và ở đâu?")["response"])
    assert "thảo vy" not in base_fresh and "cần thơ" not in base_fresh
    assert base.memory_file_size("vy") == 0
    assert not list(cfg_base.state_dir.rglob("User.md"))

    # Fresh instance + fresh thread: Advanced recalls from persisted User.md
    assert adv.memory_file_size("vy") > 0
    adv_restarted = AdvancedAgent(cfg_adv, force_offline=True)
    adv_fresh = _norm(
        adv_restarted.reply("vy", "session_2", "Mình tên gì, đang ở đâu và làm nghề gì?")["response"]
    )
    assert "thảo vy" in adv_fresh and "cần thơ" in adv_fresh and "data analyst" in adv_fresh


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare cumulative prompt tokens of Baseline vs Advanced on the same long thread."""

    cfg_base = make_config(tmp_path / "base")
    cfg_adv = make_config(tmp_path / "adv")

    base = BaselineAgent(cfg_base, force_offline=True)
    adv = AdvancedAgent(cfg_adv, force_offline=True)

    for idx in range(24):
        turn = (f"Phân tích kiến trúc bộ nhớ agent và chi phí ngữ cảnh vòng {idx}. " * 8).strip()
        base.reply("bench_user", "stress_thread", turn)
        adv.reply("bench_user", "stress_thread", turn)

    assert adv.compaction_count("stress_thread") > 0
    assert base.compaction_count("stress_thread") == 0
    assert 0 < adv.prompt_token_usage("stress_thread") < base.prompt_token_usage("stress_thread")


def test_out_of_dataset_correction_and_noise_filtering(tmp_path: Path) -> None:
    """Out-of-dataset check: corrections overwrite old facts; jokes, trips, and questions do not pollute User.md."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("vy", "t1", "Mình tên là Thảo Vy. Mình đang sống ở Cần Thơ. Mình làm data analyst.")
    agent.reply("vy", "t1", "Mình không còn ở Cần Thơ, giờ mình chuyển sang sống ở Quy Nhơn.")
    agent.reply("vy", "t1", "Mình không còn làm data analyst nữa, giờ chuyển sang AI researcher.")
    agent.reply("vy", "t1", "Singapore chỉ là nơi đi công tác, mình không sống ở đó.")
    agent.reply("vy", "t1", "CEO chỉ là câu đùa với bạn bè, nghề của mình vẫn là AI researcher.")
    agent.reply("vy", "t2", "Mình còn sống ở Cần Thơ phải không?")

    profile_text = _norm(agent.profile_store.read_text("vy"))
    assert "quy nhơn" in profile_text and "ai researcher" in profile_text
    assert "cần thơ" not in profile_text
    assert "data analyst" not in profile_text
    assert "singapore" not in profile_text
    assert "ceo" not in profile_text

    restarted = AdvancedAgent(cfg, force_offline=True)
    ans = _norm(restarted.reply("vy", "t3", "Hiện tại mình đang ở đâu và làm nghề gì?")["response"])
    assert "quy nhơn" in ans and "ai researcher" in ans
    assert "cần thơ" not in ans and "singapore" not in ans and "data analyst" not in ans and "ceo" not in ans


def test_out_of_dataset_multi_user_shared_thread_isolation(tmp_path: Path) -> None:
    """Out-of-dataset check: two users sharing the same thread_id (or case-variant IDs) stay isolated."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("UserX", "shared", "Mình tên là Hoàng Nam. Mình đang sống ở Hải Phòng.")
    agent.reply("userx", "shared", "Mình tên là Thu Hà. Mình đang sống ở Vũng Tàu.")

    assert agent.profile_store.path_for("UserX") != agent.profile_store.path_for("userx")

    ans_upper = _norm(agent.reply("UserX", "fresh", "Mình tên gì và ở đâu?")["response"])
    ans_lower = _norm(agent.reply("userx", "fresh", "Mình tên gì và ở đâu?")["response"])

    assert "hoàng nam" in ans_upper and "hải phòng" in ans_upper
    assert "thu hà" not in ans_upper and "vũng tàu" not in ans_upper
    assert "thu hà" in ans_lower and "vũng tàu" in ans_lower
    assert "hoàng nam" not in ans_lower and "hải phòng" not in ans_lower
