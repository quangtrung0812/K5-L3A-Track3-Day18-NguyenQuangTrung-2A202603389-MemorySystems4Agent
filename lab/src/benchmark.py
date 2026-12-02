from __future__ import annotations

import json
import sys
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config

HEADERS = [
    "Agent",
    "Agent tokens only",
    "Prompt tokens processed",
    "Cross-session recall",
    "Response quality",
    "Memory growth (bytes)",
    "Compactions",
]


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list of conversations in {path}")
    return data


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0.0 / 0.5 / 1.0 depending on how many expected facts appear in answer.

    - Normalizes Unicode NFC and casefolds both answer and expected strings.
    - Empty `expected` returns 0.0.
    - All expected items matched -> 1.0; partial match -> 0.5; none -> 0.0.
    """

    if not expected:
        return 0.0
    norm_answer = _normalize(answer)
    hits = sum(1 for item in expected if item and _normalize(item) in norm_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Offline heuristic response quality score on [0.0, 5.0].

    Formula:
    - Empty/whitespace answer -> 0.0
    - Fact coverage: 3.5 * (matched_expected / len(expected)) if expected else 0.0
    - Complete recall bonus: +0.5 if all expected items match
    - Conciseness & clarity: +1.0 if 10 <= len(answer) <= 400 else +0.5
    """

    cleaned = unicodedata.normalize("NFC", answer or "").strip()
    if not cleaned:
        return 0.0

    norm_answer = cleaned.casefold()
    if expected:
        hits = sum(1 for item in expected if item and _normalize(item) in norm_answer)
        coverage = hits / len(expected)
        complete_bonus = 0.5 if hits == len(expected) else 0.0
    else:
        coverage = 0.0
        complete_bonus = 0.0

    clarity = 1.0 if 10 <= len(cleaned) <= 400 else 0.5
    score = 3.5 * coverage + complete_bonus + clarity
    return round(min(5.0, max(0.0, score)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over a suite of conversations using the unified protocol.

    - Feeds each conversation's turns into its own training thread.
    - Immediately asks that conversation's recall questions, each in a fresh recall thread.
    - Counts agent tokens, prompt tokens, and compactions across ALL training and recall threads.
    - Measures total memory file growth across all users in the suite.
    """

    _ = config
    users = sorted({str(conv["user_id"]) for conv in conversations})
    memory_before = sum(agent.memory_file_size(user_id) for user_id in users)

    all_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = str(conv["user_id"])
        conv_id = str(conv.get("id", f"conv-{conv_idx}"))
        train_thread = f"{conv_id}::train::{conv_idx}"
        all_threads.append(train_thread)

        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, str(turn))

        for q_idx, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_id}::recall::{conv_idx}::{q_idx}"
            all_threads.append(recall_thread)
            question = str(item["question"])
            expected = [str(e) for e in item.get("expected_contains", [])]
            result = agent.reply(user_id, recall_thread, question)
            answer = str(result.get("response", "")) if isinstance(result, dict) else str(result)
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    memory_after = sum(agent.memory_file_size(user_id) for user_id in users)

    total_agent_tokens = sum(agent.token_usage(tid) for tid in all_threads)
    total_prompt_tokens = sum(agent.prompt_token_usage(tid) for tid in all_threads)
    total_compactions = sum(agent.compaction_count(tid) for tid in all_threads)
    avg_recall = (sum(recall_scores) / len(recall_scores)) if recall_scores else 0.0
    avg_quality = (sum(quality_scores) / len(quality_scores)) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=int(total_agent_tokens),
        prompt_tokens_processed=int(total_prompt_tokens),
        recall_score=round(avg_recall, 4),
        response_quality=round(avg_quality, 2),
        memory_growth_bytes=int(memory_after - memory_before),
        compactions=int(total_compactions),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a GitHub-flavored Markdown table."""

    table_data = [
        [
            row.agent_name,
            f"{row.agent_tokens_only}",
            f"{row.prompt_tokens_processed}",
            f"{row.recall_score:.2f}",
            f"{row.response_quality:.2f}",
            f"{row.memory_growth_bytes}",
            f"{row.compactions}",
        ]
        for row in rows
    ]
    try:
        from tabulate import tabulate

        return tabulate(table_data, headers=HEADERS, tablefmt="github")
    except ImportError:
        widths = [
            max(len(HEADERS[i]), *(len(r[i]) for r in table_data)) if table_data else len(HEADERS[i])
            for i in range(len(HEADERS))
        ]
        header_line = "| " + " | ".join(HEADERS[i].ljust(widths[i]) for i in range(len(HEADERS))) + " |"
        sep_line = "| " + " | ".join("-" * widths[i] for i in range(len(HEADERS))) + " |"
        body_lines = [
            "| " + " | ".join(r[i].ljust(widths[i]) for i in range(len(HEADERS))) + " |"
            for r in table_data
        ]
        return "\n".join([header_line, sep_line, *body_lines])


def _run_suite(title: str, dataset_path: Path, base_config: LabConfig) -> str:
    conversations = load_conversations(dataset_path)
    total_turns = sum(len(c.get("turns", [])) for c in conversations)
    total_recalls = sum(len(c.get("recall_questions", [])) for c in conversations)

    with tempfile.TemporaryDirectory(prefix="memory_lab_bench_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        baseline_cfg = replace(base_config, state_dir=tmp_root / "baseline")
        advanced_cfg = replace(base_config, state_dir=tmp_root / "advanced")

        baseline_agent = BaselineAgent(baseline_cfg, force_offline=True)
        advanced_agent = AdvancedAgent(advanced_cfg, force_offline=True)

        rows = [
            run_agent_benchmark("Baseline", baseline_agent, conversations, baseline_cfg),
            run_agent_benchmark("Advanced", advanced_agent, conversations, advanced_cfg),
        ]

    header = (
        f"## {title}\n"
        f"Dataset: {dataset_path.name} "
        f"({len(conversations)} conversations, {total_turns} turns, {total_recalls} recall questions)"
    )
    return f"{header}\n\n{format_rows(rows)}"


def main() -> None:
    """Run Standard and Long-Context Stress benchmark suites with isolated clean state."""

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    standard_section = _run_suite(
        "Standard Benchmark",
        root / "lab/raw-data/conversations.json",
        config,
    )
    stress_section = _run_suite(
        "Long-Context Stress Benchmark",
        root / "lab/raw-data/advanced_long_context.json",
        config,
    )

    print(standard_section)
    print()
    print(stress_section)


if __name__ == "__main__":
    main()
