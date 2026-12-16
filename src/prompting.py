"""Compose only the user-role message for final generation."""

import sqlite3
from collections.abc import Sequence


def _format_facts(facts: Sequence[sqlite3.Row]) -> str:
    if not facts:
        return "基本情報はまだ登録されていません。"
    return "\n".join(f"- {row['fact_key']}: {row['fact_value']}" for row in facts)


def build_user_role(user_message: str, facts: Sequence[sqlite3.Row], references: str) -> str:
    return (
        f"基本情報:\n{_format_facts(facts)}\n\n"
        f"参考情報:\n{references}\n\n"
        f"ユーザーの今回の発話:\n{user_message}"
    )


def build_prompt(
    user_message: str,
    examples: Sequence[sqlite3.Row | dict],
    facts: Sequence[sqlite3.Row] | None = None,
) -> str:
    references = "\n\n".join(
        f"文脈: {row['context_before']}\n返信例: {row['reply']}"
        for row in examples
    )
    return build_user_role(user_message, facts or (), references)


def build_prepared_prompt(
    user_message: str,
    facts: Sequence[sqlite3.Row],
    instructions: str,
    *,
    memory_summary: str | None = None,
    memory_unconfirmed: bool = False,
) -> str:
    references = f"事前作成Persona:\n{instructions}"
    if memory_summary is not None:
        references += f"\n\n確認済みの記憶資料:\n{memory_summary}"
    elif memory_unconfirmed:
        references += "\n\n今回の記憶は確認できていません。"
    return build_user_role(user_message, facts, references)
