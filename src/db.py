import csv
import json
import re
import sqlite3
from pathlib import Path


PERSONA_MEMORY_SCHEMA = """
CREATE TABLE IF NOT EXISTS persona_memories (
    memory_id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    summary TEXT NOT NULL,
    source_ids_json TEXT NOT NULL
)
"""


SCHEMA = """
CREATE TABLE IF NOT EXISTS line_pairs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    context_before TEXT NOT NULL,
    reply TEXT NOT NULL,
    sensitivity TEXT DEFAULT 'private',
    source_id TEXT DEFAULT '',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS line_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_file TEXT DEFAULT '',
    source_id TEXT DEFAULT '',
    message_date TEXT DEFAULT '',
    message_time TEXT DEFAULT '',
    speaker TEXT NOT NULL,
    text TEXT NOT NULL,
    source_kind TEXT DEFAULT 'line_export',
    source_position TEXT DEFAULT '',
    target_account TEXT DEFAULT '',
    transcription_status TEXT DEFAULT 'verified',
    evidence_note TEXT DEFAULT '',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS persona_facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fact_key TEXT NOT NULL UNIQUE,
    fact_value TEXT NOT NULL,
    sensitivity TEXT DEFAULT 'private',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_line_pairs_source_id ON line_pairs(source_id);
CREATE INDEX IF NOT EXISTS idx_line_pairs_sensitivity ON line_pairs(sensitivity);
CREATE INDEX IF NOT EXISTS idx_line_messages_source_id ON line_messages(source_id);
CREATE INDEX IF NOT EXISTS idx_line_messages_speaker ON line_messages(speaker);
CREATE INDEX IF NOT EXISTS idx_line_messages_date_time ON line_messages(message_date, message_time);
CREATE INDEX IF NOT EXISTS idx_persona_facts_key ON persona_facts(fact_key);

CREATE VIRTUAL TABLE IF NOT EXISTS line_pairs_fts
USING fts5(
    context_before,
    reply,
    source_id UNINDEXED,
    content='line_pairs',
    content_rowid='id',
    tokenize='unicode61'
);

CREATE VIRTUAL TABLE IF NOT EXISTS line_pairs_fts_ja
USING fts5(
    search_terms,
    source_id UNINDEXED,
    tokenize='unicode61'
);

CREATE TABLE IF NOT EXISTS chat_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    participant_code TEXT DEFAULT '',
    condition_name TEXT DEFAULT '',
    user_message TEXT NOT NULL,
    assistant_message TEXT NOT NULL,
    prompt_snapshot TEXT NOT NULL,
    retrieved_source_ids TEXT DEFAULT '',
    generation_status TEXT NOT NULL DEFAULT 'success',
    model_id TEXT NOT NULL DEFAULT '',
    retrieval_scores_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TRIGGER IF NOT EXISTS line_pairs_ai AFTER INSERT ON line_pairs BEGIN
    INSERT INTO line_pairs_fts(
        rowid, context_before, reply, source_id
    )
    VALUES (
        new.id, new.context_before, new.reply, new.source_id
    );
END;

CREATE TRIGGER IF NOT EXISTS line_pairs_ad AFTER DELETE ON line_pairs BEGIN
    INSERT INTO line_pairs_fts(line_pairs_fts, rowid, context_before, reply, source_id)
    VALUES('delete', old.id, old.context_before, old.reply, old.source_id);
END;

CREATE TRIGGER IF NOT EXISTS line_pairs_au AFTER UPDATE ON line_pairs BEGIN
    INSERT INTO line_pairs_fts(line_pairs_fts, rowid, context_before, reply, source_id)
    VALUES('delete', old.id, old.context_before, old.reply, old.source_id);
    INSERT INTO line_pairs_fts(
        rowid, context_before, reply, source_id
    )
    VALUES (
        new.id, new.context_before, new.reply, new.source_id
    );
END;
"""


def make_search_terms(*values: str) -> str:
    joined = " ".join(value or "" for value in values)
    text = re.sub(r"\s+", "", joined)
    grams = [
        text[index : index + 2]
        for index in range(max(0, len(text) - 1))
        if text[index : index + 2].strip()
    ]
    japanese_word_pattern = r"[\w\u3041-\u3096\u30a1-\u30f6\u4e00-\u9fff\u30fc]+"
    words = re.findall(japanese_word_pattern, joined)
    return " ".join(words + grams)


def connect(db_path: str | Path) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 30000")
    return conn


def initialize(conn: sqlite3.Connection, *, rebuild_search_index: bool = True) -> None:
    conn.executescript(SCHEMA)
    conn.execute(PERSONA_MEMORY_SCHEMA)
    message_columns = {
        row[1] for row in conn.execute("PRAGMA table_info(line_messages)")
    }
    for column, declaration in (
        ("source_kind", "TEXT DEFAULT 'line_export'"),
        ("source_position", "TEXT DEFAULT ''"),
        ("target_account", "TEXT DEFAULT ''"),
        ("transcription_status", "TEXT DEFAULT 'verified'"),
        ("evidence_note", "TEXT DEFAULT ''"),
    ):
        if column not in message_columns:
            conn.execute(f"ALTER TABLE line_messages ADD COLUMN {column} {declaration}")
    chat_log_columns = {
        row[1] for row in conn.execute("PRAGMA table_info(chat_logs)")
    }
    if "generation_status" not in chat_log_columns:
        conn.execute(
            "ALTER TABLE chat_logs ADD COLUMN generation_status TEXT NOT NULL DEFAULT 'success'"
        )
        conn.execute(
            """UPDATE chat_logs SET generation_status = 'error'
               WHERE assistant_message LIKE 'API呼び出しに失敗しました%'"""
        )
        conn.execute(
            """UPDATE chat_logs SET generation_status = 'not_generated'
               WHERE assistant_message LIKE 'GROQ_API_KEY が未設定%'"""
        )
    if "model_id" not in chat_log_columns:
        conn.execute(
            "ALTER TABLE chat_logs ADD COLUMN model_id TEXT NOT NULL DEFAULT ''"
        )
    if "retrieval_scores_json" not in chat_log_columns:
        conn.execute("ALTER TABLE chat_logs ADD COLUMN retrieval_scores_json TEXT NOT NULL DEFAULT '[]'")
    if rebuild_search_index:
        sync_japanese_fts(conn)
    conn.commit()


def sync_japanese_fts(conn: sqlite3.Connection) -> None:
    rows = conn.execute(
        """
        SELECT
            id, context_before, reply, source_id
        FROM line_pairs
        """
    ).fetchall()
    conn.execute("DELETE FROM line_pairs_fts_ja")
    conn.executemany(
        """
        INSERT INTO line_pairs_fts_ja(rowid, search_terms, source_id)
        VALUES (?, ?, ?)
        """,
        [
            (
                row["id"],
                make_search_terms(
                    row["context_before"],
                    row["reply"],
                ),
                row["source_id"],
            )
            for row in rows
        ],
    )


def get_persona_facts(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT fact_key, fact_value, sensitivity
        FROM persona_facts
        WHERE sensitivity != 'do_not_use'
        ORDER BY fact_key
        """
    ).fetchall()


def upsert_persona_fact(
    conn: sqlite3.Connection,
    fact_key: str,
    fact_value: str,
    sensitivity: str = "private",
) -> None:
    conn.execute(
        """
        INSERT INTO persona_facts (fact_key, fact_value, sensitivity)
        VALUES (?, ?, ?)
        ON CONFLICT(fact_key) DO UPDATE SET
            fact_value = excluded.fact_value,
            sensitivity = excluded.sensitivity
        """,
        (fact_key, fact_value, sensitivity),
    )
    conn.commit()
