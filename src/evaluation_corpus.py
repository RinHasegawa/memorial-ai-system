"""Shared examples for the three formative-evaluation conditions."""

from collections import defaultdict, deque
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
import re
import sqlite3

from src.db import initialize, sync_japanese_fts
from src.retrieval import search_examples


SKIP_TEXTS = {
    "\u260e Missed call",
    "\u260e No answer",
    "[\u30b9\u30bf\u30f3\u30d7]",
    "[\u5199\u771f]",
    "[\u52d5\u753b]",
    "[\u97f3\u58f0\u30e1\u30c3\u30bb\u30fc\u30b8]",
    "[\u30d5\u30a1\u30a4\u30eb]",
    "[\u9023\u7d61\u5148]",
    "[\u4f4d\u7f6e\u60c5\u5831]",
}


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


ROUND2_PREFIX = "round2-approved-v1"
ROUND2_SOURCES = ("chat-a", "chat-b")
REVIEW_FIELDS = ("source", "session", "seq", "speaker", "text", "status", "approved", "break_before", "evidence")
DEFAULT_CONTEXT_WINDOW = 5
DEFAULT_TOP_K = 5
DEFAULT_LINE_SOURCE_PREFIX = "sample"
PAIR_FIELDS = ("source_id", "context_before", "reply", "sensitivity")
PROVENANCE_FIELDS = ("reply_message_id", "context_message_ids")
EXAMPLE_FIELDS = PAIR_FIELDS + PROVENANCE_FIELDS
ELIGIBLE_SENSITIVITIES = ("sample", "private")


class EvaluationCorpusError(ValueError):
    """A safe-to-display error in the evaluation corpus or its setup."""


def encode_json(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


@dataclass
class EvaluationCorpus:
    source_prefix: str
    context_window: int
    examples: list[dict]

    @property
    def digest(self) -> str:
        values = [[row[field] for field in EXAMPLE_FIELDS] for row in self.examples]
        return hashlib.sha256(encode_json([self.source_prefix, self.context_window, values])).hexdigest()


def load_evaluation_corpus(
    conn: sqlite3.Connection, source_prefix: str, context_window: int,
) -> EvaluationCorpus:
    if source_prefix != ROUND2_PREFIX:
        return _line_corpus(conn, source_prefix, context_window)
    try:
        corpus, rows_digest = _round2_corpus(conn, context_window)
        seals = conn.execute("SELECT corpus_digest, rows_digest FROM round2_seal").fetchall()
        if len(seals) != 1 or tuple(seals[0]) != (corpus.digest, rows_digest):
            raise EvaluationCorpusError("第2巡の承認済み資料または設定が変わりました。")
        return corpus
    except (sqlite3.Error, TypeError, AttributeError) as exc:
        raise EvaluationCorpusError("第2巡の承認済み資料を検証できません。") from exc


def _line_corpus(conn, source_prefix, context_window):
    """Rebuild each eligible reply's context from its own LINE export, in source order."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", source_prefix) or context_window < 1:
        raise EvaluationCorpusError("LINEの出典接頭辞と文脈件数を確認してください。")
    message_pattern = re.compile(re.escape(source_prefix) + r"-msg-(\d+)")
    pair_pattern = re.compile(re.escape(source_prefix) + r"-(\d+)")
    pair_by_position = {}
    for row in conn.execute(
        "SELECT * FROM line_pairs WHERE source_id GLOB ?", (f"{source_prefix}-[0-9]*",),
    ):
        match = pair_pattern.fullmatch(row["source_id"])
        if not match:
            continue
        position = int(match[1])
        if position in pair_by_position:
            raise EvaluationCorpusError("評価対象の会話例に出典IDの重複があります。")
        pair_by_position[position] = row

    sessions = defaultdict(list)
    positions = set()
    target_by_session = defaultdict(set)
    for message in conn.execute(
        """SELECT source_file, source_id, speaker, text, transcription_status FROM line_messages
           WHERE source_kind = 'line_export' AND source_id GLOB ?""",
        (f"{source_prefix}-msg-[0-9]*",),
    ):
        match = message_pattern.fullmatch(message["source_id"])
        if not match:
            continue
        position = int(match[1])
        session = message["source_file"]
        if position in positions or not session:
            raise EvaluationCorpusError("LINE発話の出典が重複しているか、会話の境界を確認できません。")
        positions.add(position)
        sessions[session].append((position, message))
        pair = pair_by_position.get(position)
        if pair is not None:
            if message["speaker"]:
                target_by_session[session].add(message["speaker"])
            if pair["sensitivity"] in ELIGIBLE_SENSITIVITIES and (
                not message["speaker"] or message["transcription_status"] != "verified"
                or clean_text(message["text"]) != clean_text(pair["reply"])
            ):
                raise EvaluationCorpusError("対象の返信とLINE発話の対応を確認できません。")

    if not pair_by_position or pair_by_position.keys() - positions:
        raise EvaluationCorpusError("評価対象のLINE返信と元の発話を対応付けられません。")

    examples = []
    for session, messages in sessions.items():
        participants = {message["speaker"] for _, message in messages if message["speaker"]}
        if len(participants) > 2 or len(target_by_session[session]) > 1:
            raise EvaluationCorpusError("LINEの会話ごとに対象話者と会話相手を確認してください。")
        context = deque(maxlen=context_window)
        for position, message in sorted(messages):
            pair = pair_by_position.get(position)
            if pair is not None and pair["sensitivity"] not in ELIGIBLE_SENSITIVITIES:
                continue
            text = clean_text(message["text"])
            if (
                not message["speaker"] or not text or text in SKIP_TEXTS
                or message["transcription_status"] != "verified"
            ):
                continue
            if pair is not None and context:
                example = {field: pair[field] for field in PAIR_FIELDS}
                example.update(
                    context_before="\n".join(line for _, line in context),
                    reply=text,
                    reply_message_id=message["source_id"],
                    context_message_ids=encode_json([source_id for source_id, _ in context]).decode(),
                )
                examples.append(example)
            context.append((message["source_id"], f"{message['speaker']}: {text}"))

    if not examples:
        raise EvaluationCorpusError("評価に使えるLINE会話例がありません。")
    examples.sort(key=lambda row: row["source_id"])
    return EvaluationCorpus(source_prefix, context_window, examples)


def keyword_examples(corpus: EvaluationCorpus, query: str, limit: int) -> list[dict]:
    """Use the existing FTS and fallback behavior on the common evaluation examples."""
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.row_factory = sqlite3.Row
        initialize(conn, rebuild_search_index=False)
        conn.executemany(
            "INSERT INTO line_pairs (" + ", ".join(PAIR_FIELDS) + ") VALUES ("
            + ", ".join("?" for _ in PAIR_FIELDS) + ")",
            [tuple(row[field] for field in PAIR_FIELDS) for row in corpus.examples],
        )
        sync_japanese_fts(conn)
        ranked = search_examples(conn, query, limit=limit)
    by_source_id = {row["source_id"]: row for row in corpus.examples}
    return [by_source_id[row["source_id"]] for row in ranked]


def validate_review(rows):
    last_seq = {}
    for number, row in enumerate(rows, 2):
        error = EvaluationCorpusError(f"承認済みCSVのレコード{number}を確認してください。")
        if len(row) != len(REVIEW_FIELDS) or any(not isinstance(v, str) or "\x00" in v for v in row):
            raise error
        source, session, seq, speaker, text, status, approved, boundary, evidence = row
        if (
            source not in ROUND2_SOURCES or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", session)
            or not re.fullmatch(r"[1-9][0-9]{0,11}", seq)
            or int(seq) <= last_seq.get((source, session), 0)
            or speaker not in ("target", "other") or not clean_text(text) or clean_text(text) in SKIP_TEXTS
            or status != "verified" or approved != "yes" or boundary not in ("0", "1")
            or not evidence.strip() or len(evidence.splitlines()) != 1
        ):
            raise error
        last_seq[source, session] = int(seq)
    if {source for source, _ in last_seq} != set(ROUND2_SOURCES):
        raise EvaluationCorpusError("追加2資料の両方に承認済み発話が必要です。")


def _round2_corpus(conn, window):
    # Do not extend line_pairs. The fixed persona's evidence lookup must not change.
    rows = [tuple(row) for row in conn.execute(
        "SELECT " + ", ".join(REVIEW_FIELDS) + " FROM round2_messages ORDER BY rowid"
    )]
    validate_review(rows)
    examples = _line_corpus(conn, DEFAULT_LINE_SOURCE_PREFIX, window).examples
    found = set()
    context = deque(maxlen=window)
    expected = None
    for source, session, seq, speaker, text, _, _, boundary, _ in rows:
        if boundary == "1" or (source, session, int(seq)) != expected:
            context.clear()
        expected = (source, session, int(seq) + 1)
        stem = f"r2-{source}-{session}"
        msg_id = f"{stem}-msg-{int(seq):012d}"
        text = clean_text(text)
        if speaker == "target" and any(role == "other" for _, role, _ in context):
            examples.append(dict(
                source_id=f"{stem}-{int(seq):012d}", sensitivity="private", reply=text,
                context_before="\n".join(f"{role}: {line}" for _, role, line in context),
                reply_message_id=msg_id,
                context_message_ids=encode_json([key for key, _, _ in context]).decode(),
            ))
            found.add(source)
        context.append((msg_id, speaker, text))
    if found != set(ROUND2_SOURCES):
        raise EvaluationCorpusError("追加2資料の両方で、連続した相手発話と本人返信が必要です。")
    examples.sort(key=lambda row: row["source_id"])
    corpus = EvaluationCorpus(ROUND2_PREFIX, window, examples)
    return corpus, hashlib.sha256(encode_json(rows)).hexdigest()


def stage_review(conn, rows, window):
    """Call on a private backup only, never the source database."""
    validate_review(rows)
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("CREATE TABLE round2_messages (" + ", ".join(f + " TEXT NOT NULL" for f in REVIEW_FIELDS) + ")")
        conn.executemany("INSERT INTO round2_messages VALUES (?,?,?,?,?,?,?,?,?)", rows)
        corpus, digest = _round2_corpus(conn, window)
        conn.execute("CREATE TABLE round2_seal (corpus_digest TEXT, rows_digest TEXT)")
        conn.execute("INSERT INTO round2_seal VALUES (?,?)", (corpus.digest, digest))
    return corpus
