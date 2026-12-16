import re
import sqlite3

from src.db import make_search_terms


JAPANESE_RE = re.compile(r"[\u3041-\u3096\u30a1-\u30f6\u4e00-\u9fff]")
TOKEN_RE = re.compile(r"[\w\u3041-\u3096\u30a1-\u30f6\u4e00-\u9fff\u30fc]+")


def _fts_query(text: str) -> str:
    tokens = TOKEN_RE.findall(text)
    quoted = [f'"{token}"' for token in tokens[:12]]
    return " OR ".join(quoted) if quoted else f'"{text}"'


def _like_search(
    conn: sqlite3.Connection,
    query: str,
    limit: int,
    include_sensitive: bool,
) -> list[sqlite3.Row]:
    sensitivity_clause = "" if include_sensitive else "WHERE sensitivity != 'do_not_use'"
    rows = conn.execute(
        f"""
        SELECT *
        FROM line_pairs
        {sensitivity_clause}
        ORDER BY id DESC
        """,
    ).fetchall()

    normalized_query = re.sub(r"\s+", "", query)
    grams = {
        normalized_query[i : i + 2]
        for i in range(max(0, len(normalized_query) - 1))
        if normalized_query[i : i + 2].strip()
    }
    if not grams and normalized_query:
        grams = {normalized_query}

    def score(row: sqlite3.Row) -> float:
        haystack = row["context_before"] + row["reply"]
        return float(sum(1 for gram in grams if gram in haystack))

    ranked = sorted(rows, key=score, reverse=True)
    return [row for row in ranked if score(row) > 0][:limit]


def _search_japanese_fts(
    conn: sqlite3.Connection,
    query: str,
    limit: int,
    include_sensitive: bool,
) -> list[sqlite3.Row]:
    sensitivity_clause = "" if include_sensitive else "AND lp.sensitivity != 'do_not_use'"
    search_terms = make_search_terms(query)
    return conn.execute(
        f"""
        SELECT
            lp.*,
            bm25(line_pairs_fts_ja) AS score
        FROM line_pairs_fts_ja
        JOIN line_pairs lp ON lp.id = line_pairs_fts_ja.rowid
        WHERE line_pairs_fts_ja MATCH ?
        {sensitivity_clause}
        ORDER BY score
        LIMIT ?
        """,
        (search_terms, limit),
    ).fetchall()


def _search_standard_fts(
    conn: sqlite3.Connection,
    query: str,
    limit: int,
    include_sensitive: bool,
) -> list[sqlite3.Row]:
    sensitivity_clause = "" if include_sensitive else "AND lp.sensitivity != 'do_not_use'"
    return conn.execute(
        f"""
        SELECT
            lp.*,
            bm25(line_pairs_fts) AS score
        FROM line_pairs_fts
        JOIN line_pairs lp ON lp.id = line_pairs_fts.rowid
        WHERE line_pairs_fts MATCH ?
        {sensitivity_clause}
        ORDER BY score
        LIMIT ?
        """,
        (_fts_query(query), limit),
    ).fetchall()


def search_examples(
    conn: sqlite3.Connection,
    query: str,
    limit: int = 5,
    include_sensitive: bool = False,
) -> list[sqlite3.Row]:
    try:
        if JAPANESE_RE.search(query):
            rows = _search_japanese_fts(conn, query, limit, include_sensitive)
            if rows:
                return rows

        rows = _search_standard_fts(conn, query, limit, include_sensitive)
        if rows:
            return rows
    except sqlite3.OperationalError:
        rows = _like_search(conn, query, limit, include_sensitive)
        if rows:
            return rows

    fallback_rows = _like_search(conn, query, limit, include_sensitive)
    if fallback_rows:
        return fallback_rows

    sensitivity_clause = "" if include_sensitive else "AND sensitivity != 'do_not_use'"
    return conn.execute(
        f"""
        SELECT
            *,
            0.0 AS score
        FROM line_pairs
        WHERE 1=1
        {sensitivity_clause}
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
