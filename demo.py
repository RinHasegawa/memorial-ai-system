"""Run the single-turn pipeline on synthetic chat sessions."""
import argparse
import json
import os
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from generate import MODEL, production, sha256
from src import db, dense_retrieval as dr, evaluation_corpus as ec
from src.persona_memories import import_persona_memories
from src.prepared_persona import load_prepared_persona
from src.research_response import prepare_persona_turn, prepare_retrieval_turn

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "fixtures.json").read_text(encoding="utf8"))
STYLE = "08a46815d2d0ba8232388c36ef15024070dc6485e47e81b03ae8c17d8df58232"


def seed(conn, catalog=False):
    db.initialize(conn)
    # Five base sessions, then two separately reviewed synthetic sources.
    for i in range(1, 6):
        key = f"E{i}"
        context, reply = DATA["examples"][key]
        for pos, speaker, text in [(2*i-1, "other", context), (2*i, "target", reply)]:
            conn.execute("INSERT INTO line_messages (source_file,source_id,speaker,text,transcription_status)"
                         " VALUES (?,?,?,?,'verified')", (key, f"sample-msg-{pos:03}", speaker, text))
        conn.execute("INSERT INTO line_pairs (source_id,context_before,reply,sensitivity)"
                     " VALUES (?,?,?,'sample')", (f"sample-{2*i:03}", context, reply))
    db.upsert_persona_fact(conn, "関係", "仲のいい友達", "sample")
    rows = []
    for i, source in enumerate(ec.ROUND2_SOURCES, 6):
        key = f"E{i}"
        context, reply = DATA["examples"][key]
        turns = DATA["earlier"][key] + [["other", context], ["target", reply]]
        for j, (role, text) in enumerate(turns, 1):
            rows.append((source, key, str(j), role, text, "verified", "yes", str(int(j == 1)), key))
    ec.stage_review(conn, rows, 5)
    if catalog:
        import_persona_memories(conn, ROOT / "memories.json")


def cache_key(corpus):
    return sha256(corpus.digest + json.dumps(DATA["queries"], sort_keys=True))


def cached_retriever(corpus):
    """Offline inspection only. Use the same matrix search on precomputed Ruri outputs."""
    cache = json.loads((ROOT / "vectors.json").read_text(encoding="utf8"))
    if cache["key"] != cache_key(corpus):
        raise ValueError("Stale cache. Run encode.py with the pinned model.")

    class Replay:
        def encode(self, texts, *, passage):
            if passage or any(t not in cache["queries"] for t in texts):
                raise ValueError("Use --model-dir for new inputs")
            return np.array([cache["queries"][t] for t in texts], dtype="<f4")

    encoder = Replay()
    encoder.np = np
    rows = [{"vector": np.array(v, dtype="<f4").tobytes()} for v in cache["passages"]]
    return dr._DenseRetriever(cache["version"], corpus, rows, encoder)


@contextmanager
def runtime(model_dir=None, catalog=False):
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        style = (ROOT / "style.json").read_text(encoding="utf8")
        (folder / f"{STYLE}.json").write_bytes(style.encode())
        persona = load_prepared_persona(STYLE, folder)
        path = folder / "sample.sqlite3"
        with closing(sqlite3.connect(path)) as writer:
            writer.row_factory = sqlite3.Row
            seed(writer, catalog)
        with closing(dr._read_only(path)) as conn:
            conn.execute("BEGIN")
            corpus = ec.load_evaluation_corpus(conn, ec.ROUND2_PREFIX, 5)
            if model_dir:
                index = folder / "index.sqlite3"
                dr.build_dense_index(path, model_dir, index, source_prefix=ec.ROUND2_PREFIX)
                dense = dr.load_dense_retriever(model_dir, index)
            else:
                dense = cached_retriever(corpus)
            if dense.corpus_digest != corpus.digest:
                raise ValueError("Index mismatch")
            yield conn, db.get_persona_facts(conn), persona, corpus, dense


def inspect_turns(conn, facts, persona, corpus, dense, query):
    yield "A", prepare_retrieval_turn(query, facts, corpus, 5)
    yield "B", prepare_persona_turn(conn, query, facts, persona, None, MODEL)
    yield "C", prepare_retrieval_turn(query, facts, corpus, 5, dense_retriever=dense)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=DATA["queries"], nargs="?", default="transit")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--text", help="Custom synthetic input. Requires local Ruri.")
    parser.add_argument("--catalog", action="store_true", help="Add one synthetic memory")
    parser.add_argument("--run", action="store_true", help="Send synthetic prompts to Groq")
    args = parser.parse_args()
    key = os.getenv("GROQ_API_KEY") if args.run else None
    if args.run and (not key or not args.model_dir):
        parser.error("--run requires GROQ_API_KEY and --model-dir")
    if args.text is not None and (not args.model_dir or not args.text.strip()):
        parser.error("Provide nonempty --text and --model-dir")
    query = args.text or DATA["queries"][args.case]
    with runtime(args.model_dir, args.catalog) as state:
        if args.run:
            backend = production(*state, key)
            for method in "ABC":
                print(method, json.dumps(asdict(backend.generate(method, query)), ensure_ascii=False))
        else:
            for method, turn in inspect_turns(*state, query):
                print(method, turn.source_ids, turn.memory_reference or "", turn.prompt, sep="\n")


if __name__ == "__main__":
    main()
