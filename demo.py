"""Inspect three conditioning strategies on a closed set of fictional inputs."""
import argparse
import hashlib
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "fixtures.json").read_text(encoding="utf8"))
K = 5


def fingerprint():
    return hashlib.sha256(json.dumps(DATA, sort_keys=True).encode()).hexdigest()


def lexical(query):
    """BM25 over character bigrams so Japanese needs no external segmenter."""
    def terms(text):
        return sorted({text[i:i+2] for i in range(len(text)-1) if text[i:i+2].isalnum()})

    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE VIRTUAL TABLE docs USING fts5(id UNINDEXED, body)")
        db.executemany("INSERT INTO docs VALUES (?, ?)", [
            (key, " ".join(terms(pair[0]))) for key, pair in DATA["examples"].items()])
        expression = " OR ".join(f'"{term}"' for term in terms(query))
        if not expression:
            return []
        return db.execute("SELECT id, -bm25(docs) AS score FROM docs WHERE docs MATCH ? "
                          "ORDER BY score DESC, id LIMIT ?", (expression, K)).fetchall()


def dense(case):
    cache = json.loads((ROOT / "vectors.json").read_text(encoding="utf8"))
    if cache["sha256"] != fingerprint():
        raise ValueError("Fixtures changed. Rebuild vectors with encode.py")
    vectors = cache["vectors"]
    q = vectors[case]
    scores = [(key, math.sumprod(q, vectors[key]) / (math.hypot(*q) * math.hypot(*vectors[key])))
              for key in DATA["examples"]]
    return sorted(scores, key=lambda item: (-item[1], item[0]))[:K]


# A fictional, explicitly curated claim with a source reference.
CATALOG = {"星祭りの飾り": ("E1", "銀色にしよう")}


def persona(query, recall=False):
    policy = {"style": "短く、次の行動を一緒に提案する", "memory": None}
    if recall and "覚えて" in query:
        for label, (source, quote) in CATALOG.items():
            context, reply = DATA["examples"].get(source, ("", ""))
            if label in query and label in context and quote and quote in reply:
                policy["memory"] = {"id": source, "quote": quote}
                break
    return policy


def compare(case, recall=False):
    query = DATA["queries"][case]
    for method in "ABC":
        context = {}
        if method == "B":
            context = persona(query, recall)
        else:
            hits = lexical(query) if method == "A" else dense(case)
            context["examples"] = [
                {"id": key, "score": round(score, 8), "pair": DATA["examples"][key]}
                for key, score in hits]
        yield {"method": method, "query": query, "context": context}


def render(packet):
    """Deterministic evidence preview. No model calls."""
    ctx = packet["context"]
    if ctx.get("memory"):
        return f'「{ctx["memory"]["quote"]}」って話したよ'
    if "覚えて" in packet["query"]:
        return "確かめられないよ。一緒に確認しよう"
    if ctx.get("examples"):
        return ctx["examples"][0]["pair"][1]
    return "一緒に考えよう" if "style" in ctx else "もう少し教えて"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=DATA["queries"], nargs="?", default="transit")
    parser.add_argument("--recall", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    for packet in compare(args.case, args.recall):
        if args.json:
            print(json.dumps(packet, ensure_ascii=False))
        else:
            ctx = packet["context"]
            print(packet["method"], [hit["id"] for hit in ctx["examples"]]
                  if "examples" in ctx else ctx, "→", render(packet))
