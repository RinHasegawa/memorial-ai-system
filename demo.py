"""Inspect three conditioning strategies on a closed set of fictional inputs."""
import argparse
import hashlib
import json
import math
import re
import sqlite3
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "fixtures.json").read_text(encoding="utf8"))
K = 5


def fingerprint():
    return hashlib.sha256(json.dumps(DATA, sort_keys=True).encode()).hexdigest()


def grams(text):
    compact = "".join(text.split())
    return [compact[i:i+2] for i in range(len(compact)-1)]


def terms(text):
    return " ".join(re.findall(r"\w+", text) + grams(text))


def lexical(query):
    """Stop at the first nonempty stage. Trace the route separately from scores."""
    pairs = list(DATA["examples"].items())
    routes = []
    try:
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE VIRTUAL TABLE ja USING fts5(id UNINDEXED, tokens)")
            db.execute("CREATE VIRTUAL TABLE raw USING fts5(id UNINDEXED, context, reply)")
            db.executemany("INSERT INTO ja VALUES (?, ?)",
                           [(key, terms(" ".join(pair))) for key, pair in pairs])
            db.executemany("INSERT INTO raw VALUES (?, ?, ?)",
                           [(key, *pair) for key, pair in pairs])
            searches = []
            if re.search(r"[ぁ-ゖァ-ヶ一-鿿]", query):
                searches.append(("ja", terms(query)))
            words = re.findall(r"\w+", query)[:12]
            searches.append(("raw", " OR ".join(f'"{word}"' for word in words)))
            for table, expression in searches:
                if not expression:
                    continue
                routes.append(table)
                rows = db.execute(
                    f"SELECT id, -bm25({table}) AS score FROM {table} "
                    f"WHERE {table} MATCH ? ORDER BY score DESC, rowid LIMIT ?",
                    (expression, K)).fetchall()
                if rows:
                    return routes, rows
    except sqlite3.OperationalError:
        routes.append("fts_error")

    routes.append("bigram")
    parts = set(grams(query)) or {query.strip()} - {""}
    # Reverse insertion order mirrors descending numeric IDs for ties.
    ranked = [(key, sum(part in (context + reply) for part in parts))
              for key, (context, reply) in reversed(pairs)]
    hits = sorted((row for row in ranked if row[1]), key=lambda row: -row[1])
    if hits:
        return routes, hits[:K]
    return routes + ["recent"], [(key, 0) for key, _ in reversed(pairs[-K:])]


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
CATALOG = {"この前のカレー屋": ("E1", "火曜やで")}


def persona(query, recall=False):
    policy = {"style": "関西弁で短く返す。相手が謝っていたら気にせんでええと伝える", "memory": None}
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
        trace = {}
        if method == "B":
            context = persona(query, recall)
        else:
            if method == "A":
                trace["route"], hits = lexical(query)
            else:
                hits = dense(case)
            context["examples"] = [
                {"id": key, "score": round(score, 8), "pair": DATA["examples"][key]}
                for key, score in hits]
        yield {**trace, "method": method, "query": query, "context": context}


def render(packet):
    """Deterministic evidence preview. No model calls."""
    ctx = packet["context"]
    if ctx.get("memory"):
        return f'「{ctx["memory"]["quote"]}」って言うてたで'
    if "覚えて" in packet["query"]:
        return "ごめん、ちょっと覚えてへんわ"
    if packet.get("route", [None])[-1] == "recent":
        return "（一致なし。返信例の表示を省略）"
    if ctx.get("examples"):
        return ctx["examples"][0]["pair"][1]
    return "全然ええよ、気にせんといて〜" if "ごめん" in packet["query"] else "うんうん"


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
            print(packet["method"], " → ".join(packet.get("route", [])), [hit["id"] for hit in ctx["examples"]]
                  if "examples" in ctx else ctx, "→", render(packet))
