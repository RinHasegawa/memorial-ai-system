"""Refresh the offline inspection cache from the verified synthetic SQLite index."""
import json
import sys
from pathlib import Path

from demo import DATA, ROOT, cache_key, runtime


def build(model_dir):
    with runtime(model_dir) as (_, _, _, corpus, dense):
        cache = {
            "key": cache_key(corpus),
            "version": dense.index_version,
            "passages": dense.matrix.tolist(),
            "queries": {q: dense.encoder.encode([q], passage=False)[0].tolist()
                        for q in DATA["queries"].values()},
        }
        (ROOT / "vectors.json").write_text(json.dumps(cache, ensure_ascii=False, allow_nan=False)
                                           + "\n", encoding="utf8")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
