import json
import math
import unittest
from unittest.mock import patch

import demo
import generate


class ComparisonTests(unittest.TestCase):
    def test_ranking_disagreement(self):
        a, b, c = demo.compare("transit")
        self.assertEqual(a["context"]["examples"][0]["id"], "E7")
        self.assertEqual(c["context"]["examples"][0]["id"], "E2")
        self.assertNotIn("examples", b["context"])

    def test_first_success_ends_search(self):
        q = demo.DATA["queries"]
        for case, route, key in [("shift", ["ja"], "E3"), ("plans", ["ja", "raw"], "E6")]:
            stages, hits = demo.lexical(q[case])
            self.assertEqual(stages, route)
            self.assertEqual([item[0] for item in hits], [key])

    def test_overlap_and_tie_break(self):
        route, hits = demo.lexical(demo.DATA["queries"]["transit"])
        self.assertEqual(route, ["ja", "raw", "bigram"])
        self.assertEqual(hits, [("E7", 2), ("E3", 1), ("E2", 1)])

    def test_no_overlap(self):
        packet = next(demo.compare("lunch"))
        self.assertEqual(packet["route"][-1], "recent")
        self.assertEqual([(x["id"], x["score"]) for x in packet["context"]["examples"]],
                         [(f"E{i}", 0) for i in range(7, 2, -1)])
        self.assertIn("一致なし", demo.render(packet))

    @patch("demo.sqlite3.connect", side_effect=demo.sqlite3.OperationalError)
    def test_fts_failure(self, _):
        route, hits = demo.lexical("パン屋")
        self.assertEqual(route, ["fts_error", "bigram"])
        self.assertEqual(hits, [("E2", 2)])

    def test_recall(self):
        q = demo.DATA["queries"]
        self.assertIsNone(demo.persona(q["curry"])["memory"])
        self.assertIsNone(demo.persona(q["unknown"], True)["memory"])
        self.assertEqual(demo.persona(q["curry"], True)["memory"]["id"], "E1")

    def test_bad_evidence(self):
        for source in ("missing", "E2"):
            with patch.dict(demo.CATALOG, {"この前のカレー屋": (source, "火曜やで")}):
                self.assertIsNone(demo.persona(demo.DATA["queries"]["curry"], True)["memory"])

    def test_cache(self):
        cache = json.loads((demo.ROOT / "vectors.json").read_text())
        self.assertEqual(set(cache["vectors"]), set(demo.DATA["examples"]) | set(demo.DATA["queries"]))
        for vector in cache["vectors"].values():
            self.assertEqual(len(vector), 512)
            self.assertAlmostEqual(math.hypot(*vector), 1, places=5)
        with patch.dict(demo.DATA, {"changed": True}):
            with self.assertRaises(ValueError):
                demo.dense("curry")

    def test_controlled_inputs(self):
        for case, query in demo.DATA["queries"].items():
            for packet in demo.compare(case):
                body = generate.payload(packet, "test")
                self.assertEqual(body["messages"][0]["content"], generate.SYSTEM)
                content = json.loads(body["messages"][1]["content"])
                self.assertEqual(content["input"], query)
                self.assertLessEqual(len(content["context"].get("examples", [])), 5)
                self.assertNotIn("score", str(content))

    @patch("generate.HTTPConnection")
    def test_local_adapter(self, connection):
        response = connection.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = b'{"choices":[{"message":{"content":"ok"}}]}'
        self.assertEqual(generate.complete({}), "ok")
        connection.assert_called_once_with("127.0.0.1", 8080, timeout=120)
        connection.return_value.close.assert_called_once()
