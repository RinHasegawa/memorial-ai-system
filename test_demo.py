import os
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import demo
import generate
from src import persona_memories, retrieval
from src.research_response import prepare_retrieval_turn


def response(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.state = self.enterContext(demo.runtime(catalog=True))
        self.conn, self.facts, self.style, self.corpus, self.dense = self.state
        self.sdk = self.enterContext(patch("src.llm.Groq"))
        self.call = self.sdk.return_value.chat.completions.create
        self.backend = generate.production(*self.state, "test")

    def test_keyword_routes(self):
        for case, expected in [("shift", "ja"), ("plans", "raw"), ("transit", "overlap"),
                               ("lunch", "recent")]:
            with self.subTest(case=case), patch.object(
                retrieval, "_like_search", wraps=retrieval._like_search
            ) as fallback, patch.object(
                retrieval, "_search_standard_fts", wraps=retrieval._search_standard_fts
            ) as standard:
                turn = prepare_retrieval_turn(demo.DATA["queries"][case], self.facts, self.corpus, 5)
                self.assertEqual(standard.called, expected != "ja")
                self.assertEqual(fallback.called, expected in ("overlap", "recent"))
                if expected == "recent":
                    self.assertEqual(turn.source_ids, [r["source_id"] for r in self.corpus.examples[::-1][:5]])
                if expected == "overlap":
                    self.assertEqual(turn.source_ids[1:], ["sample-006", "sample-004"])

    def test_sql_error(self):
        with patch.object(retrieval, "_search_japanese_fts", side_effect=sqlite3.OperationalError):
            turn = prepare_retrieval_turn("パン屋", self.facts, self.corpus, 5)
            self.assertEqual(turn.source_ids, ["sample-004"])

    def test_shared_final_settings(self):
        self.call.side_effect = [response("ok"), response('{"choice":"normal"}'), response("ok"), response("ok")]
        outputs = [self.backend.generate(m, demo.DATA["queries"]["transit"]) for m in "ABC"]
        self.assertEqual(outputs[1].reference["memory_status"], "normal")
        self.assertEqual(outputs[1].source_ids, [])
        self.assertEqual(len(outputs[2].reference["retrieval_scores"]), 5)
        calls = [item.kwargs for item in self.call.call_args_list]
        self.assertEqual([c["temperature"] for c in calls], [0.7, 0, 0.7, 0.7])
        for i in [0, 2, 3]:
            self.assertEqual(calls[i]["messages"][0]["content"], generate.llm.SYSTEM_MESSAGE)
            self.assertEqual(calls[i]["max_completion_tokens"], 512)
            self.assertEqual(calls[i]["model"], generate.MODEL)
            self.assertEqual(self.sdk.call_args_list[i].kwargs["max_retries"], 0)

    def test_recall(self):
        self.call.side_effect = [response('{"choice":"recall"}'), response('{"choice":"curry"}'), response("ok")]
        result = self.backend.generate("B", demo.DATA["queries"]["curry"])
        self.assertEqual(result.source_ids, ["sample-002"])
        self.assertEqual(result.reference["memory_status"], "used")
        selection = self.call.call_args_list[1].kwargs
        self.assertTrue(selection["response_format"]["json_schema"]["strict"])
        self.assertNotIn("火曜日", selection["messages"][1]["content"])
        self.assertIn("火曜日", self.call.call_args.kwargs["messages"][1]["content"])

    def test_no_candidates(self):
        with demo.runtime() as state:
            self.call.side_effect = [response('{"choice":"recall"}'), response("ok")]
            out = generate.production(*state, "test").generate("B", "いつやっけ")
            self.assertEqual(out.reference["memory_status"], "no_candidates")
            self.assertIn("確認できていません", self.call.call_args.kwargs["messages"][1]["content"])

    def test_no_match(self):
        self.call.side_effect = [response('{"choice":"recall"}'), response('{"choice":null}'), response("ok")]
        out = self.backend.generate("B", demo.DATA["queries"]["unknown"])
        self.assertEqual(out.reference["memory_status"], "no_match")

    def test_invalid_candidate_stops_generation(self):
        self.call.side_effect = [response('{"choice":"recall"}'), response('{"choice":"unknown"}')]
        with self.assertRaisesRegex(generate.GenerationFailure, "invalid_candidate"):
            self.backend.generate("B", "覚えてる？")
        self.assertEqual(self.call.call_count, 2)

    def test_bad_route(self):
        self.call.return_value = response("invalid")
        with self.assertRaisesRegex(generate.GenerationFailure, "routing_error"):
            self.backend.generate("B", "覚えてる？")

    def test_evidence_rechecked(self):
        with closing(sqlite3.connect(":memory:")) as conn:
            conn.row_factory = sqlite3.Row
            demo.seed(conn, True)
            self.assertIn("curry", persona_memories._list_candidates(conn))
            conn.execute("UPDATE line_pairs SET sensitivity='do_not_use'")
            self.assertEqual(persona_memories._list_candidates(conn), {})
            self.assertIsNone(persona_memories._load_selected(conn, "curry", "カレー屋の定休日"))

    def test_offline_is_read_only(self):
        for query in demo.DATA["queries"].values():
            turns = dict(demo.inspect_turns(*self.state, query))
            self.assertEqual(turns["B"].memory_reference.status, "not_checked")
            self.assertEqual(len(turns["C"].examples), 5)
        self.sdk.assert_not_called()
        with self.assertRaises(sqlite3.OperationalError):
            self.conn.execute("DELETE FROM line_pairs")

    def test_stale_corpus(self):
        self.corpus.examples.pop()
        with self.assertRaises(demo.dr.DenseRetrievalError):
            self.dense.search(self.corpus, "遅れる")
        with self.assertRaises(ValueError):
            demo.cached_retriever(self.corpus)

    @unittest.skipUnless(os.getenv("RURI_DIR"), "Set RURI_DIR for ONNX integration")
    def test_live_ruri(self):
        with demo.runtime(Path(os.environ["RURI_DIR"])) as state:
            live = state[-1]
            for query in demo.DATA["queries"].values():
                actual = live.search(self.corpus, query)
                replay = self.dense.search(self.corpus, query)
                self.assertEqual(actual.examples, replay.examples)
                demo.np.testing.assert_allclose(actual.scores, replay.scores, atol=1e-5)
            self.assertEqual(len(live.search(self.corpus, "今から駅向かうわ").examples), 5)


if __name__ == "__main__":
    unittest.main()
