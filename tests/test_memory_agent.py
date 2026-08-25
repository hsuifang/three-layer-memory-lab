import tempfile
import unittest
from pathlib import Path

from memory_agent import build_context
from memory_store import build_match_query, load_memories, rebuild_index, search
from evaluate_search import evaluate, metrics, rejection_rate
from embedding_store import normalize
from hybrid_search import reciprocal_rank
from llm_client import baseline_context, validate_api_key


class MemoryAgentTests(unittest.TestCase):
    def test_builtin_memory_is_always_present(self):
        context, trace = build_context("請用我偏好的方式解釋什麼是資料管線。")
        self.assertTrue(trace["routes"]["built_in"])
        self.assertIn("使用繁體中文與台灣用語", context)
        self.assertIn("資料管線是一連串", context)

    def test_external_memory_recalls_preferences(self):
        context, trace = build_context("幫我寫一段符合我之前偏好的面試回覆。")
        self.assertTrue(trace["memories"])
        self.assertIn("機器人", context)
        self.assertFalse(trace["routes"]["world_knowledge"])

    def test_world_knowledge_is_routed_for_hybrid_rag(self):
        context, trace = build_context("Hybrid RAG 有哪些常見設計？")
        self.assertTrue(trace["routes"]["world_knowledge"])
        self.assertIn("全文搜尋、向量資料庫或結構化資料庫", context)

    def test_all_three_layers_are_combined(self):
        question = "根據我的論文背景，用我偏好的語氣，向面試官解釋 Hybrid RAG。"
        context, trace = build_context(question)
        self.assertTrue(all(trace["routes"].values()))
        self.assertIn("偏好自然、保守", context)
        self.assertIn("NL2SQL", context)
        self.assertIn("Hybrid RAG 結合", context)

    def test_unrelated_question_does_not_fake_recall(self):
        context, _ = build_context("今天天氣如何？")
        self.assertIn("（沒有相關結果）", context)

    def test_fts5_query_is_explicit_and_observable(self):
        query = build_match_query("請說明我的 Hybrid RAG 論文背景")
        self.assertIn('"Hybrid RAG"', query)
        self.assertIn('"論文"', query)
        self.assertNotIn('"Hybrid" OR', query)

    def test_fts5_database_can_be_rebuilt(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "test.db"
            self.assertEqual(rebuild_index(database), len(load_memories()))
            rows = search("Hybrid RAG 論文", database=database)
            self.assertEqual(rows[0]["memory_id"], 2)

    def test_evaluation_exposes_semantic_search_gap(self):
        fts5_results = evaluate("fts5")
        semantic_results = [
            result for result in fts5_results if result.kind == "semantic"
        ]
        self.assertTrue(all(result.rank is None for result in semantic_results))
        hit_at_3, mrr = metrics(fts5_results)
        self.assertLess(hit_at_3, 1.0)
        self.assertLess(mrr, 1.0)

    def test_embedding_vectors_are_normalized(self):
        vector = normalize([3.0, 4.0])[0]
        self.assertAlmostEqual(float(vector @ vector), 1.0)

    def test_reciprocal_rank_rewards_higher_ranks(self):
        self.assertGreater(reciprocal_rank(1), reciprocal_rank(2))
        self.assertGreater(reciprocal_rank(1, 1.1), reciprocal_rank(1, 1.0))

    def test_lexical_strategies_reject_negative_cases(self):
        results = evaluate("fts5")
        self.assertEqual(rejection_rate(results), 1.0)

    def test_baseline_context_contains_only_current_question(self):
        context = baseline_context("測試問題")
        self.assertEqual(context, "[Current Question]\n測試問題")
        self.assertNotIn("Memory", context)

    def test_api_key_must_not_contain_non_ascii_characters(self):
        with self.assertRaisesRegex(RuntimeError, "非 ASCII"):
            validate_api_key("sk-你的-api-key")

    def test_ascii_api_key_passes_local_validation(self):
        validate_api_key("sk-test-only")


if __name__ == "__main__":
    unittest.main()
