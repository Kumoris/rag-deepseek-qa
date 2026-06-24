import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evals.run_eval import aggregate_metrics, keyword_hit, rerank_improved, retrieval_hit


def test_eval_metrics_and_null_aggregation():
    candidates = [
        {"chunk_id": "other", "retrieval_rank": 1},
        {"chunk_id": "target", "retrieval_rank": 2},
    ]
    sources = [{"chunk_id": "target", "rerank_rank": 1}]

    assert keyword_hit("RAG 检索生成", ["RAG", "检索"]) is True
    assert keyword_hit("RAG", ["缺失"]) is False
    assert keyword_hit("RAG", []) is None
    assert retrieval_hit(candidates, ["target"]) is True
    assert rerank_improved(candidates, sources, ["target"]) is True

    summary = aggregate_metrics([
        {"query_rewrite_hit": True, "latency_ms": 10, "usage": {"prompt_tokens": 5}},
        {"query_rewrite_hit": None, "latency_ms": None, "usage": None},
    ])
    assert summary["query_rewrite_hit_rate"] == 1.0
    assert summary["average_latency_ms"] == 10
    assert summary["average_input_tokens"] == 5
    assert summary["answer_keyword_hit_rate"] is None
