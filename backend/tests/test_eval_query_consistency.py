import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evals.run_eval import evaluate_case


class FakeResponse:
    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        return None

    def json(self):
        return self.data


class FakeClient:
    def __init__(self):
        self.calls = []

    def post(self, url, json):
        self.calls.append((url, json))
        if url.endswith("/api/chat/rag"):
            return FakeResponse({
                "answer": "answer",
                "standalone_query": "RAG 的优点是什么？",
                "retrieval_top_n": 20,
                "rerank_top_k": 5,
                "sources": [],
                "warnings": [],
                "latency_ms": 1,
                "usage": None,
            })
        return FakeResponse({"candidates": []})


def test_eval_retrieval_uses_rag_standalone_query_without_recondensing():
    client = FakeClient()
    case = {
        "case_id": "case",
        "answerable": False,
        "question": "它有什么优点？",
        "history": [{"role": "user", "content": "RAG 是什么？"}],
        "expected_standalone_query_keywords": ["RAG"],
        "expected_relevant_chunk_ids": [],
        "expected_answer_keywords": [],
        "notes": "",
    }

    result = evaluate_case(
        client,
        "http://localhost:8000",
        case,
        use_rerank=True,
        use_query_condense=True,
    )

    assert len(client.calls) == 2
    assert client.calls[1][1]["query"] == "RAG 的优点是什么？"
    assert client.calls[1][1]["query"] != case["question"]
    assert result["standalone_query"] == "RAG 的优点是什么？"
