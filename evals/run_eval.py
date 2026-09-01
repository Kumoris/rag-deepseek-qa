from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx


def keyword_hit(text: Any, keywords: list[str]) -> bool | None:
    if not keywords:
        return None
    value = text if isinstance(text, str) else ""
    return all(keyword in value for keyword in keywords)


def retrieval_hit(items: Any, expected_ids: list[str]) -> bool | None:
    if not expected_ids:
        return None
    ids = {
        item.get("chunk_id")
        for item in items
        if isinstance(item, dict) and isinstance(item.get("chunk_id"), str)
    } if isinstance(items, list) else set()
    return bool(ids.intersection(expected_ids))


def rerank_improved(
    candidates: Any,
    sources: Any,
    expected_ids: list[str],
) -> bool | None:
    if not expected_ids or not isinstance(candidates, list) or not isinstance(sources, list):
        return None
    before = _best_rank(candidates, expected_ids, "retrieval_rank")
    after = _best_rank(sources, expected_ids, "rerank_rank")
    return None if before is None or after is None else after < before


def aggregate_metrics(cases: list[dict[str, Any]]) -> dict[str, Any]:
    metric_names = (
        "query_rewrite_hit",
        "retrieval_hit_before_rerank",
        "retrieval_hit_after_rerank",
        "rerank_improved",
        "answer_keyword_hit",
    )
    summary: dict[str, Any] = {"case_count": len(cases)}
    for name in metric_names:
        values = [case.get(name) for case in cases if isinstance(case.get(name), bool)]
        summary[f"{name}_rate"] = (
            sum(values) / len(values) if values else None
        )
    for output_name, path in (
        ("average_latency_ms", ("latency_ms",)),
        ("average_input_tokens", ("usage", "prompt_tokens")),
        ("average_output_tokens", ("usage", "completion_tokens")),
        ("average_total_tokens", ("usage", "total_tokens")),
    ):
        values = [_nested_number(case, path) for case in cases]
        numbers = [value for value in values if value is not None]
        summary[output_name] = sum(numbers) / len(numbers) if numbers else None
    return summary


def validate_dataset(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise ValueError("Eval dataset must be a JSON array.")
    required = {
        "case_id": str,
        "answerable": bool,
        "question": str,
        "history": list,
        "expected_standalone_query_keywords": list,
        "expected_relevant_chunk_ids": list,
        "expected_answer_keywords": list,
        "notes": str,
    }
    for case in value:
        if not isinstance(case, dict) or any(
            key not in case or not isinstance(case[key], expected_type)
            for key, expected_type in required.items()
        ):
            raise ValueError("Eval dataset case schema is invalid.")
        if case["answerable"] and not case["expected_relevant_chunk_ids"]:
            raise ValueError("Answerable cases must provide expected relevant chunk IDs.")
        if not case["answerable"] and case["expected_relevant_chunk_ids"]:
            raise ValueError("Unanswerable cases must not provide relevant chunk IDs.")
    return value


def evaluate_case(
    client: Any,
    api_base_url: str,
    case: dict[str, Any],
    *,
    use_rerank: bool,
    use_query_condense: bool,
) -> dict[str, Any]:
    payload = {
        "question": case["question"],
        "conversation_id": None,
        "history": case["history"],
        "retrieval_top_n": 20,
        "rerank_top_k": 5,
        "use_rerank": use_rerank,
        "use_query_condense": use_query_condense,
    }
    try:
        rag_response = client.post(f"{api_base_url}/api/chat/rag", json=payload)
        rag_response.raise_for_status()
        rag = rag_response.json()
        standalone_query = rag.get("standalone_query")
        if not isinstance(standalone_query, str) or not standalone_query.strip():
            raise ValueError("RAG response has no standalone_query.")

        retrieval_response = client.post(
            f"{api_base_url}/api/retrieval/search",
            json={
                "query": standalone_query,
                "retrieval_top_n": rag.get("retrieval_top_n", 20),
                "rerank_top_k": rag.get("rerank_top_k", 5),
                "use_rerank": False,
            },
        )
        retrieval_response.raise_for_status()
        candidates = retrieval_response.json().get("candidates", [])
        sources = rag.get("sources", [])
        expected_ids = case["expected_relevant_chunk_ids"]
        usage = _safe_usage(rag.get("usage"))
        return {
            "case_id": case["case_id"],
            "answerable": case["answerable"],
            "standalone_query": standalone_query,
            "answer": str(rag.get("answer", ""))[:4000],
            "source_chunk_ids": [
                item["chunk_id"]
                for item in sources
                if isinstance(item, dict) and isinstance(item.get("chunk_id"), str)
            ],
            "retrieval_candidates": [
                {
                    "chunk_id": item.get("chunk_id"),
                    "retrieval_distance": item.get("retrieval_distance"),
                }
                for item in candidates
                if isinstance(item, dict)
            ],
            "final_sources": [
                {
                    "chunk_id": item.get("chunk_id"),
                    "retrieval_distance": item.get("retrieval_distance"),
                    "rerank_score": item.get("rerank_score"),
                }
                for item in sources
                if isinstance(item, dict)
            ],
            "query_rewrite_hit": keyword_hit(
                standalone_query,
                case["expected_standalone_query_keywords"],
            ),
            "retrieval_hit_before_rerank": retrieval_hit(candidates, expected_ids),
            "retrieval_hit_after_rerank": retrieval_hit(sources, expected_ids),
            "rerank_improved": rerank_improved(candidates, sources, expected_ids),
            "answer_keyword_hit": keyword_hit(
                rag.get("answer"),
                case["expected_answer_keywords"],
            ),
            "latency_ms": rag.get("latency_ms") if isinstance(rag.get("latency_ms"), int | float) else None,
            "usage": usage,
            "warnings": [item for item in rag.get("warnings", []) if isinstance(item, str)],
            "error": None,
        }
    except (httpx.HTTPError, ValueError, TypeError) as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        return {
            "case_id": case.get("case_id"),
            "answerable": case.get("answerable"),
            "standalone_query": None,
            "error": {
                "code": "EVAL_REQUEST_FAILED",
                "message": "Evaluation request failed.",
                "status": status,
            },
        }


def run_evaluation(
    api_base_url: str,
    dataset: list[dict[str, Any]],
    rerank_mode: str,
    condense_mode: str,
    timeout: float,
) -> list[dict[str, Any]]:
    configs = [
        (rerank, condense)
        for rerank in _mode_values(rerank_mode)
        for condense in _mode_values(condense_mode)
    ]
    results = []
    with httpx.Client(timeout=timeout) as client:
        for use_rerank, use_query_condense in configs:
            cases = [
                evaluate_case(
                    client,
                    api_base_url.rstrip("/"),
                    case,
                    use_rerank=use_rerank,
                    use_query_condense=use_query_condense,
                )
                for case in dataset
            ]
            results.append(
                {
                    "name": f"rerank_{_on_off(use_rerank)}_condense_{_on_off(use_query_condense)}",
                    "use_rerank": use_rerank,
                    "use_query_condense": use_query_condense,
                    "summary": aggregate_metrics(cases),
                    "cases": cases,
                }
            )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the local RAG HTTP API.")
    parser.add_argument("--api-base-url", default="http://localhost:8000")
    parser.add_argument("--dataset", default="evals/eval_dataset.json")
    parser.add_argument("--output", default="evals/eval_results.json")
    parser.add_argument("--rerank", choices=("on", "off", "both"), default="both")
    parser.add_argument("--query-condense", choices=("on", "off", "both"), default="both")
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    dataset = validate_dataset(json.loads(dataset_path.read_text(encoding="utf-8")))
    output = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "api_base_url": args.api_base_url,
        "dataset": str(dataset_path),
        "configs": run_evaluation(
            args.api_base_url,
            dataset,
            args.rerank,
            args.query_condense,
            args.timeout,
        ),
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Evaluated {len(dataset)} cases across {len(output['configs'])} configs.")


def _best_rank(items: list[Any], expected_ids: list[str], rank_key: str) -> int | None:
    ranks = [
        item.get(rank_key)
        for item in items
        if isinstance(item, dict)
        and item.get("chunk_id") in expected_ids
        and isinstance(item.get(rank_key), int)
    ]
    return min(ranks) if ranks else None


def _nested_number(value: dict[str, Any], path: tuple[str, ...]) -> float | None:
    current: Any = value
    for key in path:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return float(current) if isinstance(current, int | float) else None


def _safe_usage(value: Any) -> dict[str, int | float] | None:
    if not isinstance(value, dict):
        return None
    allowed = ("prompt_tokens", "completion_tokens", "total_tokens")
    safe = {key: value[key] for key in allowed if isinstance(value.get(key), int | float)}
    return safe or None


def _mode_values(mode: str) -> list[bool]:
    return [True, False] if mode == "both" else [mode == "on"]


def _on_off(value: bool) -> str:
    return "on" if value else "off"


if __name__ == "__main__":
    main()
