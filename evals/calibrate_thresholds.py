from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


MIN_CLASS_CASES = 30
INSUFFICIENT_CALIBRATION_DATA = "INSUFFICIENT_CALIBRATION_DATA"


def calibrate(cases: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [case for case in cases if isinstance(case.get("answerable"), bool)]
    positives = sum(case["answerable"] for case in valid)
    negatives = len(valid) - positives
    distances, scores = _observed_values(valid)
    result: dict[str, Any] = {
        "case_count": len(valid),
        "answerable_count": positives,
        "unanswerable_count": negatives,
        "retrieval_distance_values": distances,
        "rerank_score_values": scores,
        "warning": None,
        "recommendation": None,
    }
    if positives < MIN_CLASS_CASES or negatives < MIN_CLASS_CASES or not distances or not scores:
        result["warning"] = INSUFFICIENT_CALIBRATION_DATA
        return result

    candidates = []
    for max_distance in distances:
        for min_score in scores:
            metrics = _metrics(valid, max_distance, min_score)
            candidates.append((max_distance, min_score, metrics))
    max_distance, min_score, metrics = max(
        candidates,
        key=lambda item: (
            item[2]["macro_f1"],
            item[2]["unanswerable_rejection_rate"],
            item[2]["answerable_recall"],
            -item[0],
            item[1],
        ),
    )
    result["recommendation"] = {
        "RETRIEVAL_MAX_DISTANCE": max_distance,
        "RERANK_MIN_SCORE": min_score,
        **metrics,
    }
    return result


def select_cases(payload: dict[str, Any]) -> list[dict[str, Any]]:
    configs = payload.get("configs")
    if not isinstance(configs, list):
        raise ValueError("Evaluation results must contain configs.")
    for config in configs:
        if (
            isinstance(config, dict)
            and config.get("use_rerank") is True
            and config.get("use_query_condense") is True
            and isinstance(config.get("cases"), list)
        ):
            return config["cases"]
    raise ValueError("No rerank-on/query-condense-on evaluation config found.")


def _observed_values(cases: list[dict[str, Any]]) -> tuple[list[float], list[float]]:
    distances: set[float] = set()
    scores: set[float] = set()
    for case in cases:
        for source in case.get("final_sources", []):
            if not isinstance(source, dict):
                continue
            distance = source.get("retrieval_distance")
            score = source.get("rerank_score")
            if isinstance(distance, int | float):
                distances.add(float(distance))
            if isinstance(score, int | float):
                scores.add(float(score))
    return sorted(distances), sorted(scores)


def _metrics(
    cases: list[dict[str, Any]],
    max_distance: float,
    min_score: float,
) -> dict[str, float]:
    truth = [bool(case["answerable"]) for case in cases]
    predictions = [
        any(
            isinstance(source, dict)
            and isinstance(source.get("retrieval_distance"), int | float)
            and isinstance(source.get("rerank_score"), int | float)
            and float(source["retrieval_distance"]) <= max_distance
            and float(source["rerank_score"]) >= min_score
            for source in case.get("final_sources", [])
        )
        for case in cases
    ]
    tp = sum(expected and predicted for expected, predicted in zip(truth, predictions))
    fn = sum(expected and not predicted for expected, predicted in zip(truth, predictions))
    tn = sum(not expected and not predicted for expected, predicted in zip(truth, predictions))
    fp = sum(not expected and predicted for expected, predicted in zip(truth, predictions))
    positive_f1 = _f1(tp, fp, fn)
    negative_f1 = _f1(tn, fn, fp)
    return {
        "macro_f1": (positive_f1 + negative_f1) / 2,
        "answerable_recall": tp / (tp + fn) if tp + fn else 0.0,
        "unanswerable_rejection_rate": tn / (tn + fp) if tn + fp else 0.0,
    }


def _f1(tp: int, fp: int, fn: int) -> float:
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate RAG relevance thresholds.")
    parser.add_argument("--results", default="evals/eval_results.json")
    parser.add_argument("--output", default="evals/threshold_calibration.json")
    args = parser.parse_args()
    payload = json.loads(Path(args.results).read_text(encoding="utf-8"))
    result = calibrate(select_cases(payload))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
