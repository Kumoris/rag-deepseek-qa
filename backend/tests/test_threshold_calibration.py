import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evals.calibrate_thresholds import (  # noqa: E402
    INSUFFICIENT_CALIBRATION_DATA,
    calibrate,
    select_cases,
)
from evals.run_eval import validate_dataset  # noqa: E402


def source(distance: float, score: float) -> dict:
    return {"retrieval_distance": distance, "rerank_score": score}


def case(answerable: bool, distance: float, score: float) -> dict:
    return {
        "answerable": answerable,
        "final_sources": [source(distance, score)],
    }


def dataset_case(answerable: bool, relevant_ids: list[str]) -> dict:
    return {
        "case_id": "case",
        "answerable": answerable,
        "question": "q",
        "history": [],
        "expected_standalone_query_keywords": [],
        "expected_relevant_chunk_ids": relevant_ids,
        "expected_answer_keywords": [],
        "notes": "",
    }


def test_calibration_reports_distribution_without_recommending_small_dataset():
    result = calibrate([case(True, 0.1, 0.9), case(False, 0.8, 0.1)])

    assert result["warning"] == INSUFFICIENT_CALIBRATION_DATA
    assert result["recommendation"] is None
    assert result["answerable_count"] == 1
    assert result["unanswerable_count"] == 1
    assert result["retrieval_distance_values"] == [0.1, 0.8]
    assert result["rerank_score_values"] == [0.1, 0.9]


def test_calibration_is_deterministic_and_prefers_stricter_perfect_gate():
    cases = (
        [case(True, 0.1, 0.9) for _ in range(30)]
        + [case(False, 0.8, 0.1) for _ in range(30)]
    )

    first = calibrate(cases)
    second = calibrate(list(reversed(cases)))

    assert first == second
    assert first["warning"] is None
    assert first["recommendation"] == {
        "RETRIEVAL_MAX_DISTANCE": 0.1,
        "RERANK_MIN_SCORE": 0.9,
        "macro_f1": 1.0,
        "answerable_recall": 1.0,
        "unanswerable_rejection_rate": 1.0,
    }


def test_eval_dataset_requires_answerability_and_matching_relevant_ids():
    assert validate_dataset([dataset_case(True, ["chunk-1"])])[0]["answerable"] is True
    assert validate_dataset([dataset_case(False, [])])[0]["answerable"] is False

    invalid_answerable = dataset_case(True, [])
    invalid_unanswerable = dataset_case(False, ["chunk-1"])
    missing_flag = dataset_case(False, [])
    missing_flag.pop("answerable")

    for invalid in (invalid_answerable, invalid_unanswerable, missing_flag):
        try:
            validate_dataset([invalid])
        except ValueError:
            pass
        else:
            raise AssertionError("invalid calibration dataset was accepted")


def test_select_cases_requires_rerank_and_condense_enabled_config():
    cases = [case(True, 0.1, 0.9)]
    selected = select_cases(
        {
            "configs": [
                {
                    "use_rerank": True,
                    "use_query_condense": True,
                    "cases": cases,
                }
            ]
        }
    )
    assert selected is cases
