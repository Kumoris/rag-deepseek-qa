from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
UNABLE_ANSWER = "根据已提供资料无法确定"


def validate_dataset(value: Any) -> dict[str, list[dict[str, Any]]]:
    if not isinstance(value, dict):
        raise ValueError("Dataset must be a JSON object.")
    documents = value.get("documents")
    cases = value.get("cases")
    if not isinstance(documents, list) or not isinstance(cases, list):
        raise ValueError("Dataset must contain documents and cases arrays.")
    for document in documents:
        _require(document, {"document_id": str, "path": str, "category": str, "notes": str})
        if not isinstance(document.get("expected_parse_keywords", []), list):
            raise ValueError("expected_parse_keywords must be a list.")
    for case in cases:
        _require(
            case,
            {
                "case_id": str,
                "document_id": str,
                "question": str,
                "expected_source_keywords": list,
                "expected_answer_keywords": list,
                "notes": str,
            },
        )
    return {"documents": documents, "cases": cases}


def run_group(backend: str, dataset: dict[str, list[dict[str, Any]]], args: argparse.Namespace) -> dict[str, Any]:
    runtime_dir = Path(args.output_dir) / "runtime" / datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S") / backend
    runtime_dir.mkdir(parents=True, exist_ok=True)
    port = args.port if backend == "pypdf" else args.port + 1
    env = _server_env(backend, runtime_dir, args)
    proc, stdout_file, stderr_file = _start_server(args.host, port, runtime_dir, env)
    try:
        base_url = f"http://{args.host}:{port}"
        _wait_for_health(base_url, args.timeout)
        documents = [_process_document(base_url, document, args) for document in dataset["documents"]]
        cases = [_evaluate_case(base_url, case, args, documents) for case in dataset["cases"]]
        return {
            "backend": backend,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "runtime_dir": str(runtime_dir),
            "documents": documents,
            "cases": cases,
            "summary": summarize(documents, cases),
        }
    finally:
        _stop_server(proc)
        stdout_file.close()
        stderr_file.close()


def summarize(documents: list[dict[str, Any]], cases: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "document_count": len(documents),
        "case_count": len(cases),
        "parse_success_rate": _rate(document.get("parse_success") for document in documents),
        "total_chars": sum(document.get("total_chars") or 0 for document in documents),
        "average_non_empty_page_ratio": _avg(document.get("non_empty_page_ratio") for document in documents),
        "average_parse_keyword_coverage": _avg(document.get("parse_keyword_coverage") for document in documents),
        "source_keyword_hit_top_n_rate": _rate(case.get("source_keyword_hit_top_n") for case in cases),
        "rerank_source_hit_rate": _rate(case.get("rerank_source_hit") for case in cases),
        "unable_answer_rate": _rate(case.get("unable_answer") for case in cases),
        "answer_keyword_hit_rate": _rate(case.get("answer_keyword_hit") for case in cases),
        "citation_missing_rate": _rate(case.get("citation_missing") for case in cases),
        "citation_invalid_rate": _rate(case.get("citation_invalid") for case in cases),
        "average_parse_latency_ms": _avg(document.get("parse_latency_ms") for document in documents),
        "average_index_latency_ms": _avg(document.get("index_latency_ms") for document in documents),
        "average_rag_latency_ms": _avg(case.get("rag_latency_ms") for case in cases),
        "total_prompt_tokens": sum(_nested_number(case.get("usage"), ("prompt_tokens",)) or 0 for case in cases),
        "total_completion_tokens": sum(_nested_number(case.get("usage"), ("completion_tokens",)) or 0 for case in cases),
    }


def _process_document(base_url: str, document: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    path = _resolve_path(document["path"])
    record = {
        "document_id": document["document_id"],
        "path": str(path),
        "category": document["category"],
        "notes": document["notes"],
        "parse_success": False,
        "error": None,
    }
    if not path.is_file():
        record["error"] = "PDF_SAMPLE_NOT_FOUND"
        return record

    try:
        with httpx.Client(timeout=args.request_timeout) as client:
            record["stage"] = "upload"
            with path.open("rb") as pdf:
                upload = client.post(
                    f"{base_url}/api/documents/upload",
                    files={"file": (path.name, pdf, "application/pdf")},
                )
            upload.raise_for_status()
            uploaded = upload.json()
            api_document_id = uploaded["document_id"]

            record["stage"] = "parse"
            parse_started = time.perf_counter()
            parsed_response = client.post(f"{base_url}/api/documents/{api_document_id}/parse")
            parse_latency_ms = _elapsed_ms(parse_started)
            parsed_response.raise_for_status()

            record["stage"] = "chunk"
            chunk_started = time.perf_counter()
            chunk_response = client.post(f"{base_url}/api/documents/{api_document_id}/chunk")
            chunk_latency_ms = _elapsed_ms(chunk_started)
            chunk_response.raise_for_status()

            record["stage"] = "index"
            index_started = time.perf_counter()
            index_response = client.post(f"{base_url}/api/documents/{api_document_id}/index")
            index_latency_ms = _elapsed_ms(index_started)
            index_response.raise_for_status()

            record["stage"] = "parsed"
            parsed = client.get(f"{base_url}/api/documents/{api_document_id}/parsed").json()
            pages = parsed.get("pages", [])
            page_texts = [
                page.get("text", "")
                for page in pages
                if isinstance(page, dict) and isinstance(page.get("text"), str)
            ]
            record.update(
                {
                    "api_document_id": api_document_id,
                    "parser": parsed.get("parser"),
                    "parse_success": True,
                    "page_count": parsed.get("page_count"),
                    "total_chars": parsed.get("total_chars"),
                    "non_empty_page_ratio": _safe_ratio(
                        sum(1 for text in page_texts if text.strip()),
                        len(page_texts),
                    ),
                    "parse_keyword_coverage": _keyword_coverage(
                        "\n".join(page_texts),
                        document.get("expected_parse_keywords", []),
                    ),
                    "parse_latency_ms": parse_latency_ms,
                    "chunk_latency_ms": chunk_latency_ms,
                    "index_latency_ms": index_latency_ms,
                    "chunk_count": chunk_response.json().get("chunk_count"),
                    "indexed_chunk_count": index_response.json().get("indexed_chunk_count"),
                    "stage": "done",
                }
            )
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        record["error"] = _error_code(exc)
        record["error_detail"] = _error_detail(exc)
    return record


def _evaluate_case(
    base_url: str,
    case: dict[str, Any],
    args: argparse.Namespace,
    documents: list[dict[str, Any]],
) -> dict[str, Any]:
    ready = {document["document_id"] for document in documents if document.get("parse_success")}
    result = {"case_id": case["case_id"], "document_id": case["document_id"], "error": None}
    if case["document_id"] not in ready:
        result["error"] = "DOCUMENT_NOT_READY"
        return result

    try:
        with httpx.Client(timeout=args.request_timeout) as client:
            retrieval = client.post(
                f"{base_url}/api/retrieval/search",
                json={
                    "query": case["question"],
                    "retrieval_top_n": args.retrieval_top_n,
                    "rerank_top_k": args.rerank_top_k,
                    "use_rerank": True,
                },
            )
            retrieval.raise_for_status()
            retrieval_body = retrieval.json()

            rag_started = time.perf_counter()
            rag = client.post(
                f"{base_url}/api/chat/rag",
                json={
                    "question": case["question"],
                    "history": [],
                    "retrieval_top_n": args.retrieval_top_n,
                    "rerank_top_k": args.rerank_top_k,
                    "use_rerank": True,
                    "use_query_condense": False,
                },
            )
            rag_latency_ms = _elapsed_ms(rag_started)
            rag.raise_for_status()
            rag_body = rag.json()
            warnings = [item for item in rag_body.get("warnings", []) if isinstance(item, str)]

            result.update(
                {
                    "question": case["question"],
                    "source_keyword_hit_top_n": _items_keyword_hit(
                        retrieval_body.get("candidates", []),
                        case["expected_source_keywords"],
                    ),
                    "rerank_source_hit": _items_keyword_hit(
                        retrieval_body.get("reranked_results", []),
                        case["expected_source_keywords"],
                    ),
                    "answer_keyword_hit": _keyword_hit(
                        rag_body.get("answer"),
                        case["expected_answer_keywords"],
                    ),
                    "unable_answer": str(rag_body.get("answer", "")).startswith(UNABLE_ANSWER),
                    "citation_missing": "RAG_ANSWER_MISSING_CITATION" in warnings,
                    "citation_invalid": "RAG_ANSWER_CITATION_INVALID" in warnings,
                    "rag_latency_ms": rag_latency_ms,
                    "api_latency_ms": rag_body.get("latency_ms"),
                    "usage": rag_body.get("usage") if isinstance(rag_body.get("usage"), dict) else None,
                    "warnings": warnings,
                    "source_chunk_ids": [
                        source["chunk_id"]
                        for source in rag_body.get("sources", [])
                        if isinstance(source, dict) and isinstance(source.get("chunk_id"), str)
                    ],
                }
            )
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        result["error"] = _error_code(exc)
    return result


def write_comparison(pypdf: dict[str, Any], visual: dict[str, Any], output_dir: Path) -> None:
    metrics = [
        "parse_success_rate",
        "total_chars",
        "average_non_empty_page_ratio",
        "average_parse_keyword_coverage",
        "source_keyword_hit_top_n_rate",
        "rerank_source_hit_rate",
        "unable_answer_rate",
        "answer_keyword_hit_rate",
        "citation_missing_rate",
        "citation_invalid_rate",
        "average_parse_latency_ms",
        "average_index_latency_ms",
        "average_rag_latency_ms",
        "total_prompt_tokens",
        "total_completion_tokens",
    ]
    lines = [
        "# PDF Parse Backend Comparison",
        "",
        f"- Created at: {datetime.now(timezone.utc).isoformat()}",
        f"- Baseline runtime: `{pypdf['runtime_dir']}`",
        f"- Visual runtime: `{visual['runtime_dir']}`",
        "",
        "| Metric | pypdf | visual |",
        "| --- | ---: | ---: |",
    ]
    for metric in metrics:
        lines.append(
            f"| {metric} | {_fmt(pypdf['summary'].get(metric))} | {_fmt(visual['summary'].get(metric))} |"
        )
    lines.extend(["", f"Verdict: {_verdict(pypdf, visual)}", ""])
    (output_dir / "pdf_parse_backend_comparison.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def _server_env(backend: str, runtime_dir: Path, args: argparse.Namespace) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "PYTHONIOENCODING": "utf-8",
            "MAX_UPLOAD_SIZE_MB": str(args.max_upload_size_mb),
            "PDF_PARSE_BACKEND": backend,
            "UPLOAD_DIR": str(runtime_dir / "uploads"),
            "PARSED_DIR": str(runtime_dir / "parsed"),
            "CHUNKS_DIR": str(runtime_dir / "chunks"),
            "CHROMA_PERSIST_DIR": str(runtime_dir / "chroma"),
            "DOCUMENTS_METADATA_PATH": str(runtime_dir / "documents" / "metadata.json"),
            "CONVERSATION_DB_PATH": str(runtime_dir / "conversations.sqlite3"),
            "RAG_LOGS_PATH": str(runtime_dir / "rag_logs.jsonl"),
        }
    )
    if backend == "visual":
        env.update(
            {
                "VISUAL_PDF_PYTHON": args.visual_pdf_python,
                "VISUAL_PDF_EXTRACT_KIT_DIR": args.visual_pdf_extract_kit_dir,
                "VISUAL_PDF_TIMEOUT_SECONDS": str(args.visual_pdf_timeout_seconds),
            }
        )
    return env


def _start_server(host: str, port: int, runtime_dir: Path, env: dict[str, str]):
    stdout_file = (runtime_dir / "uvicorn.out.log").open("w", encoding="utf-8")
    stderr_file = (runtime_dir / "uvicorn.err.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            host,
            "--port",
            str(port),
        ],
        cwd=BACKEND_DIR,
        env=env,
        stdout=stdout_file,
        stderr=stderr_file,
        text=True,
    )
    return proc, stdout_file, stderr_file


def _stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def _wait_for_health(base_url: str, timeout: float) -> None:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        try:
            if httpx.get(f"{base_url}/health", timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            time.sleep(0.5)
    raise RuntimeError(f"Backend did not become healthy: {base_url}")


def _require(value: Any, schema: dict[str, type]) -> None:
    if not isinstance(value, dict) or any(
        key not in value or not isinstance(value[key], expected)
        for key, expected in schema.items()
    ):
        raise ValueError("Dataset schema is invalid.")


def _resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _keyword_hit(text: Any, keywords: list[str]) -> bool | None:
    if not keywords:
        return None
    value = text if isinstance(text, str) else ""
    return all(keyword in value for keyword in keywords)


def _items_keyword_hit(items: Any, keywords: list[str]) -> bool | None:
    if not keywords:
        return None
    if not isinstance(items, list):
        return False
    return any(_keyword_hit(item.get("text"), keywords) for item in items if isinstance(item, dict))


def _keyword_coverage(text: str, keywords: list[str]) -> float | None:
    if not keywords:
        return None
    return sum(1 for keyword in keywords if keyword in text) / len(keywords)


def _rate(values: Any) -> float | None:
    bools = [value for value in values if isinstance(value, bool)]
    return sum(bools) / len(bools) if bools else None


def _avg(values: Any) -> float | None:
    numbers = [float(value) for value in values if isinstance(value, int | float)]
    return sum(numbers) / len(numbers) if numbers else None


def _safe_ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _elapsed_ms(started: float) -> int:
    return max(0, int((time.perf_counter() - started) * 1000))


def _nested_number(value: Any, path: tuple[str, ...]) -> float | None:
    current = value
    for key in path:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return float(current) if isinstance(current, int | float) else None


def _error_code(exc: Exception) -> str:
    response = getattr(exc, "response", None)
    if response is not None:
        try:
            data = response.json()
            if isinstance(data, dict) and isinstance(data.get("error_code"), str):
                return data["error_code"]
        except ValueError:
            pass
        return f"HTTP_{response.status_code}"
    return type(exc).__name__


def _error_detail(exc: Exception) -> str | None:
    response = getattr(exc, "response", None)
    if response is None:
        return str(exc) or None
    try:
        return response.text[:500]
    except Exception:
        return None


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _verdict(pypdf: dict[str, Any], visual: dict[str, Any]) -> str:
    pypdf_score = pypdf["summary"].get("answer_keyword_hit_rate") or 0
    visual_score = visual["summary"].get("answer_keyword_hit_rate") or 0
    visual_latency = visual["summary"].get("average_parse_latency_ms") or 0
    if visual_score > pypdf_score:
        return "visual improves answer keyword hits; keep it as candidate for visual-heavy PDFs."
    if visual_score == pypdf_score and visual_latency > 0:
        return "visual does not beat pypdf on this dataset; keep pypdf as default."
    return "pypdf wins on this dataset; use visual only when document type requires OCR/layout parsing."


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare pypdf and PDF-Extract-Kit parse backends.")
    parser.add_argument("--dataset", default="evals/pdf_parse_backend_dataset.json")
    parser.add_argument("--output-dir", default="evals/results")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--request-timeout", type=float, default=600.0)
    parser.add_argument("--retrieval-top-n", type=int, default=20)
    parser.add_argument("--rerank-top-k", type=int, default=5)
    parser.add_argument("--max-upload-size-mb", type=int, default=200)
    parser.add_argument("--visual-pdf-python", default=os.getenv("VISUAL_PDF_PYTHON", "python"))
    parser.add_argument("--visual-pdf-extract-kit-dir", default=os.getenv("VISUAL_PDF_EXTRACT_KIT_DIR", ""))
    parser.add_argument(
        "--visual-pdf-timeout-seconds",
        type=int,
        default=int(os.getenv("VISUAL_PDF_TIMEOUT_SECONDS", "900")),
    )
    args = parser.parse_args()

    dataset = validate_dataset(json.loads(_resolve_path(args.dataset).read_text(encoding="utf-8")))
    output_dir = _resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir = str(output_dir)

    results = {
        backend: run_group(backend, dataset, args)
        for backend in ("pypdf", "visual")
    }
    for backend, result in results.items():
        (output_dir / f"pdf_parse_backend_{backend}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    write_comparison(results["pypdf"], results["visual"], output_dir)
    print(f"Wrote comparison results to {output_dir}")


if __name__ == "__main__":
    main()
