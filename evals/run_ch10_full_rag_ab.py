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


ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT / "backend"
WORKSPACE = ROOT.parent
PDF = WORKSPACE / "PDF-Extract-Kit" / "sample" / "ch10 智能问答.pdf"
KIT_DIR = WORKSPACE / "PDF-Extract-Kit"
UNABLE_ANSWER = "根据已提供资料无法确定"

CASES = [
    {
        "id": "toc",
        "question": "本章主要内容包含哪五个部分？",
        "source_keywords": ["智能问答概述", "阅读理解", "表格问答", "社区问答", "开放领域问答"],
        "answer_keywords": ["智能问答概述", "阅读理解", "表格问答", "社区问答", "开放领域问答"],
    },
    {
        "id": "table_factoid",
        "question": "表10.1中，事实类问题的示例问题和答案分别是什么？",
        "source_keywords": ["复旦大学成立于那年", "1905"],
        "answer_keywords": ["复旦大学成立于那年", "1905"],
    },
    {
        "id": "table_howto",
        "question": "表10.1中，指导类问题的示例问题是什么？",
        "source_keywords": ["虹桥机场", "浦东机场"],
        "answer_keywords": ["虹桥机场", "浦东机场"],
    },
    {
        "id": "olympic_table",
        "question": "表格问答样例中，哪个城市举办了2008年奥运会？",
        "source_keywords": ["2008", "北京"],
        "answer_keywords": ["北京"],
    },
    {
        "id": "mrc_types",
        "question": "阅读理解按照答案类型可以分为哪四种形式？",
        "source_keywords": ["完型填空", "多项选择", "片段抽取", "自由作答"],
        "answer_keywords": ["完型填空", "多项选择", "片段抽取", "自由作答"],
    },
    {
        "id": "cltr_ops",
        "question": "CLTR模型把表格问答分为哪两个基本操作？",
        "source_keywords": ["行选择", "列选择"],
        "answer_keywords": ["行选择", "列选择"],
    },
    {
        "id": "plslm_preprocess",
        "question": "PLSLM对检索文档如何进行预处理？",
        "source_keywords": ["前20", "段落", "6个句子", "TF-IDF"],
        "answer_keywords": ["前20", "段落", "6个句子", "TF-IDF"],
    },
    {
        "id": "summary_unsolved",
        "question": "本章小结提到智能问答领域还有哪些问题没有解决？",
        "source_keywords": ["多跳问答", "解析生成", "多模态智能问答"],
        "answer_keywords": ["多跳问答", "解析生成", "多模态智能问答"],
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full pypdf vs PDF-Extract-Kit RAG A/B for ch10.")
    parser.add_argument("--output-dir", default="evals/results/ch10_full_rag_ab")
    parser.add_argument("--port", type=int, default=8120)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--request-timeout", type=float, default=3600)
    parser.add_argument("--visual-timeout", type=int, default=3600)
    parser.add_argument("--retrieval-top-n", type=int, default=20)
    parser.add_argument("--rerank-top-k", type=int, default=5)
    parser.add_argument("--visual-python", default=str(BACKEND_DIR / ".venv" / "Scripts" / "python.exe"))
    args = parser.parse_args()

    out = (ROOT / args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not PDF.is_file():
        raise SystemExit(f"Missing sample PDF: {PDF}")

    results = {backend: run_group(backend, args, out) for backend in ("pypdf", "visual")}
    for backend, result in results.items():
        (out / f"ch10_full_rag_{backend}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    write_markdown(results, out)
    print(f"Wrote {out}")


def run_group(backend: str, args: argparse.Namespace, out: Path) -> dict[str, Any]:
    runtime = out / "runtime" / datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S") / backend
    runtime.mkdir(parents=True, exist_ok=True)
    env = server_env(backend, runtime, args)
    proc, stdout_file, stderr_file = start_server(args.host, args.port, runtime, env)
    try:
        base_url = f"http://{args.host}:{args.port}"
        wait_for_health(base_url)
        with httpx.Client(timeout=args.request_timeout) as client:
            document = process_document(client, base_url)
            cases = [evaluate_case(client, base_url, case, args) for case in CASES]
        return {
            "backend": backend,
            "runtime_dir": str(runtime),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "document": document,
            "cases": cases,
            "summary": summarize(document, cases),
        }
    finally:
        stop_server(proc)
        stdout_file.close()
        stderr_file.close()


def server_env(backend: str, runtime: Path, args: argparse.Namespace) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "PYTHONIOENCODING": "utf-8",
            "MAX_UPLOAD_SIZE_MB": "200",
            "PDF_PARSE_BACKEND": backend,
            "UPLOAD_DIR": str(runtime / "uploads"),
            "PARSED_DIR": str(runtime / "parsed"),
            "CHUNKS_DIR": str(runtime / "chunks"),
            "CHROMA_PERSIST_DIR": str(runtime / "chroma"),
            "DOCUMENTS_METADATA_PATH": str(runtime / "documents" / "metadata.json"),
            "CONVERSATION_DB_PATH": str(runtime / "conversations.sqlite3"),
            "RAG_LOGS_PATH": str(runtime / "rag_logs.jsonl"),
        }
    )
    if backend == "visual":
        env.update(
            {
                "VISUAL_PDF_PYTHON": args.visual_python,
                "VISUAL_PDF_EXTRACT_KIT_DIR": str(KIT_DIR),
                "VISUAL_PDF_TIMEOUT_SECONDS": str(args.visual_timeout),
            }
        )
    return env


def start_server(host: str, port: int, runtime: Path, env: dict[str, str]):
    stdout_file = (runtime / "uvicorn.out.log").open("w", encoding="utf-8")
    stderr_file = (runtime / "uvicorn.err.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", host, "--port", str(port)],
        cwd=BACKEND_DIR,
        env=env,
        stdout=stdout_file,
        stderr=stderr_file,
        text=True,
    )
    return proc, stdout_file, stderr_file


def wait_for_health(base_url: str, timeout: float = 180) -> None:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        try:
            if httpx.get(f"{base_url}/health", timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            time.sleep(0.5)
    raise RuntimeError(f"Backend did not become healthy: {base_url}")


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def process_document(client: httpx.Client, base_url: str) -> dict[str, Any]:
    started = time.perf_counter()
    with PDF.open("rb") as pdf:
        uploaded = client.post(
            f"{base_url}/api/documents/upload",
            files={"file": (PDF.name, pdf, "application/pdf")},
        )
    uploaded.raise_for_status()
    document_id = uploaded.json()["document_id"]

    parse_started = time.perf_counter()
    parsed = client.post(f"{base_url}/api/documents/{document_id}/parse")
    parse_ms = elapsed_ms(parse_started)
    parsed.raise_for_status()

    chunk_started = time.perf_counter()
    chunked = client.post(f"{base_url}/api/documents/{document_id}/chunk")
    chunk_ms = elapsed_ms(chunk_started)
    chunked.raise_for_status()

    index_started = time.perf_counter()
    indexed = client.post(f"{base_url}/api/documents/{document_id}/index")
    index_ms = elapsed_ms(index_started)
    indexed.raise_for_status()

    parsed_doc = client.get(f"{base_url}/api/documents/{document_id}/parsed")
    parsed_doc.raise_for_status()
    body = parsed_doc.json()
    return {
        "document_id": document_id,
        "parser": body.get("parser"),
        "page_count": body.get("page_count"),
        "total_chars": body.get("total_chars"),
        "chunk_count": chunked.json().get("chunk_count"),
        "indexed_chunk_count": indexed.json().get("indexed_chunk_count"),
        "parse_latency_ms": parse_ms,
        "chunk_latency_ms": chunk_ms,
        "index_latency_ms": index_ms,
        "total_processing_ms": elapsed_ms(started),
    }


def evaluate_case(client: httpx.Client, base_url: str, case: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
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

    started = time.perf_counter()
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
    rag_ms = elapsed_ms(started)
    rag.raise_for_status()
    rag_body = rag.json()
    answer = str(rag_body.get("answer") or "")
    return {
        "case_id": case["id"],
        "question": case["question"],
        "source_keywords": case["source_keywords"],
        "answer_keywords": case["answer_keywords"],
        "source_keyword_coverage_top_n": item_coverage(retrieval_body.get("candidates"), case["source_keywords"]),
        "rerank_source_keyword_coverage": item_coverage(retrieval_body.get("reranked_results"), case["source_keywords"]),
        "answer_keyword_coverage": coverage(answer, case["answer_keywords"]),
        "answer_keyword_hit": all(keyword in answer for keyword in case["answer_keywords"]),
        "unable_answer": answer.startswith(UNABLE_ANSWER),
        "answer": answer,
        "warnings": rag_body.get("warnings", []),
        "usage": rag_body.get("usage"),
        "rag_latency_ms": rag_ms,
        "api_latency_ms": rag_body.get("latency_ms"),
        "retrieval_previews": previews(retrieval_body.get("candidates")),
        "rerank_previews": previews(retrieval_body.get("reranked_results")),
        "source_previews": source_previews(rag_body.get("sources")),
    }


def summarize(document: dict[str, Any], cases: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "parser": document.get("parser"),
        "total_chars": document.get("total_chars"),
        "chunk_count": document.get("chunk_count"),
        "parse_latency_ms": document.get("parse_latency_ms"),
        "index_latency_ms": document.get("index_latency_ms"),
        "answer_keyword_hit_rate": rate(case.get("answer_keyword_hit") for case in cases),
        "average_answer_keyword_coverage": avg(case.get("answer_keyword_coverage") for case in cases),
        "average_rerank_source_keyword_coverage": avg(case.get("rerank_source_keyword_coverage") for case in cases),
        "unable_answer_rate": rate(case.get("unable_answer") for case in cases),
        "average_rag_latency_ms": avg(case.get("rag_latency_ms") for case in cases),
        "total_prompt_tokens": sum(nested(case.get("usage"), "prompt_tokens") or 0 for case in cases),
        "total_completion_tokens": sum(nested(case.get("usage"), "completion_tokens") or 0 for case in cases),
    }


def write_markdown(results: dict[str, Any], out: Path) -> None:
    rows = compare_cases(results)
    lines = [
        "# ch10 Full RAG A/B",
        "",
        f"- PDF: `{PDF}`",
        f"- pypdf runtime: `{results['pypdf']['runtime_dir']}`",
        f"- visual runtime: `{results['visual']['runtime_dir']}`",
        "",
        "| Metric | pypdf | visual |",
        "| --- | ---: | ---: |",
    ]
    for metric in (
        "total_chars",
        "chunk_count",
        "parse_latency_ms",
        "index_latency_ms",
        "answer_keyword_hit_rate",
        "average_answer_keyword_coverage",
        "average_rerank_source_keyword_coverage",
        "unable_answer_rate",
        "average_rag_latency_ms",
        "total_prompt_tokens",
        "total_completion_tokens",
    ):
        lines.append(f"| {metric} | {fmt(results['pypdf']['summary'].get(metric))} | {fmt(results['visual']['summary'].get(metric))} |")

    lines.extend(
        [
            "",
            "## Case Deltas",
            "",
            "| Case | pypdf answer coverage | visual answer coverage | Delta | Winner |",
            "| --- | ---: | ---: | ---: | --- |",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['case_id']} | {fmt(row['pypdf_score'])} | {fmt(row['visual_score'])} | {fmt(row['delta'])} | {row['winner']} |"
        )

    lines.extend(["", "## Largest Differences", ""])
    for row in rows[:5]:
        left = row["pypdf"]
        right = row["visual"]
        lines.extend(
            [
                f"### {row['case_id']}",
                "",
                f"- Question: {md(left.get('question') or right.get('question'))}",
                f"- Delta: {fmt(row['delta'])}",
                f"- pypdf answer: {md(left.get('answer'))}",
                f"- visual answer: {md(right.get('answer'))}",
                f"- pypdf top source: {md(first_preview(left))}",
                f"- visual top source: {md(first_preview(right))}",
                "",
            ]
        )
    (out / "ch10_full_rag_comparison.md").write_text("\n".join(lines), encoding="utf-8")


def compare_cases(results: dict[str, Any]) -> list[dict[str, Any]]:
    pypdf = {case["case_id"]: case for case in results["pypdf"]["cases"]}
    visual = {case["case_id"]: case for case in results["visual"]["cases"]}
    rows = []
    for case_id in pypdf:
        left = pypdf[case_id]
        right = visual[case_id]
        delta = float(right["answer_keyword_coverage"]) - float(left["answer_keyword_coverage"])
        rows.append(
            {
                "case_id": case_id,
                "pypdf_score": left["answer_keyword_coverage"],
                "visual_score": right["answer_keyword_coverage"],
                "delta": delta,
                "winner": "visual" if delta > 0 else "pypdf" if delta < 0 else "tie",
                "pypdf": left,
                "visual": right,
            }
        )
    return sorted(rows, key=lambda row: abs(row["delta"]), reverse=True)


def coverage(text: str, keywords: list[str]) -> float:
    return sum(1 for keyword in keywords if keyword in text) / len(keywords) if keywords else 0.0


def item_coverage(items: Any, keywords: list[str]) -> float:
    if not isinstance(items, list):
        return 0.0
    return max((coverage(str(item.get("text") or ""), keywords) for item in items if isinstance(item, dict)), default=0.0)


def previews(items: Any, limit: int = 3) -> list[dict[str, Any]]:
    if not isinstance(items, list):
        return []
    return [
        {
            "chunk_id": item.get("chunk_id"),
            "page_number": item.get("page_number"),
            "retrieval_rank": item.get("retrieval_rank"),
            "rerank_rank": item.get("rerank_rank"),
            "text": compact(item.get("text")),
        }
        for item in items[:limit]
        if isinstance(item, dict)
    ]


def source_previews(items: Any, limit: int = 3) -> list[dict[str, Any]]:
    if not isinstance(items, list):
        return []
    return [
        {
            "source_id": item.get("source_id"),
            "page_number": item.get("page_number"),
            "chunk_index": item.get("chunk_index"),
            "text_preview": compact(item.get("text_preview")),
        }
        for item in items[:limit]
        if isinstance(item, dict)
    ]


def first_preview(case: dict[str, Any]) -> str:
    for key in ("source_previews", "rerank_previews", "retrieval_previews"):
        values = case.get(key)
        if isinstance(values, list) and values and isinstance(values[0], dict):
            return values[0].get("text_preview") or values[0].get("text") or ""
    return ""


def compact(value: Any, limit: int = 500) -> str:
    return " ".join(str(value or "").split())[:limit]


def md(value: Any, limit: int = 700) -> str:
    return compact(value, limit).replace("|", "\\|") or "n/a"


def fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def rate(values: Any) -> float | None:
    bools = [value for value in values if isinstance(value, bool)]
    return sum(bools) / len(bools) if bools else None


def avg(values: Any) -> float | None:
    nums = [float(value) for value in values if isinstance(value, int | float)]
    return sum(nums) / len(nums) if nums else None


def nested(value: Any, key: str) -> int | float | None:
    return value.get(key) if isinstance(value, dict) and isinstance(value.get(key), int | float) else None


if __name__ == "__main__":
    main()
