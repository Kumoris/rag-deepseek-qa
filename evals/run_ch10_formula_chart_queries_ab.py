from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import httpx

from run_ch10_full_rag_ab import (
    ROOT,
    evaluate_case,
    start_server,
    stop_server,
    wait_for_health,
)


OUT = ROOT / "evals" / "results" / "ch10_full_rag_ab"
RUNTIMES = {
    "pypdf": OUT / "runtime" / "20260706105558" / "pypdf",
    "visual": OUT / "runtime" / "20260706110054" / "visual",
}
CASES = [
    {
        "id": "formula_spanbert_loss",
        "question": "SpanBERT例子中，football对应的损失函数是什么？",
        "source_keywords": ["football", "mathcal", "log", "x_{7}", "x_{4}", "x_{9}", "p_{3}"],
        "answer_keywords": ["football", "log", "x_{7}", "x_{4}", "x_{9}", "p_{3}"],
    },
    {
        "id": "formula_cltr_probability",
        "question": "CLTR模型中，行列交互模型如何计算行和列包含答案的概率？请写出相关公式。",
        "source_keywords": ["H_{r", "H_{c", "BERT", "P_{r", "P_{c", "Binary"],
        "answer_keywords": ["H", "BERT", "P", "Binary"],
    },
    {
        "id": "formula_bm25",
        "question": "BM25如何计算两个问题Q1和Q2的相似度？请列出核心公式。",
        "source_keywords": ["f_{B M25}", "freq", "IDF", "BM25", "Q_{1}", "Q_{2}"],
        "answer_keywords": ["BM25", "freq", "IDF", "Q"],
    },
    {
        "id": "formula_esim_local_inference",
        "question": "ESIM局部推断模块中，e_ij、hat h以及m1/m2是如何计算的？",
        "source_keywords": ["e_{i j}", "hat", "exp", "m_{1}", "m_{2}"],
        "answer_keywords": ["e", "hat", "m", "h"],
    },
    {
        "id": "chart_olympic_columns",
        "question": "表格问答样例的奥运会表格中列名有哪些？",
        "source_keywords": ["Year", "City", "Country", "Nations"],
        "answer_keywords": ["Year", "City", "Country", "Nations"],
    },
]


def main() -> None:
    args = SimpleNamespace(retrieval_top_n=20, rerank_top_k=5, request_timeout=600)
    results = {backend: run_backend(backend, runtime, args) for backend, runtime in RUNTIMES.items()}
    (OUT / "ch10_formula_chart_queries.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_markdown(results)
    print(f"Wrote {OUT / 'ch10_formula_chart_queries.md'}")


def run_backend(backend: str, runtime: Path, args: SimpleNamespace) -> dict:
    proc, stdout_file, stderr_file = start_server("127.0.0.1", 8124, runtime, env_for(backend, runtime))
    try:
        base_url = "http://127.0.0.1:8124"
        wait_for_health(base_url)
        with httpx.Client(timeout=args.request_timeout) as client:
            cases = [evaluate_case(client, base_url, case, args) for case in CASES]
        return {"runtime_dir": str(runtime), "cases": cases}
    finally:
        stop_server(proc)
        stdout_file.close()
        stderr_file.close()


def env_for(backend: str, runtime: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "PYTHONIOENCODING": "utf-8",
            "PDF_PARSE_BACKEND": backend,
            "UPLOAD_DIR": str(runtime / "uploads"),
            "PARSED_DIR": str(runtime / "parsed"),
            "CHUNKS_DIR": str(runtime / "chunks"),
            "CHROMA_PERSIST_DIR": str(runtime / "chroma"),
            "DOCUMENTS_METADATA_PATH": str(runtime / "documents" / "metadata.json"),
            "CONVERSATION_DB_PATH": str(runtime / "conversations.sqlite3"),
            "RAG_LOGS_PATH": str(runtime / f"rag_logs_formula_chart_{backend}.jsonl"),
        }
    )
    return env


def write_markdown(results: dict) -> None:
    lines = [
        "# ch10 Formula / Chart Query A/B",
        "",
        "| Case | pypdf coverage | visual coverage | Winner |",
        "| --- | ---: | ---: | --- |",
    ]
    for left, right in zip(results["pypdf"]["cases"], results["visual"]["cases"]):
        delta = right["answer_keyword_coverage"] - left["answer_keyword_coverage"]
        winner = "visual" if delta > 0 else "pypdf" if delta < 0 else "tie"
        lines.append(
            f"| {left['case_id']} | {left['answer_keyword_coverage']:.3f} | "
            f"{right['answer_keyword_coverage']:.3f} | {winner} |"
        )
    for left, right in zip(results["pypdf"]["cases"], results["visual"]["cases"]):
        lines.extend(
            [
                "",
                f"## {left['case_id']}",
                "",
                f"- Question: {left['question']}",
                f"- pypdf answer: {one_line(left['answer'])}",
                f"- visual answer: {one_line(right['answer'])}",
                f"- pypdf source: {one_line(first_source(left))}",
                f"- visual source: {one_line(first_source(right))}",
            ]
        )
    (OUT / "ch10_formula_chart_queries.md").write_text("\n".join(lines), encoding="utf-8")


def first_source(case: dict) -> str:
    values = case.get("source_previews") or case.get("rerank_previews") or []
    if not values or not isinstance(values[0], dict):
        return ""
    return values[0].get("text_preview") or values[0].get("text") or ""


def one_line(value: str) -> str:
    return " ".join(str(value).split()).replace("|", "\\|")[:1200]


if __name__ == "__main__":
    main()
