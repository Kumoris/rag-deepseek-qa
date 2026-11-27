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
        "id": "fig10_2_kb_how_built",
        "question": "图10.2中，知识库是怎么得到的？",
        "source_keywords": ["网页库", "结构化", "信息抽取", "知识库"],
        "answer_keywords": ["网页库", "结构化", "信息抽取", "知识库"],
    },
    {
        "id": "fig10_2_external_inputs_sources",
        "question": "图10.2中，整个系统的外部输入和信息源是什么？",
        "source_keywords": ["问题", "网页库", "知识库"],
        "answer_keywords": ["问题", "网页库", "知识库"],
    },
    {
        "id": "fig10_2_candidate_answers",
        "question": "图10.2中，待选答案抽取及合并这一步中的待选答案是什么？",
        "source_keywords": ["待选答案抽取及合并", "答案", "网页库", "知识库"],
        "answer_keywords": ["待选答案抽取及合并", "答案", "网页库", "知识库"],
    },
]


def main() -> None:
    args = SimpleNamespace(retrieval_top_n=20, rerank_top_k=5, request_timeout=600)
    results = {backend: run_backend(backend, runtime, args) for backend, runtime in RUNTIMES.items()}
    (OUT / "ch10_fig10_2_queries.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_markdown(results)
    print(f"Wrote {OUT / 'ch10_fig10_2_queries.md'}")


def run_backend(backend: str, runtime: Path, args: SimpleNamespace) -> dict:
    proc, stdout_file, stderr_file = start_server("127.0.0.1", 8126, runtime, env_for(backend, runtime))
    try:
        base_url = "http://127.0.0.1:8126"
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
            "RAG_LOGS_PATH": str(runtime / f"rag_logs_fig10_2_{backend}.jsonl"),
        }
    )
    return env


def write_markdown(results: dict) -> None:
    lines = [
        "# ch10 Fig 10.2 Query A/B",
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
    (OUT / "ch10_fig10_2_queries.md").write_text("\n".join(lines), encoding="utf-8")


def first_source(case: dict) -> str:
    values = case.get("source_previews") or case.get("rerank_previews") or []
    if not values or not isinstance(values[0], dict):
        return ""
    return values[0].get("text_preview") or values[0].get("text") or ""


def one_line(value: str) -> str:
    return " ".join(str(value).split()).replace("|", "\\|")[:1200]


if __name__ == "__main__":
    main()
