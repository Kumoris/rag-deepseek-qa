from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import httpx

from run_ch10_full_rag_ab import (
    BACKEND_DIR,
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
        "id": "table_yesno",
        "question": "表10.1中，是非类问题的示例问题和答案分别是什么？",
        "source_keywords": ["复旦大学在上海吗", "是"],
        "answer_keywords": ["复旦大学在上海吗", "是"],
    },
    {
        "id": "table_definition",
        "question": "表10.1中，定义类问题的示例问题和答案分别是什么？",
        "source_keywords": ["什么是自然语言处理", "实现人与计算机之间用自然语言进行有效通信"],
        "answer_keywords": ["什么是自然语言处理", "实现人与计算机之间用自然语言进行有效通信"],
    },
]


def main() -> None:
    args = SimpleNamespace(retrieval_top_n=20, rerank_top_k=5, request_timeout=600)
    results = {backend: run_backend(backend, runtime, args) for backend, runtime in RUNTIMES.items()}
    (OUT / "ch10_extra_queries.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_markdown(results)
    print(f"Wrote {OUT / 'ch10_extra_queries.md'}")


def run_backend(backend: str, runtime: Path, args: SimpleNamespace) -> dict:
    proc, stdout_file, stderr_file = start_server("127.0.0.1", 8122, runtime, env_for(backend, runtime))
    try:
        base_url = "http://127.0.0.1:8122"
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
            "RAG_LOGS_PATH": str(runtime / "rag_logs_extra.jsonl"),
        }
    )
    return env


def write_markdown(results: dict) -> None:
    lines = [
        "# ch10 Extra Query A/B",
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
            ]
        )
    (OUT / "ch10_extra_queries.md").write_text("\n".join(lines), encoding="utf-8")


def one_line(value: str) -> str:
    return " ".join(str(value).split()).replace("|", "\\|")


if __name__ == "__main__":
    main()
