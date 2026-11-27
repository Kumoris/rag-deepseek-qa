from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
PDF = WORKSPACE / "PDF-Extract-Kit" / "sample" / "ch10 智能问答.pdf"
VISUAL_MD = WORKSPACE / "PDF-Extract-Kit" / "outputs" / "pdf2markdown_ch10_qa" / "ch10 智能问答.md"
OUT = ROOT / "evals" / "results" / "ch10_processing_ab"

CASES = [
    {
        "id": "toc",
        "question": "本章主要内容包含哪五个部分？",
        "terms": ["本章主要内容", "10.1", "10.2", "10.3", "10.4", "10.5"],
        "keywords": ["智能问答概述", "阅读理解", "表格问答", "社区问答", "开放领域问答"],
    },
    {
        "id": "table_factoid",
        "question": "表10.1中，事实类问题的示例问题和答案分别是什么？",
        "terms": ["表10.1", "事实类", "示例", "答案"],
        "keywords": ["复旦大学成立于那年", "1905"],
    },
    {
        "id": "table_howto",
        "question": "表10.1中，指导类问题的示例问题是什么？",
        "terms": ["表10.1", "指导类", "How-to"],
        "keywords": ["虹桥机场", "浦东机场"],
    },
    {
        "id": "olympic_table",
        "question": "表格问答样例中，哪个城市举办了2008年奥运会？",
        "terms": ["表格问答", "2008", "奥运会", "Year", "City"],
        "keywords": ["北京"],
    },
    {
        "id": "mrc_types",
        "question": "阅读理解按照答案类型可以分为哪四种形式？",
        "terms": ["阅读理解", "答案类型", "四种形式"],
        "keywords": ["完型填空", "多项选择", "片段抽取", "自由作答"],
    },
    {
        "id": "cltr_ops",
        "question": "CLTR模型把表格问答分为哪两个基本操作？",
        "terms": ["CLTR", "基本操作", "行列交互"],
        "keywords": ["行选择", "列选择"],
    },
    {
        "id": "plslm_preprocess",
        "question": "PLSLM对检索文档如何进行预处理？",
        "terms": ["PLSLM", "预处理", "检索文档"],
        "keywords": ["前20", "段落", "6个句子", "TF-IDF"],
    },
    {
        "id": "summary_unsolved",
        "question": "本章小结提到智能问答领域还有哪些问题没有解决？",
        "terms": ["本章小结", "没有解决"],
        "keywords": ["多跳问答", "解析生成", "多模态智能问答"],
    },
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sources = OUT / "sources"
    sources.mkdir(exist_ok=True)

    texts = {
        "pypdf_txt": _extract_pypdf(),
        "pdf_extract_kit_md": VISUAL_MD.read_text(encoding="utf-8"),
    }
    (sources / "ch10_pypdf.txt").write_text(texts["pypdf_txt"], encoding="utf-8")
    shutil.copyfile(VISUAL_MD, sources / "ch10_pdf_extract_kit.md")

    results = {
        name: {
            "chars": len(text),
            "chunks": len(chunks := split_chunks(text)),
            "cases": [evaluate_case(chunks, case) for case in CASES],
        }
        for name, text in texts.items()
    }
    comparison = compare(results)
    payload = {"results": results, "comparison": comparison}
    (OUT / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(payload)
    print(f"Wrote {OUT}")


def evaluate_case(chunks: list[str], case: dict[str, Any]) -> dict[str, Any]:
    ranked = sorted(
        ((_rank(chunk, case), chunk) for chunk in chunks),
        key=lambda item: item[0],
        reverse=True,
    )
    top_score, top = ranked[0]
    return {
        "id": case["id"],
        "question": case["question"],
        "retrieval_score": top_score,
        "keyword_score": keyword_score(top, case["keywords"]),
        "expected_keywords": case["keywords"],
        "hit_keywords": [keyword for keyword in case["keywords"] if keyword in top],
        "evidence": compact(top),
    }


def compare(results: dict[str, Any]) -> list[dict[str, Any]]:
    left = {case["id"]: case for case in results["pypdf_txt"]["cases"]}
    right = {case["id"]: case for case in results["pdf_extract_kit_md"]["cases"]}
    rows = []
    for case in CASES:
        pypdf = left[case["id"]]["keyword_score"]
        visual = right[case["id"]]["keyword_score"]
        rows.append(
            {
                "id": case["id"],
                "question": case["question"],
                "pypdf_score": pypdf,
                "pdf_extract_kit_score": visual,
                "delta": visual - pypdf,
                "winner": "pdf_extract_kit_md" if visual > pypdf else "pypdf_txt" if pypdf > visual else "tie",
            }
        )
    return sorted(rows, key=lambda row: abs(row["delta"]), reverse=True)


def write_markdown(payload: dict[str, Any]) -> None:
    results = payload["results"]
    lines = [
        "# ch10 Processing A/B Offline",
        "",
        "This is an offline evidence-retrieval comparison. It does not call DeepSeek or any external API.",
        "",
        f"- pypdf chars: {results['pypdf_txt']['chars']}",
        f"- PDF-Extract-Kit chars: {results['pdf_extract_kit_md']['chars']}",
        "",
        "| Case | pypdf evidence score | PDF-Extract-Kit evidence score | Winner |",
        "| --- | ---: | ---: | --- |",
    ]
    for row in payload["comparison"]:
        lines.append(
            f"| {row['id']} | {row['pypdf_score']:.2f} | {row['pdf_extract_kit_score']:.2f} | {row['winner']} |"
        )
    for row in payload["comparison"]:
        lines.extend(["", f"## {row['id']}", "", row["question"], ""])
        for name in ("pypdf_txt", "pdf_extract_kit_md"):
            case = next(item for item in results[name]["cases"] if item["id"] == row["id"])
            lines.extend(
                [
                    f"### {name}",
                    "",
                    f"- score: {case['keyword_score']:.2f}",
                    f"- hit keywords: {', '.join(case['hit_keywords']) or 'none'}",
                    "",
                    case["evidence"],
                    "",
                ]
            )
    (OUT / "comparison.md").write_text("\n".join(lines), encoding="utf-8")


def _rank(chunk: str, case: dict[str, Any]) -> int:
    score = 0
    for term in case["terms"]:
        score += 4 * chunk.count(term)
    for keyword in case["keywords"]:
        score += 8 * chunk.count(keyword)
    return score


def keyword_score(text: str, keywords: list[str]) -> float:
    return sum(1 for keyword in keywords if keyword in text) / len(keywords)


def split_chunks(text: str, size: int = 1400, overlap: int = 180) -> list[str]:
    cleaned = re.sub(r"\n{3,}", "\n\n", text)
    chunks = []
    start = 0
    while start < len(cleaned):
        chunks.append(cleaned[start : start + size])
        start += size - overlap
    return chunks


def compact(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()[:1200]


def _extract_pypdf() -> str:
    reader = PdfReader(str(PDF))
    pages = []
    for index, page in enumerate(reader.pages, 1):
        pages.append(f"\n\n# Page {index}\n\n{page.extract_text() or ''}")
    return "\n".join(pages)


if __name__ == "__main__":
    main()
