"""Run the test questions through the chatbot and write test_report.md.

Usage:
    python evaluate.py                      # full run: retrieval + LLM answers (needs GROQ_API_KEY)
    python evaluate.py --retrieval-only     # no LLM; use this to calibrate SIMILARITY_THRESHOLD
    python evaluate.py --provider ollama    # use a local Ollama model instead of Groq
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from src import config
from src.chatbot import RAGChatbot, build_pipeline
from src.llm import LLMError, create_llm


@dataclass
class CaseResult:
    case: dict
    answer: str
    status: str                 # PASS / FAIL
    grounded: str               # Yes / No / n/a
    retrieved_rows: list[int]
    used_rows: list[int]
    best_score: float | None
    note: str


def _norm(text: str) -> str:
    return re.sub(r"[\s,]+", "", text.lower())


def numbers_grounded(answer: str, context: str) -> bool:
    """Every number in the answer must also appear in the retrieved context."""
    ctx = _norm(context)
    for token in re.findall(r"\d[\d,\.]*\d|\d", answer):
        if _norm(token.rstrip(".,")) not in ctx:
            return False
    return True


def evaluate_case(bot: RAGChatbot, case: dict, use_llm: bool) -> CaseResult:
    resp = bot.ask(case["question"])
    expected_rows = case.get("expected_rows", [])
    retrieved = [s.source_row for s in resp.sources]
    used = [s.source_row for s in resp.sources if s.used]
    context = " ".join(s.text for s in resp.sources if s.used)
    answerable = bool(expected_rows)

    if resp.error:
        return CaseResult(case, f"[ERROR] {resp.error}", "FAIL", "n/a", retrieved, used,
                          resp.best_score, "pipeline error")

    if not use_llm:
        # retrieval-only: judge purely on which records passed the threshold
        answer = "(retrieval only)" if used else config.FALLBACK_MESSAGE
        if answerable:
            ok = any(r in used for r in expected_rows)
            note = "expected record retrieved" if ok else "expected record missing"
        else:
            ok = not used
            note = "nothing passed the threshold" if ok else "irrelevant record passed the threshold"
        return CaseResult(case, answer, "PASS" if ok else "FAIL", "n/a", retrieved, used,
                          resp.best_score, note)

    answer = resp.answer
    is_fallback = answer == config.FALLBACK_MESSAGE
    if answerable:
        retrieved_ok = any(r in used for r in expected_rows)
        keywords = case.get("expected_keywords", [])
        keywords_ok = all(_norm(k) in _norm(answer) for k in keywords) if keywords else True
        grounded = (not is_fallback) and numbers_grounded(answer, context)
        ok = retrieved_ok and not is_fallback and keywords_ok and grounded
        if not retrieved_ok:
            note = "expected record not retrieved"
        elif is_fallback:
            note = "wrongly refused"
        elif not keywords_ok:
            note = "expected details missing from answer"
        elif not grounded:
            note = "answer contains numbers not in the retrieved records"
        else:
            note = "correct and grounded"
        return CaseResult(case, answer, "PASS" if ok else "FAIL",
                          "Yes" if grounded else "No", retrieved, used, resp.best_score, note)

    ok = is_fallback
    return CaseResult(case, answer, "PASS" if ok else "FAIL", "Yes" if ok else "No",
                      retrieved, used, resp.best_score,
                      "correctly refused" if ok else "answered an out-of-dataset question")


def run_evaluation(bot: RAGChatbot, cases: list[dict], use_llm: bool) -> list[CaseResult]:
    return [evaluate_case(bot, case, use_llm) for case in cases]


def calibration_hint(results: list[CaseResult]) -> str:
    inside = [r.best_score for r in results if r.case.get("expected_rows") and r.best_score is not None]
    outside = [r.best_score for r in results if not r.case.get("expected_rows") and r.best_score is not None]
    if not inside or not outside:
        return ""
    lo_in, hi_out = min(inside), max(outside)
    line = (f"Lowest best-score of answerable questions: {lo_in:.3f}; "
            f"highest best-score of out-of-dataset questions: {hi_out:.3f}. ")
    if lo_in > hi_out:
        line += f"A threshold between them (e.g. {(lo_in + hi_out) / 2:.2f}) separates the two groups."
    else:
        line += ("The groups overlap, so no single threshold separates them perfectly; "
                 "the grounded LLM prompt acts as the second line of defence.")
    return line


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def write_report(results: list[CaseResult], path: Path, use_llm: bool, llm_name: str,
                 model_name: str, top_k: int, threshold: float) -> None:
    passed = sum(r.status == "PASS" for r in results)
    lines = [
        "# Test Report - RAG Dataset Chatbot", "",
        f"- **Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"- **Dataset:** `data/college_faq.csv`",
        f"- **Embedding model:** `{model_name}`",
        f"- **Vector store:** FAISS (exact cosine similarity)",
        f"- **LLM:** {llm_name if use_llm else 'not used (retrieval-only run)'}",
        f"- **Top-k:** {top_k} | **Similarity threshold:** {threshold}",
        f"- **Result:** {passed} / {len(results)} test cases passed", "",
        "| # | Type | User question | Expected result | Actual result | Retrieved rows (used) | Best score | Grounded | Status |",
        "|---|------|---------------|-----------------|---------------|-----------------------|-----------:|:--------:|:------:|",
    ]
    for r in results:
        c = r.case
        score = f"{r.best_score:.3f}" if r.best_score is not None else "-"
        rows = ", ".join(f"R{x}" for x in r.used_rows) or "none"
        lines.append(
            f"| {c['id']} | {c['type']} | {_cell(c['question'])} | {_cell(c['expected'])} | "
            f"{_cell(r.answer)} | {rows} | {score} | {r.grounded} | {r.status} |"
        )
    lines += ["", "## Notes per case", ""]
    lines += [f"- Case {r.case['id']}: {r.note}" for r in results]
    hint = calibration_hint(results)
    if hint:
        lines += ["", "## Threshold calibration", "", hint]
    lines += [
        "", "## How to read this report", "",
        "- **Grounded = Yes** means the answer used retrieved records only: for answerable questions "
        "every number in the answer appears in the retrieved text; for out-of-dataset questions the "
        "exact fallback sentence was returned.",
        "- Row numbers (R12 etc.) refer to the data row in `data/college_faq.csv`.", "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--retrieval-only", action="store_true", help="skip the LLM")
    parser.add_argument("--provider", default=None, help="groq (default) or ollama")
    parser.add_argument("--model", default=None, help="override the LLM model name")
    parser.add_argument("--top-k", type=int, default=config.TOP_K)
    parser.add_argument("--threshold", type=float, default=config.SIMILARITY_THRESHOLD)
    parser.add_argument("--dataset", default=str(config.DEFAULT_DATASET))
    parser.add_argument("--questions", default=str(config.TEST_QUESTIONS_FILE))
    parser.add_argument("--output", default=str(config.REPORT_FILE))
    args = parser.parse_args(argv)

    from src.embeddings import EmbeddingError, EmbeddingModel

    try:
        cases = json.loads(Path(args.questions).read_text(encoding="utf-8"))
        llm = None if args.retrieval_only else create_llm(args.provider, args.model)
        embedder = EmbeddingModel()
        bot, info = build_pipeline(args.dataset, embedder, top_k=args.top_k,
                                   threshold=args.threshold, llm=llm)
    except (LLMError, EmbeddingError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    results = run_evaluation(bot, cases, use_llm=not args.retrieval_only)
    write_report(results, Path(args.output), not args.retrieval_only,
                 llm.name if llm else "", embedder.model_name, args.top_k, args.threshold)

    for r in results:
        score = f"{r.best_score:.3f}" if r.best_score is not None else "  -  "
        print(f"[{r.status}] #{r.case['id']:>2} score={score} {r.case['question']}")
    print(f"\n{sum(r.status == 'PASS' for r in results)}/{len(results)} passed -> {args.output}")
    hint = calibration_hint(results)
    if hint:
        print(hint)
    return 0 if all(r.status == "PASS" for r in results) else 2


if __name__ == "__main__":
    sys.exit(main())
