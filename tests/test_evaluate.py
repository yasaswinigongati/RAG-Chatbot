"""Checks the evaluation harness itself (offline, fake embedder + scripted LLM)."""

from __future__ import annotations

import json

from evaluate import calibration_hint, numbers_grounded, run_evaluation, write_report
from src import config
from src.chatbot import build_pipeline
from src.config import TEST_QUESTIONS_FILE
from tests.conftest import MockLLM


def test_numbers_grounded():
    ctx = "The B.Tech tuition fee is Rs. 1,20,000 per year."
    assert numbers_grounded("It costs Rs. 1,20,000 per year.", ctx)
    assert not numbers_grounded("It costs Rs. 99,000 per year.", ctx)


def test_test_questions_file_is_valid_and_large_enough():
    cases = json.loads(TEST_QUESTIONS_FILE.read_text(encoding="utf-8"))
    assert len(cases) >= 10
    assert {c["type"] for c in cases} >= {"Factual", "Paraphrased", "Out-of-dataset"}
    assert len({c["id"] for c in cases}) == len(cases)


def test_report_generation(tmp_path, embedder, dataset_path):
    cases = json.loads(TEST_QUESTIONS_FILE.read_text(encoding="utf-8"))
    llm = MockLLM(config.FALLBACK_MESSAGE)
    bot, _ = build_pipeline(dataset_path, embedder, index_dir=tmp_path, llm=llm, threshold=0.3)
    results = run_evaluation(bot, cases, use_llm=True)
    assert len(results) == len(cases)
    # out-of-dataset cases must pass when the bot refuses
    assert all(r.status == "PASS" for r in results if not r.case["expected_rows"])
    out = tmp_path / "report.md"
    write_report(results, out, True, llm.name, embedder.model_name, 3, 0.3)
    text = out.read_text(encoding="utf-8")
    assert "| # | Type | User question" in text and text.count("\n| ") >= len(cases)
    assert isinstance(calibration_hint(results), str)


def test_retrieval_only_mode(tmp_path, embedder, dataset_path):
    cases = json.loads(TEST_QUESTIONS_FILE.read_text(encoding="utf-8"))
    bot, _ = build_pipeline(dataset_path, embedder, index_dir=tmp_path, threshold=0.3)
    results = run_evaluation(bot, cases, use_llm=False)
    assert all(r.grounded == "n/a" for r in results)
