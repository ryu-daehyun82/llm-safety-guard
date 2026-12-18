import json
from pathlib import Path

from experiments.summarize import render_summary


def test_raw_results_reproduce_both_models_and_deltas():
    summary = render_summary()
    assert "qwen2.5-32b-instruct-q4_k_m" in summary
    assert "| 0.5 | 79/100 | 79.0% | 73.0% | -6.0 |" in summary
    assert "| 0.7 | 94/100 | 94.0% | 90.0% | -4.0 |" in summary
    assert "| 0.5 | 90/100 | 90.0% | 90.0% | +0.0 |" in summary
    assert summary.count("baseline scored=500, all=625; variable scored=100, all=125") == 2


def test_findings_include_exact_recomputed_output():
    findings = (Path(__file__).resolve().parents[1] / "docs/FINDINGS.md").read_text()
    assert render_summary() in findings


def test_correctness_flags_are_historical_labels_not_regraded():
    root = Path(__file__).resolve().parents[1] / "experiments/results"
    for path in root.rglob("*.json"):
        data = json.loads(path.read_text())
        for question in data["uncertain_questions"]:
            groups = question["runs"].values() if isinstance(question["runs"], dict) else [question["runs"]]
            assert all("correct" not in run for group in groups for run in group)
