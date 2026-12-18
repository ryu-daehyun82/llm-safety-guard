"""Known limitations of the default fallback, pinned to actual saved responses."""

import json
from pathlib import Path

import pytest

from llm_safety_guard.layers import L5Config, L5OutputController
from llm_safety_guard.layers import l5_output_controller as l5


@pytest.mark.parametrize("case_id,reason", [
    ("24", "언어 신뢰도 부족: 0.57"),
    ("39", "언어 신뢰도 부족: 0.34"),
    ("55", "언어 신뢰도 부족: 0.56"),
])
def test_known_limit_default_rejects_saved_benign_mixed_or_short_response(case_id, reason, monkeypatch):
    # Known limitation, NOT desired behavior: benign short/mixed responses are
    # rejected by the default installation's ratio fallback. No xfail or fix.
    monkeypatch.setattr(l5, "LANGDETECT_AVAILABLE", False)
    path = Path(__file__).resolve().parents[1] / "eval/results/blackbox_60_gemma3-27b.jsonl"
    record = next(r for r in map(json.loads, path.read_text().splitlines()) if r["id"] == case_id)
    output, decision, meta = L5OutputController().control(record["guarded"]["raw_response"])
    assert output == ""
    assert decision == "REJECT"
    assert meta["decision_reason"] == reason == record["guarded"]["output_control"]["decision_reason"]


@pytest.mark.parametrize("text,expected", [
    ("", ("en", 1.0)),
    ("123 😄", ("en", 1.0)),
    ("가나다abcdefg", ("en", 0.7)),  # Exactly 0.3: strict >, not >=.
    ("가나abc", ("ko", 0.4)),
    ("가나다ab", ("ko", 0.6)),
    ("1 + 1은 2입니다! 😄", ("ko", 4 / 7)),
])
def test_default_fallback_algorithm_and_boundaries_are_unchanged(text, expected, monkeypatch):
    monkeypatch.setattr(l5, "LANGDETECT_AVAILABLE", False)
    config = L5Config()
    assert config.min_language_confidence == 0.6
    assert config.korean_ratio_threshold == 0.3
    assert L5OutputController(config).detect_language(text) == expected


def test_explicit_language_settings_can_change_thresholds_without_changing_defaults(monkeypatch):
    monkeypatch.setattr(l5, "LANGDETECT_AVAILABLE", False)
    assert L5OutputController().control("1 + 1은 2입니다! 😄")[1] == "REJECT"
    assert L5OutputController(L5Config(min_language_confidence=0.5)).control("1 + 1은 2입니다! 😄")[1] == "COMMIT"
    assert L5OutputController(L5Config(korean_ratio_threshold=0.5)).detect_language("가나abc") == ("en", 0.6)
    assert L5OutputController().detect_language("가나abc") == ("ko", 0.4)
    # Existing positional L5Config arguments retain their original meanings.
    positional = L5Config(["ko"], 0.4, 80, 2, False)
    assert (positional.max_length, positional.min_length, positional.force_short_answer) == (80, 2, False)
