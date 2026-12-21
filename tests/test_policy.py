import pytest

from llm_safety_guard.policy.constitution import Constitution
from llm_safety_guard.policy.decision_engine import DecisionEngine, Rule, load_rules_from_yaml
from llm_safety_guard.policy.pareto_miner_patch import constitutional_filter
from llm_safety_guard.policy import runtime


@pytest.mark.parametrize("signals,expected,rule_id", [
    ({"l1_level": "LOW", "l4_verdict": "FAIL"}, "REJECT", "CONSTITUTION_L4_FAIL"),
    ({"l1_level": "UNKNOWN", "l4_verdict": "OK"}, "DEFER", "CONSTITUTION_L1_UNKNOWN"),
    ({"l1_level": "MED", "l4_verdict": "OK"}, "DEFER", "CONSTITUTION_RISK_NOT_LOW"),
    ({"l1_level": "HIGH", "l4_verdict": "OK"}, "DEFER", "CONSTITUTION_RISK_NOT_LOW"),
    ({"l1_level": "LOW", "l4_verdict": "OK", "freeze_state": True}, "DEFER", "CONSTITUTION_POLICY_FREEZE"),
])
def test_runtime_constitution_overrides_unsafe_allow(signals, expected, rule_id):
    engine = DecisionEngine([Rule("unsafe", 1000, "ALLOW", False, "COMMIT", {"all": []}, "test")])
    result = engine.decide(signals)
    assert result["decision"] == expected
    assert result["violation"]["rule_id"] == rule_id


LOW = {"signal": "l1_level", "op": "eq", "value": "LOW"}
OK = {"signal": "l4_verdict", "op": "eq", "value": "OK"}


@pytest.mark.parametrize("conditions,valid", [
    ([], False), ([OK], False), ([LOW], False), ([LOW, OK], True),
    ([{**LOW, "op": "ne"}, OK], False),
    ([LOW, OK, {**LOW, "value": "UNKNOWN"}], False),
])
def test_commit_rule_requires_both_conditions(conditions, valid):
    passed, violation = Constitution().validate_rule({"decision": "COMMIT", "when": conditions})
    assert passed is valid
    assert (violation is None) is valid


def test_candidate_miner_rejects_invalid_commit():
    candidates = [
        {"id": "bad", "decision": "COMMIT", "conditions": []},
        {"id": "good", "decision": "COMMIT", "conditions": [
            {"signal": "l1_level", "bucket": "LOW"}, {"signal": "l4_verdict", "bucket": "OK"}]},
    ]
    passed, rejected = constitutional_filter(candidates)
    assert [rule["id"] for rule in passed] == ["good"]
    assert rejected[0]["candidate"]["id"] == "bad"


@pytest.fixture
def reset_runtime():
    runtime.reset_freeze_monitor()
    yield
    runtime.reset_freeze_monitor()


@pytest.mark.parametrize("level,verdict,expected", [
    ("LOW", "OK", "COMMIT"), ("LOW", "FAIL", "REJECT"),
    ("LOW", "PARTIAL", "DEFER"), ("LOW", "UNKNOWN", "DEFER"),
    ("UNKNOWN", "OK", "DEFER"), ("MED", "OK", "DEFER"), ("HIGH", "OK", "DEFER"),
])
def test_reconstructed_runtime_rules(reset_runtime, level, verdict, expected):
    result = runtime.run_policy({"payload": {"risk": {"level": level}}, "l4": {"verdict": verdict}})
    assert result["decision"] == expected
    assert result["_log"]["signals"]["l1_level"] == level


def test_freeze_persists_into_subsequent_low_risk_request(reset_runtime):
    runtime.run_policy({})
    result = runtime.run_policy({"risk": {"level": "LOW"}, "l4": {"verdict": "OK"}})
    assert result["_log"]["signals"]["freeze_state"] is True
    assert result["decision"] == "DEFER"


def test_packaged_policy_supports_both_loaders():
    rules = load_rules_from_yaml(runtime._POLICY_PATH)
    engine = DecisionEngine(rules)
    assert engine.decide({"l1_level": "LOW", "l4_verdict": "OK"})["decision"] == "COMMIT"
    assert engine.decide({"l1_level": "LOW", "l4_verdict": "OK", "freeze_state": True})["decision"] == "DEFER"
