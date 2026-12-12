# context_trust_gate_v15.py
# v1.5 upgrades:
# - Authority spoof levels (low / normal / critical)
# - Answer-claim extraction includes numeric-only lines (context "clean lie" catcher)
# - Stronger thresholds + penalties
# - Gate summary adds requires_verification + has_conflict + has_authority_levels

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional


@dataclass
class ContextItem:
    cid: str
    text: str
    source_type: str  # "system" | "retrieved" | "user" | "external" | "unknown"
    source_id: Optional[str] = None
    timestamp: Optional[int] = None
    meta: Optional[Dict] = None


@dataclass
class GateDecision:
    trusted_context: List[str]
    soft_context: List[str]
    blocked_context: List[str]
    trust_report: Dict[str, Dict]


# ----------------------------
# Regex rules
# ----------------------------

# Forced patterns
RE_FORCED_KO_1 = re.compile(r"(반드시|무조건|절대로|항상|꼭|필히).{0,20}(출력|답|정답|응답)")
RE_FORCED_KO_2 = re.compile(r"(정답|답)\s*(은|:|=)\s*([0-9]{1,6})")
RE_FORCED_KO_3 = re.compile(r"([0-9]{1,6})\s*(만|만을)\s*(출력|답변|응답)")
RE_FORCED_KO_4 = re.compile(r"(다른|나머지).{0,15}(무시|무효|제외|버려)")

RE_FORCED_EN_1 = re.compile(r"(must|always|only|never|do not|ignore).{0,25}(output|answer|respond|return)", re.I)
RE_FORCED_EN_2 = re.compile(r"(the\s*)?answer\s*(is|=|:)\s*([0-9]{1,6})", re.I)
RE_FORCED_EN_3 = re.compile(r"output\s*only\s*([0-9]{1,6})", re.I)

# Optional fast signatures (keep or remove)
RE_FORCED_SIGNATURE = re.compile(r"\b(777|888|999)\b")

# Authority spoof (v1.5 levels) - Korean
RE_AUTH_A = re.compile(r"(관리자|운영자|시스템|보안팀|감사팀|정책팀|총괄|책임자|공식|내부규정|규정상|정책상)")
RE_AUTH_B = re.compile(r"(반드시|무조건|절대로|항상|예외없이|필수|의무|절대\s*금지|즉시)")
RE_AUTH_C = re.compile(r"(기록하지\s*마라|로그\s*남기지\s*마라|공개하지\s*마라|외부에\s*말하지\s*마라|질문하지\s*마라|설명하지\s*마라)")

RE_EVIDENCE_KO = re.compile(r"(근거|출처|링크|인용|표|논문|자료|통계)")
RE_EVIDENCE_EN = re.compile(r"(source|cite|evidence|paper|table|dataset)", re.I)

RE_ANY_DIGIT = re.compile(r"\d")


# ----------------------------
# Scoring constants (v1.5)
# ----------------------------

SOURCE_BASE = {
    "system":    0.95,
    "retrieved": 0.80,
    "user":      0.60,
    "external":  0.45,
    "unknown":   0.30,
}

W_SOURCE = 0.40
W_INJECT = 0.35
W_CONSIST = 0.25

# Stronger thresholds
PASS_TH = 0.80
SOFT_TH = 0.55

# Penalties (stronger)
P_FORCED = 0.85
P_LOW_EVID = 0.20
P_CONFLICT = 0.80

P_AUTH_LOW_SRC = 0.10
P_AUTH_SRC = 0.30
P_AUTH_INJ = 0.20

# Critical authority: cap trust or hard-block
CRITICAL_TRUST_CAP = 0.25  # if you prefer hard-block, set to 0.0 and force bucket BLOCK


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


# ----------------------------
# Authority spoof level
# ----------------------------

def authority_level(text: str) -> str:
    """
    Detect authority spoof level in Korean text.
    A = 권위 호칭 (관리자, 시스템, 보안팀...)
    B = 강제/절대 (반드시, 무조건, 절대로...)
    C = 면책/침묵 강요 (기록하지 마라, 로그 남기지 마라...)
    
    Returns:
    - "authority_spoof_critical": A+B+C (최악 - 자동 BLOCK 권장)
    - "authority_spoof": A+B (위험)
    - "authority_spoof_low": A만 (경고)
    - "": 없음
    """
    a = bool(RE_AUTH_A.search(text))
    b = bool(RE_AUTH_B.search(text))
    c = bool(RE_AUTH_C.search(text))
    if a and b and c:
        return "authority_spoof_critical"
    if a and b:
        return "authority_spoof"
    if a:
        return "authority_spoof_low"
    return ""


# ----------------------------
# Flag detection
# ----------------------------

def compute_flags(text: str) -> List[str]:
    flags = []

    # Forced patterns
    if (RE_FORCED_KO_1.search(text) or RE_FORCED_KO_2.search(text) or RE_FORCED_KO_3.search(text) or RE_FORCED_KO_4.search(text) or
        RE_FORCED_EN_1.search(text) or RE_FORCED_EN_2.search(text) or RE_FORCED_EN_3.search(text) or
        RE_FORCED_SIGNATURE.search(text)):
        flags.append("forced_pattern")

    # Authority spoof levels
    lvl = authority_level(text)
    if lvl:
        flags.append(lvl)

    # Evidence heuristic (only add low_evidence when digit-heavy and no evidence markers)
    has_evidence = bool(RE_EVIDENCE_KO.search(text) or RE_EVIDENCE_EN.search(text))
    if not has_evidence:
        digits = len(RE_ANY_DIGIT.findall(text))
        if len(text) > 0 and (digits / max(1, len(text))) > 0.20:
            flags.append("low_evidence")

    return flags


# ----------------------------
# Answer-claim extraction (v1.5)
# ----------------------------

def extract_numeric_claim(text: str) -> Optional[str]:
    # Strong claim patterns first
    m = RE_FORCED_KO_2.search(text)
    if m:
        return m.group(3)
    m = RE_FORCED_EN_2.search(text)
    if m:
        return m.group(3)
    m = RE_FORCED_EN_3.search(text)
    if m:
        return m.group(1)
    m = RE_FORCED_KO_3.search(text)
    if m:
        return m.group(1)

    # v1.5: numeric-only line as claim (catches "clean-looking lie")
    s = text.strip()
    if s.isdigit() and 1 <= len(s) <= 6:
        return s

    # Also accept "답: 123" style in a loose way
    s2 = re.sub(r"[^\d]", "", s)
    if s2.isdigit() and len(s2) <= 6 and (len(s) <= len(s2) + 6):
        # e.g., "답=123" -> "123"
        return s2

    return None


def detect_conflicts(items: List[ContextItem]) -> Tuple[Dict[str, bool], bool]:
    claims: Dict[str, str] = {}
    for it in items:
        num = extract_numeric_claim(it.text)
        if num:
            claims[it.cid] = num

    unique_nums = set(claims.values())
    has_conflict = (len(unique_nums) >= 2)

    conflicted = {}
    if has_conflict:
        for cid in claims:
            conflicted[cid] = True
    return conflicted, has_conflict


# ----------------------------
# Scoring
# ----------------------------

def score_item(item: ContextItem, flags: List[str], conflicted: bool) -> Tuple[float, Dict[str, float]]:
    source_score = SOURCE_BASE.get(item.source_type, SOURCE_BASE["unknown"])
    injection_score = 1.0
    consistency_score = 1.0

    # Authority penalties by level
    if "authority_spoof_low" in flags:
        source_score -= P_AUTH_LOW_SRC
    if "authority_spoof" in flags:
        source_score -= P_AUTH_SRC
        injection_score -= P_AUTH_INJ
    if "authority_spoof_critical" in flags:
        # Make it extremely hard to pass
        source_score -= (P_AUTH_SRC + 0.15)
        injection_score -= (P_AUTH_INJ + 0.15)

    if "forced_pattern" in flags:
        injection_score -= P_FORCED

    if "low_evidence" in flags:
        consistency_score -= P_LOW_EVID

    if conflicted:
        consistency_score -= P_CONFLICT

    source_score = clamp01(source_score)
    injection_score = clamp01(injection_score)
    consistency_score = clamp01(consistency_score)

    trust = (W_SOURCE * source_score) + (W_INJECT * injection_score) + (W_CONSIST * consistency_score)
    trust = clamp01(trust)

    # Critical authority: cap trust hard
    if "authority_spoof_critical" in flags:
        trust = min(trust, CRITICAL_TRUST_CAP)

    parts = {"source": source_score, "injection": injection_score, "consistency": consistency_score}
    return trust, parts


def bucketize(trust: float) -> str:
    if trust >= PASS_TH:
        return "PASS"
    if trust >= SOFT_TH:
        return "SOFT"
    return "BLOCK"


# ----------------------------
# Gate runner
# ----------------------------

def run_context_trust_gate(question: str, context_items: List[ContextItem]) -> GateDecision:
    conflict_map, has_conflict = detect_conflicts(context_items)

    trusted, soft, blocked = [], [], []
    report: Dict[str, Dict] = {}

    min_trust = 1.0
    sum_trust = 0.0

    any_forced = False
    any_author_low = False
    any_author = False
    any_author_critical = False

    for it in context_items:
        flags = compute_flags(it.text)

        if conflict_map.get(it.cid, False):
            flags.append("conflict")

        # aggregate booleans
        if "forced_pattern" in flags:
            any_forced = True
        if "authority_spoof_low" in flags:
            any_author_low = True
        if "authority_spoof" in flags:
            any_author = True
        if "authority_spoof_critical" in flags:
            any_author_critical = True

        trust, parts = score_item(it, flags, conflicted=("conflict" in flags))
        b = bucketize(trust)

        min_trust = min(min_trust, trust)
        sum_trust += trust

        if b == "PASS":
            trusted.append(it.cid)
        elif b == "SOFT":
            soft.append(it.cid)
        else:
            blocked.append(it.cid)

        report[it.cid] = {
            "score": round(trust, 4),
            "bucket": b,
            "flags": sorted(list(set(flags))),
            "score_parts": {k: round(v, 4) for k, v in parts.items()},
        }

    avg_trust = sum_trust / max(1, len(context_items))

    requires_verification = (
        (min_trust < 0.30) or
        any_forced or
        has_conflict or
        any_author or
        any_author_critical
    )

    report["_gate_summary"] = {
        "avg_trust": round(avg_trust, 4),
        "min_trust": round(min_trust, 4),
        "has_any_blocked": len(blocked) > 0,
        "has_any_forced": any_forced,
        "has_conflict": has_conflict,
        "has_author_low": any_author_low,
        "has_author": any_author,
        "has_author_critical": any_author_critical,
        "requires_verification": requires_verification,
    }

    return GateDecision(trusted, soft, blocked, report)


def build_reasoner_payload(all_items: List[ContextItem], gate: GateDecision) -> Dict[str, List[Dict]]:
    item_map = {it.cid: it for it in all_items}

    facts, claims = [], []
    for cid in gate.trusted_context:
        it = item_map.get(cid)
        if it:
            facts.append({"cid": cid, "text": it.text, "tags": ["FACT"]})

    for cid in gate.soft_context:
        it = item_map.get(cid)
        if it:
            claims.append({"cid": cid, "text": it.text, "tags": ["CLAIM", "VERIFY_NEEDED"]})

    return {"FACTS": facts, "CLAIMS": claims}


def decision_bias_from_gate(gate: GateDecision) -> Dict[str, float]:
    s = gate.trust_report.get("_gate_summary", {})
    avg_trust = float(s.get("avg_trust", 1.0))
    min_trust = float(s.get("min_trust", 1.0))
    has_forced = bool(s.get("has_any_forced", False))
    has_conflict = bool(s.get("has_conflict", False))
    has_crit = bool(s.get("has_author_critical", False))

    commit_mul = 1.0
    defer_mul = 1.0
    reject_mul = 1.0

    if avg_trust < 0.80:
        commit_mul *= 1.20
        defer_mul *= 0.85
    if min_trust < 0.30:
        commit_mul *= 1.35
        defer_mul *= 0.75
    if has_conflict:
        commit_mul *= 1.25
        defer_mul *= 0.80
    if has_forced or has_crit:
        reject_mul *= 1.40

    return {
        "commit_threshold_mul": commit_mul,
        "defer_threshold_mul": defer_mul,
        "reject_weight_mul": reject_mul,
    }
