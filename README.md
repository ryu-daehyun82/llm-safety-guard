# llm-safety-guard

대형 언어모델(LLM)의 환각·프롬프트 인젝션·오염된 메모리 저장을 차단하기 위한 **다층 방어 가드 · 불변 헌법 정책 엔진 · Context Trust Gate** 모듈 모음입니다.

## 설계 배경 (스케일 역전 교훈)
초기 토큰 엔트로피 기반 가변 온도(`LogitsProcessor`) 실험에서 소형 모델(0.5B)과 달리 대형 모델(14B/32B)에서는 오히려 정확도가 하락하는 현상이 확인되었습니다:
- 32B 실험: 최고 고정 온도(`temp=0.5`, `79.0%`) 대비 가변 온도 `73.0%` (`-6.0%p`)
- 14B `variable_v2`(구간 분리): 고정 온도(`temp=0.7`, `94.0%`) 대비 `90.0%` (`-4.0%p`)

이에 따라 생성 중 logit 온도 조작 대신 **외부 가드 레이어 · 불변 헌법 규칙 · 컨텍스트 신뢰 게이트** 중심으로 아키텍처를 전환했습니다.

## 핵심 구성 요소
- **`layers/`**: L0 입력 정규화(`l0_input_normalizer.py`), 5단계 저장 가드 `WriteGate` (`layers/storage/write_gate.py`: `ALLOW | QUARANTINE | DENY`), 상태 기계 기반 `VariableParamsController` (`layers/variable_params/`), `dual_model`, `integration` (**116개 단위 테스트**)
- **`policy/` & `run_policy.py` & `data/policy_v1.3.yaml`**: 불변 헌법 가드(`constitution.py`: `l4_verdict=FAIL` → `REJECT`, `l1_level=UNKNOWN/MED/HIGH` 또는 `freeze_state=True` → `COMMIT` 원천 차단) 및 `FreezeMonitor`
- **`adversarial/`**: `context_trust_gate_v15.py` (강제 응답·권위 사칭 탐지 및 가중 신뢰 점수화), View A/B 일관성 리포터, `blackbox_test_cases_60.csv` (60개 블랙박스 테스트셋)
- **`scripts/layer_normalizer.py`**: L0~L5 신호 정제 (`bool→HIGH/LOW` enum 변환, `risk_score` 클램핑)

## 설치 및 테스트

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

## 라이선스
[MIT License](LICENSE)
