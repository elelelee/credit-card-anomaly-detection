# encoding 실험 기록

범주 변수 인코딩 방식을 바꾼 실험 — 원핫, 카운트, target encoding, 범주 처리 옵션. 규칙은 `CLAUDE.md`, 형식은 `exp/TEMPLATE.md`.

## `042-stack-te` — 039 LR 메타에 원본 18개 컬럼의 nested OOF target encoding 추가 · 채택

- 파이프라인: `01-gbdt`
- 대조: `039-stack-digit` (OOF AUC 0.94812, 채택)
- 바꾼 것: meta_te 없음 → {cols: bool을 뺀 원본 18개(수치 13, 범주 5), smooth: 200}. 컬럼 값별 사기율 (합 + 200·prior) / (개수 + 200)의 logit 18열을 메타 LR 입력에 더했다(`src/blend.py` `MetaTE`). nested OOF: 메타 fold k의 학습 행은 자기 fold와 k를 뺀 3개 fold, 검증 행은 k를 뺀 4개 fold, test는 train 전체로 계산한다. fold 2 라벨을 모두 뒤집어도 fold 2 모델의 입력이 바뀌지 않는 것을 확인했다
- 조건: folds.csv v1 · train만 · 멤버 21개, digit 원-핫, stack_lr(C=1.0, 2단계 5-fold)는 039와 동일 · exp/042-stack-te/config.yaml
- 결과: OOF AUC 0.94867 · fold별 [0.94740, 0.94976, 0.95381, 0.94909, 0.94365] · fold std 0.00330 · 64초 · 039 대비 +0.00055, fold별 [+0.00064, +0.00030, +0.00086, +0.00074, +0.00020] (5/5) · OOF logloss 0.045106 → 0.044954 (5/5 fold 하락) · 039와 OOF Spearman 0.9964 · TE 계수: 양 — `account_balance_usd` +0.33, `hours_since_last_txn` +0.29, `amount_usd` +0.19, `customer_age` +0.18, `merchant_risk_score` +0.13 / 음 — `time_of_day_hour` -0.20, `channel` -0.18, `device_type` -0.18, `day_of_week` -0.17, `card_type` -0.15, `card_age_months` -0.12, `prior_disputes` -0.11 · 18개 중 15개가 5개 fold에서 부호 같음(다른 셋 `txn_count_last_24h`·`velocity_score`·`distance_from_home_km`은 |계수| ≤ 0.03) · LB 0.94988 (public, submission 58266456)
- 가설: 039 OOF를 값별 사기율 10분위로 나눈 잔차 카이제곱(자유도 9)이 `hours_since_last_txn` 65.4(p=1e-10), `customer_age` 51.8(5e-8), `account_balance_usd` 45.6(7e-7), `merchant_risk_score` 26.6(0.002), `amount_usd` 23.3(0.006)로 값 단위 신호가 039에 남아 있다(원본 값 재사용 등, `EDA.md` `소수 자릿수`). 다만 키 하나씩 2변수 LR로 더한 사전 선별에서는 OOF AUC 증분이 +0.00002 이하라 효과는 작을 것으로 봤다. 범주 5개와 범주 쌍 10개는 잔차도 증분도 없었다.
- 해석: 개선폭 +0.00055로 변동폭(0.00014)의 약 3.9배, 5/5 fold 상승, logloss도 5/5 하락. fold std는 0.00313 → 0.00330으로
  039 때와 같은 모양이다 — AUC가 가장 낮은 fold 4가 가장 적게(+0.00020), fold 2가 가장 많이(+0.00086) 올랐다.
  사전 선별 예상보다 훨씬 크다. 계수가 두 무리로 갈린다. (1) 고유값이 많은 연속형과 `customer_age`는 양이고, 카이제곱이 잔차를
  짚은 다섯과 정확히 같다. 원본 값 재사용·나이 분포 끊김 같은 값 단위 합성 흔적을 메타가 직접 받는다. (2) 주변 사기율 차이가 작은
  저카디널리티 변수(시각·요일·채널·기기·카드·카드 나이·분쟁 수)는 음이다. 멤버 OOF가 이 변수들의 값별 차이를 실제보다 크게
  반영하고 있어 메타가 그만큼 되돌리는 수축으로 읽는다(추론, 시각·요일의 주변 사기율 범위가 좁다는 `EDA.md` 관찰과 맞는다).
  키 하나씩 넣으면 보정 하나하나가 작아 선별이 놓쳤고, 18개가 함께 들어가 더해진 것으로 본다. 이 설명은 두 무리를 따로 넣어야
  확인된다(각 약 1분).
  LB: 0.94988로 `039`(0.94885)보다 +0.00103. OOF 차이(+0.00055)와 같은 방향이고, `039` 때처럼 폭은 약 2배다. test 일부(public)만의 값이라
  폭 차이는 해석하지 않는다. (OOF, LB) 쌍 5개의 순서가 모두 일치해 CV-LB 진단은 패턴 A(`docs/competition-spec.md` 결정 기록).
  판정을 가를 남은 축: 두 무리 분해(수축 쪽이 이득의 대부분이면 멤버 단 규제 강화로 옮겨 볼 근거가 된다).
  → 채택 (2026-11-12): 변동폭의 3.9배, 5/5 fold 상승, logloss 5/5 개선, LB +0.00103이 모두 같은 방향(039와 같은 근거 구성). fold std 증가(+0.00017)는 fold별 상승폭 차이로 본다. 두 무리 분해는 채택 근거가 아니라 다음 실험 방향을 고르는 데 쓴다. 01-gbdt 현재 구조.
