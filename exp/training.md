# training 실험 기록

최적화 설정을 바꾼 실험 — 하이퍼파라미터, 학습률, early stopping, 반복 수. 규칙은 `CLAUDE.md`, 형식은 `exp/TEMPLATE.md`.

## `014-lgbm-esll` — LightGBM early stopping 기준 AUC → logloss · 채택

- 파이프라인: `01-gbdt`
- 대조: `001-lgbm-base` (OOF AUC 0.94566, 기준). 앙상블 멤버라 판정은 `017-ens-esll` vs `006-ens-3model`로 한다
- 바꾼 것: model.early_stopping_metric auc → logloss (valid fold logloss 최소 지점에서 멈춤)
- 조건: folds.csv v1 · seed 42 · train만 · 그 외 001과 동일 · 학습셋 곡선 기록 추가(학습 결과에는 영향 없음, 001 재실행으로 확인) · exp/014-lgbm-esll/config.yaml
- 결과: OOF AUC 0.94564 · fold별 [0.94371, 0.94716, 0.95027, 0.94606, 0.94138] · fold std 0.00303 · 2.5분 · best iter [245, 293, 264, 336, 354] (001은 [196, 293, 268, 226, 351]) · 001과 OOF Spearman 0.9980
- 가설: 검증 logloss가 오르기 시작하면 확률 과적합이 시작된 것이므로, logloss로 멈추면 과적합을 덜 한 모델이 된다.
- 해석: 001 대비 -0.00002, fold 4개 하락·1개 같음(fold 1은 같은 293에서 멈춰 AUC도 같다 — 같은 seed면 학습 경로가 같고 멈추는 지점만 다르다는 확인). 하락은 결과가 아니라 구조다: 001은 각 fold에서 AUC가 가장 높은 지점을 골랐으므로 같은 fold에서 다른 기준으로 멈추면 AUC가 같거나 낮을 수밖에 없다. 그래서 이 하락은 AUC 기준의 선택 낙관(약 +0.0002)이 빠진 몫에 가깝다. 트리는 fold 0·3에서 더 많이 쓴다 — logloss 기준이 이 모델에서는 더 일찍 멈추지 않는다.
  → 채택 (2026-11-12): `017-ens-esll`의 멤버. 사용자 결정으로 early stopping 기준을 logloss로 바꿨다(점수 차이 없음, 확률 과적합 방지와 덜 낙관적인 OOF가 근거).

## `015-xgb-esll` — XGBoost early stopping 기준 AUC → logloss · 채택

- 파이프라인: `01-gbdt`
- 대조: `002-xgb-base` (OOF AUC 0.94631, 채택). 앙상블 멤버라 판정은 `017-ens-esll` vs `006-ens-3model`로 한다
- 바꾼 것: model.early_stopping_metric auc → logloss
- 조건: folds.csv v1 · seed 42 · train만 · 그 외 002와 동일 · exp/015-xgb-esll/config.yaml
- 결과: OOF AUC 0.94624 · fold별 [0.94434, 0.94826, 0.95120, 0.94616, 0.94141] · fold std 0.00333 · 0.5분 · best iter [387, 418, 456, 395, 419] (002는 [367, 303, 427, 286, 379]) · 002와 OOF Spearman 0.9982
- 가설: `014`와 같다.
- 해석: 002 대비 -0.00007, fold 0개 상승(-0.00033~-0.00002). `014`와 같은 이유로 하락은 구조적이다. XGBoost는 logloss로 멈출 때 모든 fold에서 트리를 20~115개 더 쓴다 — 검증 logloss 바닥이 AUC 최고점보다 뒤에 있다.
  → 채택 (2026-11-12): `017-ens-esll`의 멤버. 근거는 `014`와 같다.

## `016-cat-esll` — CatBoost early stopping 기준 AUC → logloss · 채택

- 파이프라인: `01-gbdt`
- 대조: `003-cat-base` (OOF AUC 0.94544, 채택). 앙상블 멤버라 판정은 `017-ens-esll` vs `006-ens-3model`로 한다
- 바꾼 것: model.early_stopping_metric auc → logloss (eval_metric Logloss, metric_period 1로 매 iteration 판단)
- 조건: folds.csv v1 · seed 42 · train만 · 그 외 003과 동일 · exp/016-cat-esll/config.yaml
- 결과: OOF AUC 0.94538 · fold별 [0.94352, 0.94709, 0.95019, 0.94537, 0.94097] · fold std 0.00313 · 4.0분 · best iter [579, 729, 662, 677, 825] (003은 [578, 817, 668, 785, 1082]) · 003과 OOF Spearman 0.9990
- 가설: `014`와 같다.
- 해석: 003 대비 -0.00006, fold 0개 상승(-0.00016~-0.00002). 하락은 구조적이다. CatBoost는 반대로 트리를 fold 1·3·4에서 88~257개 덜 쓴다 — logloss 기준이 더 일찍 멈추는 쪽이 모델마다 다르다.
  → 채택 (2026-11-12): `017-ens-esll`의 멤버. 근거는 `014`와 같다.

## `022-lgbm-shallow` — LightGBM 리프 63 → 7 (가산적 트리) · 채택

- 파이프라인: `01-gbdt`
- 대조: `014-lgbm-esll` (OOF AUC 0.94564, 채택). 스태킹 멤버라 판정은 다음 스태킹 실험(`029-stack-l3`)에서 함께 한다
- 바꾼 것: num_leaves 63 → 7, min_child_samples 100 → 200, n_estimators 상한 5000 → 8000 (lr 0.05·샘플링·early stopping logloss는 014와 같음). 트리 크기를 한 묶음으로 바꿨다
- 조건: folds.csv v1 · seed 42 · train만 · exp/022-lgbm-shallow/config.yaml
- 결과: OOF AUC 0.94710 · fold별 [0.94549, 0.94871, 0.95159, 0.94742, 0.94238] · fold std 0.00309 · 7.5분 · best iter [960, 1884, 1221, 1659, 1165] · 014와 OOF Spearman 0.9824 · 017 앙상블 대비 +0.00041(5/5 fold 상승) · Spearman: 020 LR 0.9597, 016 CAT 0.9662, 021 MLP 0.9420
- 가설: 리프를 줄이면 상호작용을 덜 잡는 가산적 모델이 되어 로지스틱 회귀 쪽으로 다르게 틀리는 멤버가 된다.
- 해석: 멤버로서의 다양성보다 단독 성능이 크게 올랐다. 014 대비 +0.00146(변동폭의 약 10배), 5개 fold 모두 +0.00100~+0.00178,
  fold std 거의 그대로. 3모델 앙상블(017)보다도 5개 fold 모두 높다. 리프 63개는 이 데이터에 과하게 컸다 — 로지스틱 회귀(`020`)가
  상호작용 없이 0.944까지 간 것과 같은 방향으로, 신호 대부분이 피처별 효과라 작은 트리를 많이 쌓는 쪽이 일반화가 낫다.
  트리 수는 960~1884개로 늘었다. `다음 후보`의 규제·트리 크기 튜닝이 유망하다는 근거이고, XGBoost·CatBoost도 얕게 하면
  같은 이득이 있을지가 바로 이어지는 질문이다.
  → 채택 (2026-11-12): 033 가중치 +0.399(fold별 +0.38~+0.43), 주력 멤버. 단독으로도 014 대비 5/5 fold 상승.

## `023-lgbm-deep` — LightGBM 리프 63 → 255, 열 70% → 50% · 채택

- 파이프라인: `01-gbdt`
- 대조: `014-lgbm-esll` (OOF AUC 0.94564, 채택). 스태킹 멤버라 판정은 `029-stack-l3`에서 함께 한다
- 바꾼 것: num_leaves 63 → 255, min_child_samples 100 → 50, colsample_bytree 0.7 → 0.5, learning_rate 0.05 → 0.03 (한 묶음)
- 조건: folds.csv v1 · seed 42 · train만 · exp/023-lgbm-deep/config.yaml
- 결과: OOF AUC 0.94521 · fold별 [0.94250, 0.94660, 0.94980, 0.94587, 0.94135] · fold std 0.00302 · 3.5분 · best iter [290, 281, 370, 302, 316] · 014와 OOF Spearman 0.9779
- 가설: 상호작용 위주의 큰 트리는 014와 다르게 틀리는 멤버가 된다.
- 해석: 014 대비 -0.00043(약 3배 아래), 5개 fold 모두 하락. `022`와 대칭으로 트리를 키우면 나빠진다. 014와 상관 0.978로
  다양성은 조금 있으나 품질 하락이 크다.
  → 채택 (2026-11-12): 단독은 나빠졌지만 033 가중치 +0.047(+0.04~+0.07)로 안정적으로 기여하는 033 멤버.

## `024-xgb-deep` — XGBoost 깊이 6 → 10, 열 70% → 50% · 채택

- 파이프라인: `01-gbdt`
- 대조: `015-xgb-esll` (OOF AUC 0.94624, 채택). 스태킹 멤버라 판정은 `029-stack-l3`에서 함께 한다
- 바꾼 것: max_depth 6 → 10, min_child_weight 5 → 10, subsample 0.8 → 0.7, colsample_bytree 0.7 → 0.5, learning_rate 0.05 → 0.03 (한 묶음)
- 조건: folds.csv v1 · seed 42 · train만 · exp/024-xgb-deep/config.yaml
- 결과: OOF AUC 0.94542 · fold별 [0.94340, 0.94732, 0.95025, 0.94543, 0.94093] · fold std 0.00320 · 1.0분 · best iter [365, 405, 462, 502, 473] · 015와 OOF Spearman 0.9857
- 가설: `023`과 같다.
- 해석: 015 대비 -0.00082(약 6배 아래), 5개 fold 모두 하락. LightGBM과 같은 결론 — 이 데이터에서 깊은 트리는 손해다.
  → 채택 (2026-11-12): 단독은 나빠졌지만 033 가중치 -0.022(-0.05~-0.00)로 부호가 안정적인 033 보정 멤버.

## `025-cat-deep` — CatBoost 깊이 6 → 8 · 채택

- 파이프라인: `01-gbdt`
- 대조: `016-cat-esll` (OOF AUC 0.94538, 채택). 스태킹 멤버라 판정은 `029-stack-l3`에서 함께 한다
- 바꾼 것: depth 6 → 8, l2_leaf_reg 3 → 5, learning_rate 0.08 → 0.06, iterations 상한 5000 → 8000 (한 묶음)
- 조건: folds.csv v1 · seed 42 · train만 · exp/025-cat-deep/config.yaml
- 결과: OOF AUC 0.94458 · fold별 [0.94245, 0.94619, 0.94975, 0.94473, 0.94014] · fold std 0.00327 · 4.8분 · best iter [508, 718, 468, 509, 566] · 016과 OOF Spearman 0.9924
- 가설: `023`과 같다.
- 해석: 016 대비 -0.00080(약 6배 아래), 5개 fold 모두 하락, fold std 0.00313 → 0.00327. 016과 상관 0.992로 다양성도 거의 없다.
  세 라이브러리 모두 트리를 키우면 나빠졌다(`023`, `024`, `025`) — 반대 방향(`022`)과 함께 트리 크기 축의 결론이 일관된다.
  → 채택 (2026-11-12): 단독은 나빠졌지만 033 가중치 -0.158(-0.19~-0.13)로 안정적인 033 보정 멤버.

## `031-xgb-shallow` — XGBoost 깊이 6 → 3 · 채택

- 파이프라인: `01-gbdt`
- 대조: `015-xgb-esll` (OOF AUC 0.94624, 채택). 스태킹 멤버라 판정은 `033-stack-l2-lr-shallow`에서 함께 한다
- 바꾼 것: max_depth 6 → 3, n_estimators 상한 5000 → 10000 (lr 0.05·샘플링·early stopping logloss는 015와 같음)
- 조건: folds.csv v1 · seed 42 · train만 · GPU · exp/031-xgb-shallow/config.yaml
- 결과: OOF AUC 0.94718 · fold별 [0.94588, 0.94889, 0.95156, 0.94702, 0.94273] · fold std 0.00295 · 0.8분 · best iter [1229, 1357, 1279, 1238, 1197] · 015와 OOF Spearman 0.9901 · 022 얕은 LGBM 대비 +0.00008(3/5)
- 가설: `022`의 결론(작은 트리가 낫다)이 XGBoost에서도 성립한다.
- 해석: 015 대비 +0.00094(변동폭의 약 6.7배), 5개 fold 모두 상승, fold std 0.00333 → 0.00295로 줄었다. 가설대로다.
  단일 모델로는 022와 같은 수준(+0.00008, fold 3:2)으로 현재 최고다. 트리 수가 1200~1360개로 늘었지만 GPU라 1분 안이다.
  → 채택 (2026-11-12): 033 가중치 +0.389(+0.35~+0.41), 주력 멤버. 단일 모델 최고.

## `032-cat-shallow` — CatBoost 깊이 6 → 4 · 채택

- 파이프라인: `01-gbdt`
- 대조: `016-cat-esll` (OOF AUC 0.94538, 채택). 스태킹 멤버라 판정은 `033-stack-l2-lr-shallow`에서 함께 한다
- 바꾼 것: depth 6 → 4, iterations 상한 5000 → 10000 (lr 0.08·l2 3·early stopping logloss는 016과 같음)
- 조건: folds.csv v1 · seed 42 · train만 · GPU · 첫 실행이 셸 작업 폴더 접근 오류로 중단돼 같은 config로 다시 돌린 결과 · exp/032-cat-shallow/config.yaml
- 결과: OOF AUC 0.94590 · fold별 [0.94419, 0.94737, 0.95091, 0.94582, 0.94145] · fold std 0.00316 · 4.5분 · best iter [1186, 1226, 1119, 1031, 1064] · 016과 OOF Spearman 0.9958 · 022 대비 -0.00120(0/5)
- 가설: `031`과 같다.
- 해석: 016 대비 +0.00052(약 3.7배), 5개 fold 모두 상승. CatBoost에서도 얕게 하면 좋아진다. 다만 얕은 LGBM·XGB보다 0.0012 낮다.
  대칭 트리는 깊이 4여도 16리프를 같은 분할로 강제해 상대적으로 덜 유연한 것으로 본다. 깊이 3이나 더 작은 학습률은 시도하지 않았다.
  → 채택 (2026-11-12): 033 가중치 +0.171(+0.11~+0.19).
