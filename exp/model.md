# model 실험 기록

모델 종류나 구조·크기를 바꾼 실험 — LightGBM/XGBoost/CatBoost 교체, MLP 층 구성. 규칙은 `CLAUDE.md`, 형식은 `exp/TEMPLATE.md`.

## `001-lgbm-base` — LightGBM 첫 베이스라인 · 기준

- 파이프라인: `01-gbdt`
- 대조: 없음 (01-gbdt의 첫 실험)
- 바꾼 것: 해당 없음. 원본 피처 24개, LightGBM(num_leaves 63, lr 0.05, valid AUC early stopping 200)
- 조건: folds.csv v1 · seed 42(대표) + 43, 44(변동폭 측정) · train만 · exp/001-lgbm-base/config.yaml
- 결과: OOF AUC 0.94566 · fold별 [0.94379, 0.94716, 0.95030, 0.94608, 0.94139] · fold std 0.00302 · seed별 [0.94566, 0.94570, 0.94592] · seed std 0.00014 · 1.3분/seed
- 가설: 트리 부스팅이 가공 없이 비선형 상호작용을 잡아 기준점 역할을 한다.
- 해석: 1 run이 1.3분이라 15분 기준에 따라 변동폭은 3-seed OOF AUC std 0.00014로 정했다. fold는 고정하고
  모델 seed만 바꿨다 — 모든 실험이 같은 folds.csv를 쓰므로 실험 간 비교에 남는 노이즈는 모델 seed다.
  fold std(0.00302)가 seed std의 약 20배라, fold 간 차이는 학습 무작위성이 아니라 fold 난이도 차이다
  (fold 2가 세 seed 모두 최고, fold 4가 모두 최저). best iteration 196~351로 lr 0.05에서 일찍 멈춘다.

## `002-xgb-base` — LightGBM → XGBoost · 진행중

- 파이프라인: `01-gbdt`
- 대조: `001-lgbm-base` (OOF AUC 0.94566)
- 바꾼 것: model.type lgbm → xgb (GPU hist, enable_categorical, max_depth 6, lr 0.05, early stopping 200)
- 조건: folds.csv v1 · seed 42 · train만 · 파라미터는 라이브러리별 기본 성격의 값이라 001과 1:1 대응하지 않음(트리 크기 제어가 num_leaves 63 vs max_depth 6). 라이브러리 효과와 파라미터 효과는 분리되지 않음 · exp/002-xgb-base/config.yaml
- 결과: OOF AUC 0.94631 · fold별 [0.94436, 0.94832, 0.95123, 0.94649, 0.94143] · fold std 0.00334 · 0.5분
- 가설: 범주 처리와 depth-wise 성장 방식이 달라 다른 분할을 찾을 수 있다.
- 해석: 개선폭 +0.00065로 변동폭(0.00014)의 약 4.6배이고, 001의 세 seed 최고값(0.94592)보다도 높다.
  5개 fold 모두 개선(+0.00004~+0.00116)이나 fold 4는 +0.00004로 사실상 같다. fold std는 0.00302 → 0.00334로
  약간 커짐. 개선이 깊이 제한(max_depth 6)에서 왔는지 라이브러리에서 왔는지는 이 실험으로 가를 수 없다.
  001과 OOF Spearman 0.9833으로 거의 같은 순위를 낸다. 판정을 가를 축: 추가 시드(XGB 3 seed, 약 1.5분).

## `003-cat-base` — LightGBM → CatBoost · 진행중

- 파이프라인: `01-gbdt`
- 대조: `001-lgbm-base` (OOF AUC 0.94566)
- 바꾼 것: model.type lgbm → cat (GPU, depth 6, lr 0.08, l2_leaf_reg 3, 범주는 cat_features, AUC early stopping 200)
- 조건: folds.csv v1 · seed 42 · train만 · 파라미터가 001과 1:1 대응하지 않음(002와 같은 사정) · exp/003-cat-base/config.yaml
- 결과: OOF AUC 0.94544 · fold별 [0.94356, 0.94714, 0.95035, 0.94539, 0.94108] · fold std 0.00315 · 3.9분
- 가설: 범주형 5개를 ordered target statistics로 다루면 저카디널리티 범주의 상호작용을 더 잘 잡는다.
- 해석: 개선폭 -0.00022로 변동폭의 약 1.6배 아래. fold 4개 하락(fold 3 -0.00069), fold 2만 +0.00005.
  fold std 0.00302 → 0.00315로 비슷. 단독으로는 001보다 약간 나쁜 쪽이지만 근거가 약하다. best iteration
  578~1082로 아직 수렴 여유가 있어 depth·lr 조정 여지가 남아 있다. 001과 Spearman 0.9673으로 GBDT 셋 중
  가장 다른 순위를 내 앙상블 후보로서의 가치는 별도로 본다.

## `004-rf-base` — LightGBM → RandomForest · 진행중

- 파이프라인: `01-gbdt`
- 대조: `001-lgbm-base` (OOF AUC 0.94566)
- 바꾼 것: model.type lgbm → rf (sklearn, 300 trees, min_samples_leaf 20, max_features sqrt, max_samples 0.5, 범주는 정수 코드)
- 조건: folds.csv v1 · seed 42 · train만 · early stopping 없음 · exp/004-rf-base/config.yaml
- 결과: OOF AUC 0.93189 · fold별 [0.92994, 0.93342, 0.93668, 0.93289, 0.92671] · fold std 0.00337 · 3.5분
- 가설: 단독 성능보다 배깅 계열이라 부스팅과 다른 오차 구조를 내서 앙상블 다양성을 준다.
- 해석: 개선폭 -0.01377로 변동폭의 약 98배 아래이고 5개 fold 모두 -0.013~-0.015로 일관되게 하락.
  단독 모델로서 001을 대체하는 것은 명백히 아니다. 반면 001과 Spearman 0.8242로 다양성은 가설대로 있다.
  판정은 단독 성능이 아니라 앙상블 기여로 해야 하므로 `005`와 후속 ensemble 실험과 함께 본다.
  범주를 정수 코드로 넣어 순서 없는 범주가 임의 순서로 분할되는 것도 약점이다.
