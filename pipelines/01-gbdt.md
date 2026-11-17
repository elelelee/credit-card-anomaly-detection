# 01-gbdt

트리 앙상블 계열(LightGBM / XGBoost / CatBoost, 그리고 RandomForest)로 `is_fraud` 확률을 예측하는 파이프라인. 규칙은 `CLAUDE.md`.

## 목적·가설

테이블 이진분류에서 가장 먼저 세우는 기준 파이프라인이다. 첫 (OOF AUC, LB) 쌍을 확보하고, 변동폭을 측정하고, 다른 파이프라인과 비교할 기준점을 제공하는 것이 목적이다.

가설: 사기 거래는 소수 클래스이고 피처 사이의 비선형 상호작용으로 갈린다. 그래서 트리 기반 부스팅이 추가 가공 없이도 가장 높은 AUC를 낸다. 원본 데이터(Credit Card Fraud Detection 2026)를 섞었을 때 효과가 가장 잘 드러나는 파이프라인이기도 하다. 그 실험은 `exp/data.md`에 기록한다.

## 입력 표현

- 사용 데이터: 학습 행은 대회 train만. 원본 데이터셋은 `041-xgb-fe-all`의 `orig` 피처 그룹이 기준표로만 읽고 학습 행으로 넣지 않는다. 분할은 `folds.csv` v1
- 전처리: 수치 13개 float32, bool 6개 int8, 문자열 5개는 train+test 합집합으로 범주를 고정한 category. 결측이 없어 대체 없음. 스케일링 없음
- 피처: 1단계 멤버 46개 중 21개(GBDT 10개, 신경망 7개, LR·KNN·Isolation Forest·오토인코더 4개)는 원본 24개 그대로다 (`EDA.md` 파일과 규모). 나머지 25개는 `041-xgb-fe-all`이 만든 파생 피처 입력이나 그 일부를 쓴다 — 타깃을 보지 않는 14개 그룹 370열(모든 자리의 자릿수와 그 파생, 수치 쌍의 곱·비율, 조합 빈도, 원본 데이터셋 참조, 그룹 통계, 다른 피처로 예측한 잔차, PCA·k-means·이상 점수, 순위 행 통계, `src/features.py` `GROUPS`)과 fold 안에서 다시 계산하는 target encoding 146열(키 141개의 수준별 사기율과 logit 합, 평활 30, `src/target_enc.py`, config `target_enc`). target encoding은 바깥 fold마다 학습 행은 자기 fold까지 뺀 3개 fold, 검증·test 행은 4개 fold로 계산한다. 파생 피처 입력 멤버는 GBDT 12개(041과 그 입력 변형 `047` orig 제외·`048` target encoding 제외·`049` 둘 다 제외·`050` 깊이 6·`090`~`093` 주기·임베딩·GLMM·가산 혼합 표현 추가, `109` ExtraTrees, `110`·`121` HistGradientBoosting), 신경망 4개(`051` MLP는 전부, `062`·`083` TabM·`068` RealMLP는 `041`·`047` 중요도로 고른 일부), 선형·커널·거리·이상 탐지 9개(`052` LR, `104` Ridge, `119` Lasso, `106` ElasticNet, `107`·`111` SVM, `108` NB, `064` KNN, `076` Isolation Forest)다. 피처 선택 기준선으로 난수 5열(`noise`)도 들어 있다. 2단계 메타에는 소수 자릿수 4개(`hours_since_last_txn`·`amount_usd`·`distance_from_home_km`의 소수 첫째 자리, `account_balance_usd`의 십의 자리)를 숫자 0~9 원-핫 40열로 더한다(`src/features.py` `digit` 그룹, config `meta_features`). 값 크기와 무관한 합성 흔적이라 트리가 원값 분할로 잡지 못하는 신호다(`EDA.md` `소수 자릿수`). 메타 LR에는 bool을 뺀 원본 18개 컬럼의 값별 사기율 logit 18열도 더한다(nested OOF target encoding, 평활 200, `src/blend.py` `MetaTE`, config `meta_te`). 고유값이 많은 연속형과 `customer_age`의 값 단위 신호를 더하고, 멤버가 과장한 약한 저카디널리티 변수의 효과를 되돌린다
- 모델별 범주 처리: LightGBM·XGBoost는 category 직접 입력, CatBoost는 문자열로 바꿔 `cat_features`, RandomForest는 정수 코드(순서 의미 없음)

## 모델

코드는 `src/train.py` 하나이고 모델 종류와 파라미터는 각 실험의 `config.yaml`에만 둔다. 실행은 `uv run python src/train.py exp/<exp_id>/config.yaml`.

- early stopping은 학습 fold 안에서 뗀 10% holdout의 logloss로 멈춘다 — nested(`165-nested-es`). 점수를 매기는 fold는 예측에만 쓴다. 새 실험 config에는 `es_holdout: 0.1`과 `model.early_stopping_metric: logloss`를 적는다(`es_holdout`이 없으면 학습이 시작되지 않는다. 이전 실험을 그대로 재현할 때만 0). 기준 지표가 logloss인 것은 `017-ens-esll`부터다. 코드 기본값은 auc로 두어 이전 실험 config가 그대로 재현되게 한다. AUC 기준과 점수는 같고, 확률 과적합 전에 멈추며 AUC 최고점 선택에 의한 OOF 낙관이 빠진다. logloss 기준이 더 일찍 멈추는지는 모델마다 다르다(XGBoost는 더 늦게, CatBoost는 더 일찍)
- LightGBM: CPU 8스레드, early stopping 200
- XGBoost: GPU(cuda) hist, `enable_categorical`, early stopping 200
- CatBoost: GPU, early stopping 200. logloss 기준이면 metric_period 1로 매 iteration 판단하고 AUC는 CPU에서 기록용으로 계산한다
- RandomForest: sklearn, early stopping 없음
- 학습 곡선: fold마다 학습셋·검증 fold의 AUC와 logloss를 iteration별로 기록해 `curves.npz`, `curves.png`로 남긴다(`src/curves.py`). 학습셋 지표는 기록용이고 early stopping은 검증 fold로만 한다. LightGBM은 학습셋 AUC 계산 때문에 학습 시간이 약 2배다. CatBoost는 학습셋 AUC를 계산하지 않는다
- 피처 중요도: GBDT는 fold 평균 gain 비중을 `importance.csv`로 남기고 그룹별 합을 `metrics.json`에 적는다. config `feature_keep`으로 그 표에서 고른 피처만 쓸 수 있다(`src/features.py` `select_features`, 난수 열보다 gain이 큰 피처만 남기는 규칙)
- 앙상블: 멤버의 `oof.npy`/`pred.npy`를 `src/blend.py`로 결합. 재학습 없음
- 현재 구조: 3단계 스태킹 (`132-stack-meta-reg`). 1단계는 멤버 46개의 OOF 예측이다. 멤버는 입력(원본·파생 피처)과 계열(GBDT·신경망·그 밖)로 여섯 묶음으로 나뉜다(config `member_groups`). 2단계는 메타 18개다. 보는 멤버(전체, 계열별, 입력별, 069의 22개)와 모델(LR의 규제 L2·L1과 강도, 정규 순위 입력, 순위 손실 LR, 잔차·단조 XGBoost, MLP)이 메타마다 다르다. LR 메타는 멤버 logit에 소수 자릿수 원-핫 40열과 값별 사기율 target encoding 18열을 함께 넣는다. 3단계는 메타 OOF의 nested 가중 logit 평균(`src/blend.py` `weight_logit`)이다. 가중치 거의 전부가 멤버 전체를 보는 L1 규제 LR 메타(liblinear, C 0.003~0.03)에 간다 — 상관된 멤버 가운데 하나씩만 남기는 희소 결합이다. 3단계 점수는 그 L1 메타 하나와 같은 수준이라, 3단계는 사실상 메타 선택기다. 계수가 큰 멤버는 `068` RealMLP, `093` 가산 혼합 표현 XGBoost, 얕은 `022`·`031`, 음수 보정인 깊은 `025`다. GBDT 멤버의 early stopping은 모두 logloss 기준이다. 이전 구조는 같은 22개 멤버를 LR 하나로 결합한 `069-stack-prune`, 그 전은 멤버 수를 늘려 온 단일 LR 스태킹 `067`·`063`·`043-stack-fe-member`, 041 멤버 없는 `042-stack-te`, target encoding 없는 `039-stack-digit`, 자릿수도 없는 `033`, 3모델 동일 가중 rank 평균(`017-ens-esll`). RandomForest는 동일 가중으로 넣으면 손해라 제외. 개별 모델은 앙상블 멤버로 다루고 단일 모델끼리의 우열로 판정하지 않는다

nested 규칙(2026-11-17) 전의 실험은 early stopping 지점을 점수를 매기는 fold에서 골라 OOF AUC가 약간 낙관적이다(`현재 상태`의 `early stopping 편향`). 그 편향은 멤버마다 달라(학습률 고정 신경망이 크다), 스태킹 구조끼리의 비교에서 상쇄되지 않았다. nested 멤버는 학습 행이 90%라 OOF가 이전 결과보다 낮다. 그래서 nested 실험은 nested 대조와만 비교한다 — 단일 멤버는 `exp/165-nested-es/<exp_id>`, 채택 구조는 그 멤버로 다시 쌓은 `167-stack-meta-reg-nested`다.

## 현재 상태

- best: `132-stack-meta-reg` (채택) — 현재 구조(`모델` 절). 최종 제출 후보이고, 제출 파일은 원래 멤버로 만든 것이다. 멤버의 멈춤 시점을 검증 fold로 고르지 않게 다시 만든 nested 비교(`166`~`168`, 진행중)에서 069·122 구조보다 5개 fold 모두 높았다. 원래 OOF로는 `140-stack-new-members` (기각)와 그 위의 `145`·`161`이 조금 더 높다. 그러나 nested 비교에서 그 차이는 신경망 멤버(134·133)의 epoch 선택 편향으로 드러나 best로 두지 않는다. 이전 채택 구조는 `069-stack-prune` (채택) — 멤버 22개를 LR 하나로 결합한 구조. 메타 10개인 `122-stack-multi-meta-wide` (보류(중립))는 public LB가 가장 높지만, nested 비교에서는 069와 같은 수준이고 132와는 test 예측이 거의 같다. 같은 계열의 변형으로 멤버를 75개로 늘린 `131-stack-wide-75` (진행중)는 132와 같은 수준이다. target encoding 없는 best는 `080-stack-no-te` (채택) — 최종 제출 2개를 나눠 고를 때의 짝(보험). 자릿수까지 없는 best는 `033-stack-l2-lr-shallow` (채택). 단일 모델 best는 `068-realmlp-nols` (채택, 03-nn), GBDT best는 `093-xgb-te-joint` (기각 — 단일 모델 점수는 가장 높지만 069에 더했을 때 기여가 없다. 다중 메타의 L1 메타에서는 계수 상위로 남는다), 채택된 GBDT best는 `047-xgb-fe-noorig`, 채택된 단일 모델은 `041-xgb-fe-all`. 069에 입력 표현을 바꾼 멤버를 더한 `094-stack-fe-glmm`·`103-stack-nn-repr` (둘 다 기각)은 069와 같은 수준이라 best를 바꾸지 않는다
- 줄기: `167-stack-meta-reg-nested` (작업 — 채택 구조 132를 nested 멤버로 다시 쌓은 판. nested 규칙 이후 다음 메타·멤버 실험은 이 머리를 확장하고 이것과 비교한다. 멤버는 `exp/165-nested-es/`에 있다), `132-stack-meta-reg` (고정 — 채택 구조이자 최종 제출 후보. 학습 행 100% 멤버로 만든 제출 파일. 메타 4개로 줄인 141·145 줄기는 기각됐고, 그 위에서 판정 전인 `161`·`173`의 대조는 145다), `069-stack-prune` (고정 — 이전 채택 구조. nested 비교 `166`의 원래 쪽 기준), `080-stack-no-te` (고정: target encoding 없는 최종 제출 짝(보험). 소수 자릿수는 쓴다)
- 기준: `001-lgbm-base`
- 변동폭: 0.00014 — `001-lgbm-base` seed 42/43/44의 OOF AUC 표준편차(ddof=1). 1 run 1.3분 < 15분이라 3-seed 방식. folds.csv는 고정하고 모델 seed만 바꿨다
- early stopping 편향: 약 +0.0002 — `001-lgbm-base` seed 42 곡선에서 fold마다 자기 best iteration의 AUC와 나머지 4개 fold best iteration 중앙값에서의 AUC를 비교한 차이(fold별 +0.00007~+0.00028, 평균 +0.00018). 변동폭과 같은 성격의 평가 방식 수치라 여기에 둔다. AUC 기준 early stopping일 때의 값이고, logloss 기준(현재)에서는 AUC 최고점 선택이 빠져 이보다 작다. 같은 방식으로 잰 현재 멤버별 값은 `140` 항목에 있다(얕은·FE GBDT는 대부분 이보다 작고, 학습률 고정 신경망은 크다). 학습 fold 안 홀드아웃으로 다시 만든 멤버(`165`)의 하락폭은 학습 행 감소 몫이 섞여 이 편향의 크기로 쓰지 않는다
- LB: `006-ens-3model`, `030-stack-l2-lr`, `033-stack-l2-lr-shallow` (수치는 `exp/ensemble.md`), `039-stack-digit` (`exp/feature.md`), `042-stack-te` (`exp/encoding.md`), `043-stack-fe-member`, `063-stack-tabm-fe`, `067-stack-realmlp`, `069-stack-prune`, `080-stack-no-te`, `122-stack-multi-meta-wide`, `132-stack-meta-reg`, `140-stack-new-members` (`exp/ensemble.md`) 제출함. (OOF, LB) 쌍 13개의 순위 상관은 높게 유지된다(수치는 140 항목). 상위 일곱(043·063·067·069·122·132·140)은 OOF 차이가 public 짝 비교 노이즈와 같은 크기라 public LB로 순서를 가를 수 없다. CV-LB 진단은 패턴 A 유지, 로컬 검증을 계속 신뢰하되 멤버 추가로 얻은 OOF 개선은 test에서 절반쯤으로 본다. 신경망 멤버가 섞인 스태킹 구조끼리는 nested 멤버로 비교한다 — 그렇게 본 순서(132 > 122 ≈ 069, 140 계열은 132보다 조금 낮음)는 public LB의 132 > 069 > 140과 맞는다(`docs/competition-spec.md` 결정 기록)

## 다음 후보

- [ ] 입력 표현 네 가지 재활용 (feature·encoding) — 069에 하나씩 더하는 방향은 닫혔다. 얕은 XGBoost(`094`, 기각), RealMLP·TabM(`103`, 기각) 세 계열 모두에서 069에 더한 것이 없었다. 현재 구조 132에는 얕은 XGBoost 입력으로 만든 `090`~`093` 네 멤버가 들어 있고, L1 메타가 그중 `093`·`090`에 큰 계수를 준다(기존 GBDT 멤버의 몫을 나눠 가진 것으로 본다, `122` 항목). 신경망 입력으로 만든 멤버는 현재 구조에 없다. 시험하지 않은 것은 `052` LR 입력, 메타 모델 입력, 그리고 069와 다른 구조(멤버 수가 적거나 target encoding이 없는 `080` 쪽)다. 다시 쓸 때 켜는 방법:
  - 주기 표현 `fourier` 78열 — config `features`에 `fourier` 추가. `src/features.py` `_fourier`. 자릿수 위상(소수부·센트 자리·잔고 100단위를 감은 각도), 연속형 6개의 분위수 위치, 카드 나이 12개월·고객 나이 10년 주기의 sin·cos. 타깃을 쓰지 않는다. 정의는 `090`, 신경망 입력은 `097`·`101`
  - 타깃 미사용 임베딩 `emb` 31열 — config `features`에 `emb` 추가. `src/features.py` `_emb`(`_dae_embed`, `_cooc_embed`). 잡음 제거 오토인코더 병목 16 + 복원 오차 1(`dae_*`), 범주·정수·bool·구간 토큰의 동시 등장 8(`tok_*`), 자릿수 토큰의 동시 등장 6(`dg_*`). train+test로 한 번 학습해 `data/processed/fe_emb_v1_999944.npz`에 캐시하고, 캐시가 없으면 다시 학습한다. 정의는 `091`, 신경망 입력은 `098`·`102`
  - GLMM target encoding — config `target_enc.method: glmm` (기본은 `mest`, 고정 평활). `src/target_enc.py` `glmm_encode`. 키마다 수준 효과의 분산 τ를 추정해 당기는 강도를 정한다. 열 이름과 개수가 그대로라 다른 설정을 바꿀 필요가 없고, 키별 τ는 실험 디렉토리의 `glmm_tau.json`에 남는다. 정의는 `092`, 신경망 입력은 `095`·`099`
  - 가산 혼합 모형 `gj_*` 50열 — config `target_enc.joint: {sweeps: 8}`. `src/target_enc.py` `JointGLMM`. 주효과 키 49개를 한 모형에 넣은 키별 부분 효과 49열과 그 합 `gj_eta`. fold 규칙은 target encoding과 같다. fold마다 따로 맞춰 fold 사이 눈금이 어긋나는 점은 `100`에 적었다. 정의는 `093`, 신경망 입력은 `096`·`100`
  - `feature_keep`으로 열을 고르는 멤버에는 `feature_keep.also`로 더한다(047의 중요도 표에는 이 열들이 없다). 그룹 전체를 넣으려면 `{from: exp/090-xgb-fe-fourier/importance.csv, groups: [fourier], always: [fourier]}`, 트리가 실제로 쓴 열만 넣으려면 `{from: exp/093-xgb-te-joint/importance.csv, groups: [te_joint]}`. `emb`는 `091`의 표를 쓴다
  - `090`~`093`(132의 멤버)과 신경망 입력 변형 `095`~`102`는 디렉토리와 예측이 있다. 스택 `094`·`103`의 디렉토리는 정리로 지웠다. 지운 실험의 config는 git 이력에서 꺼낸다: `git checkout $(git rev-list -n 1 HEAD -- exp/094-stack-fe-glmm/config.yaml)^ -- exp/094-stack-fe-glmm`
- [ ] 피처 추리기 (feature) — 047에 적용했다(`159`, config `feature_keep`으로 047 중요도 표에서 고른 열 + 원본 24개). 단일 모델로는 seed를 바꿔도 047보다 조금 높고 학습 시간이 절반이지만, 스택에 더하면 047의 몫을 넘겨받을 뿐이다(`161`). 남은 것: 고르는 기준이 검증 fold를 간접으로 본 낙관의 크기(fold마다 그 fold 모델의 gain만으로 고르는 nested 선택 — 중요도 표에 fold별 gain을 남기도록 고쳐야 한다), 다른 FE GBDT 멤버(`136` CatBoost, `110`·`121` HGB)에 같은 추리기
- [ ] 새 입력 표현 열 가지 재활용 (feature·encoding) — 얕은 XGBoost(047)의 입력으로는 스택에 더한 것이 없다(`161`). `068` RealMLP의 입력으로도 이웃 거리(`171`)·값 격자(`172`) 두 가지는 더한 것이 없다(`173`). 코드와 config 키는 남아 있고 현재 구조의 어느 멤버도 쓰지 않는다. 시험하지 않은 것은 RealMLP 입력으로서의 나머지 여덟 가지, `134` MLP-PLR(스택에서 계수가 가장 큰 멤버)의 입력, 메타 모델 입력이다. 그룹에 NaN이 있어도(`gap`) pytabkit 신경망 경로는 학습 fold 중앙값으로 채운다. 켜는 방법:
  - 타깃 미사용 그룹 — config `features`에 추가 (`src/features.py`): `pmi`(조합 키의 동시 등장 lift, `162`), `gap`(연속형 값 격자의 이웃 구조, `163`), `latent`(소수 자릿수만의 잠재 계층 모형, `164`), `resid2`(나머지 16개 컬럼의 조건부 예측·잔차·놀람도, `169`), `origx`(`orig` 중 원본 라벨을 쓰지 않는 열, `153`), `daew`(병목 없는 넓은 잡음 제거 오토인코더의 활성값 주성분과 컬럼별 복원 오차, `170`). `latent`·`resid2`·`daew`는 `data/processed/fe_*_v1_999944.npz`에 캐시하고 없으면 다시 만든다
  - target encoding 옵션 — config `target_enc`의 키 (`src/target_enc.py`): `rowstat: true`(인코딩 logit의 행 방향 요약 `tr_*`, `154`), `zstat: true`(수준이 많은 키의 유의성 `tz_*`·행 수 `tn_*`, `155`), `multi_smooth: [3, 300]`(다른 평활로 다시 계산한 `ts<평활>_*`, `156`), `valid: avg3`(검증·test 행을 3개 fold 조합의 평균으로, `157`)
  - 클래스 조건부 이웃 거리 — config 최상위 `class_knn: {}` (`src/class_knn.py`, `158`). target encoding과 같은 fold 규칙으로 fold마다 붙으므로 `target_enc`와 함께만 쓴다
  - `feature_keep`으로 열을 고르는 멤버에는 `feature_keep.also`로 그룹 전체를 더한다. 예) `{from: exp/163-xgb-fe-gap/importance.csv, groups: [gap], always: [gap]}`. target_enc 옵션과 class_knn의 열은 `feature_keep`과 무관하게 항상 붙는다
  - 넓은 오토인코더의 활성값 전체(3,072차원)를 신경망 입력으로 쓰는 방식은 만들지 않았다. 100만 행에 12GB라 열로 둘 수 없고, 활성값을 GPU에서 즉석 계산해 넘기는 모델이 필요하다
- [ ] nested 멤버의 refit (training) — `es_holdout`으로 다시 만든 멤버(`165`)는 학습 행이 90%라 OOF 절대값이 비관적이고, test 예측도 약할 수 있다. 홀드아웃에서 정한 반복 수(×1/0.9)로 학습 fold 전체에 다시 학습하면, 선택 편향만 빠지고 학습 행은 줄지 않는다. 그러면 원래 멤버와 같은 조건에서 편향의 크기를 직접 잴 수 있고, nested 구조 비교를 제출 파일 수준으로 만들 수 있다. 비용은 이번 재학습과 비슷하다(4~5시간). `src/train.py`에 refit 단계를 더해야 한다
- [ ] 3단계 단순화 (ensemble) — nested 스택 셋(`166`~`168`)과 원래 `132`·`145` 모두에서 3단계가 가장 좋은 L1 메타 하나보다 조금 낮았다. fold마다 가중치가 달라 생기는 눈금 어긋남 몫으로 본다. 3단계 대신 L1 메타 하나(C 고정)나 동일 가중 평균으로 바꾸면, 메타 학습 시간도 줄어든다. C를 OOF로 고르는 낙관은 C 0.003~0.03이 평평해 작다(`132` 항목)
- [ ] 041 피처 그룹별 기여 분리 (feature) — 15개 그룹을 한꺼번에 넣어 어느 그룹이 이득을 냈는지 모른다. gain이 몰린 target encoding만, 원본 참조(`orig`)만 넣은 재학습으로 가른다
- [ ] 메타 target encoding의 두 무리 분해 (encoding) — `042`의 계수가 양(값 단위 신호: 잔고·시간·금액·나이·가맹점 위험)과 음(약한 저카디널리티 변수 수축)으로 갈렸다. 둘을 따로 넣어 이득이 어디서 오는지 본다. 수축 쪽이 크면 멤버 단 규제(범주 처리·L2) 강화로 옮긴다
- [ ] OOF 차이가 뚜렷한 실험(예: `004-rf-base`, `001-lgbm-base`) 추가 제출로 (OOF, LB) 쌍 보강 — 패턴 A 판정에 쓴 5개는 모두 앙상블·스태킹이라 OOF 범위가 좁다
- [ ] 얕은 모델 튜닝 (training) — 세 라이브러리 모두 얕게 하면 5개 fold 모두 좋아졌다(`022`, `031`, `032`). 더 얕게(LGBM 리프 3~4, XGB 깊이 2, CAT 깊이 3)와 학습률·규제 조정
- [ ] CatBoost depth·lr 조정 (training) — best iteration이 578~1082로 수렴 여유
- [ ] 규제·트리 크기 튜닝 (training) — L2(`reg_lambda`/`l2_leaf_reg`), L1(`reg_alpha`), `num_leaves`·`min_child_samples`·학습률. 지금은 튜닝 없이 기본값 수준이고 L1은 0. lr 0.05에서 트리 200~350개에 멈춰 과적합이 일찍 시작된다. 사기 비율 1.67%라 행당 hessian이 작아 같은 λ라도 작은 리프를 강하게 줄인다
- [ ] 원본 데이터를 다른 방식으로 쓰기 (data) — 학습 행 추가는 표시 피처를 붙여도 효과 없음(`037`, `038`). 원본 행만으로 학습한 멤버(`143`)도 스택에 더한 것이 없다(`145`). 원본 라벨 정보는 `041-xgb-fe-all`·`048-xgb-fe-note`의 `orig` 그룹으로 이미 스택에 들어 있다. 남은 방법: 원본 행 가중치 조정
- [ ] 스택 기준의 구간 전용 모델 (data) — 047 기준 구간 전용 모델은 047보다 위쪽 순서를 낫게 하지만(`147`) 스택이 그 구간에서 이미 더 낫다(`148`). 기준을 스택 OOF로 바꿔 스택 상위 30%로 학습하고 상위 5% 순서와 섞는다. config train_rows.ref에 스택 실험을 넣으면 된다(`src/train.py` run_seed, apply 키). 결과는 스택 예측을 다시 배정한 것이라 멤버가 아니라 3단계 뒤 단계로 비교한다. 047 기준 147 순서를 스택 상위 5%에 섞은 사후 계산은 스택보다 낫지 않았다
- [ ] 범주 조합 재시도 (feature) — `009`는 LightGBM 범주 기본 처리에서 크게 나빠졌다. 범주 규제 강화(cat_smooth·min_data_per_group) 또는 CatBoost에서만 다시 본다. 비율·빈도 피처는 LightGBM 단독(`007`, `008`)과 3모델 앙상블(`013`) 모두에서 효과가 없어 후보에서 뺐다
- [ ] 이상 탐지 모델 재활용 (feature·ensemble) — 이상 점수를 069에 1단계 멤버로 더하는 방향은 닫혔다(`072`·`074`·`075`·`078`·`079` 기각: 입력 표현·모델·점수 방식을 바꾼 다섯 변형 모두 기여 0). 현재 구조 132의 멤버 풀에는 `070`·`076` Isolation Forest와 `073` 오토인코더가 들어 있다. 모델은 `src/anomaly.py`(config `model.type: iforest | ae`)에 있어 다른 쓰임으로 다시 볼 수 있다. 출발점은 파생 피처 입력 Isolation Forest `076-iforest-fe`(보류(유망)). 남은 축: target encoding을 뺀 입력으로 '정상에서 벗어남'만 남긴 점수
