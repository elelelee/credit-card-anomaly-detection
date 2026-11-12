# 실험 기록 형식

축 파일(`exp/<축>.md`)의 항목 형식 참조용이다. **규칙은 `CLAUDE.md`에 있다.** 이 파일은 형식만 보여준다.

## 항목 형식

제목: `` ## `<exp_id>` — <바꾼 것 요약> · <판정> ``

필드는 세팅 시 이 대회(ROC AUC · `folds.csv` 기반 k-fold)에 맞게 확정한 것이다. 확정 후 바꾸지 않는다.

```
- 파이프라인: `NN-이름`
- 대조: `<exp_id>` (OOF AUC · 대조가 미판정이면 그 사실도 적는다)
- 바꾼 것: 한 줄. config.yaml의 어느 키를 무엇에서 무엇으로 바꿨는지
- 조건: folds.csv(버전) · seed · 학습 데이터(train만 / train+원본) · 대조와 다른 점 · 설정은 exp/<exp_id>/config.yaml
- 결과: OOF AUC 0.xxxxx · fold별 [f0, f1, f2, f3, f4] · fold std 0.xxxxx · (시드 반복 시) seed별 [..] · 소요 시간 · LB 0.xxxxx(제출했으면)
- 가설: 왜 이 변경이 효과가 있을 거라고 봤는가
- 해석: 세 신호(개선폭 대 변동폭, 일관성, 분산 변화)를 각각 읽고, 왜 그렇게 나왔는지 판단
```

필드별 규칙:

- **결과의 대표값은 전체 OOF AUC다.** fold AUC의 평균이 아니다. AUC는 순위 기반이라 두 값이 다르고, 섞어서 쓰면 실험끼리 비교가 안 된다.
- 수치는 **소수 5자리**로 적는다. 이 대회는 LB 상위권 차이가 다섯째 자리에서 갈린다.
- fold별 AUC 5개는 반드시 남긴다. 이게 없으면 일관성과 분산 변화를 읽을 수 없다.
- 개선폭은 대조의 OOF AUC와의 차이다. 비교 기준이 되는 변동폭은 해당 파이프라인 문서의 `현재 상태 > 변동폭`에 있다.

## 예시

아래 수치와 피처 이름(가맹점 등)은 형식을 보여주기 위한 가상의 값이다. 실제 컬럼은 `EDA.md`를 본다.

**`exp/data.md` — 판정이 명확한 경우**

```markdown
## `006-add-original` — 원본 데이터 병합 · 진행중

- 파이프라인: `01-gbdt`
- 대조: `003-lgbm-base` (OOF AUC 0.95281)
- 바꾼 것: 학습 데이터에 원본(Credit Card Fraud Detection 2026) 행을 추가. 검증 fold는 대회 train 행만으로 계산
- 조건: folds.csv v1, seed=42, train+원본, 그 외 003과 동일 · exp/006-add-original/config.yaml
- 결과: OOF AUC 0.95334 · fold별 [0.95301, 0.95362, 0.95318, 0.95349, 0.95340] · fold std 0.00024 · 6분 · LB 0.95327
- 가설: 합성 데이터는 원본의 패턴을 노이즈와 함께 옮겨온 것이라, 원본을 같이 보여주면 진짜 신호를 더 잘 잡는다.
- 해석: 개선폭 +0.00053으로 변동폭(3-seed std 0.00012)의 약 4배. 5개 fold 모두 개선(003 대비
  +0.00041~+0.00066). fold std는 0.00027 → 0.00024로 비슷. LB도 같은 방향(+0.00038).
  원본 행은 검증에 넣지 않았으므로 검증이 오염되지 않았다.
```

**`exp/encoding.md` — 신호가 엇갈리는 경우**

```markdown
## `011-te-merchant` — 가맹점 범주 target encoding · 진행중

- 파이프라인: `01-gbdt`
- 대조: `006-add-original` (OOF AUC 0.95334, 미판정)
- 바꾼 것: 가맹점 범주를 LightGBM 기본 범주 처리 → fold 내부 target encoding(smoothing=20)
- 조건: folds.csv v1, seed=42, train+원본, 그 외 006과 동일 · exp/011-te-merchant/config.yaml
- 결과: OOF AUC 0.95349 · fold별 [0.95288, 0.95401, 0.95335, 0.95371, 0.95352] · fold std 0.00041 · 7분
- 가설: 가맹점 카디널리티가 높아 트리가 범주 분할을 과적합하고 있다.
- 해석: 신호가 엇갈림. 개선폭 +0.00015로 변동폭(0.00012) 바로 위. fold 0만 하락(-0.00013)하고
  나머지 4개는 개선. fold std는 0.00024 → 0.00041로 커짐. 판정을 가를 축: 추가 시드(3 run, 약 20분),
  006과의 예측 상관(기존 oof.npy로 바로 계산 가능).
```

두 예시 모두 `결과`에서 세 신호(개선폭 대 변동폭, 일관성, 분산 변화)가 읽힌다.

## 산출물

`exp/<exp_id>/` 안에 다음을 둔다.

| 파일 | 내용 |
|---|---|
| `config.yaml` | 이 실험의 전체 설정. 재현의 기준 |
| `oof.npy` | train 행 순서의 OOF 예측 확률 (folds.csv의 id 순서) |
| `pred.npy` | test 행 순서의 예측 확률 (fold 모델 평균) |
| `metrics.json` | OOF AUC, fold별 AUC, fold std, seed별 결과, 소요 시간 |
| `curves.npz` | 대표 seed의 fold별 학습 곡선 (iteration별 학습·검증 AUC, logloss). 반복 학습 모델만 |
| `curves.png` | `curves.npz`의 plot. 결과를 보고할 때 함께 보여준다 |

제출 파일은 `sub/<exp_id>.csv`.

## 축 파일 머리말

축 파일은 아래 세 줄로 시작한다. 규칙을 다시 쓰지 않는다.

```markdown
# <축 이름> 실험 기록

<이 축이 무엇을 바꾸는 실험인지 한 줄>. 규칙은 `CLAUDE.md`, 형식은 `exp/TEMPLATE.md`.
```
