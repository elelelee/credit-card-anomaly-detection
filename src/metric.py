import numpy as np
from sklearn.metrics import roc_auc_score


def competition_metric(y_true, y_pred):
    """ROC AUC (is_fraud에 대한 예측 확률 vs 실제 타깃). docs/competition-spec.md의 정의를 따른다.

    대표 점수는 fold 평균이 아니라 전체 OOF 예측에 대한 AUC 1개다.
    fold별 AUC는 같은 함수를 fold마다 따로 호출해서 구한다.

    동점은 0.5로 센다(Mann-Whitney U와 같은 정의). 그래서 상수 예측은 정확히 0.5다.
    검증: `python src/metric.py`가 손계산 사례와 일치하는지 확인한다.
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError(f"길이 불일치: y_true {y_true.shape} vs y_pred {y_pred.shape}")
    if not np.isfinite(y_pred).all():
        raise ValueError("y_pred에 NaN/inf가 있다")
    if np.unique(y_true).size != 2:
        raise ValueError("y_true에 두 클래스가 모두 있어야 AUC가 정의된다")
    return float(roc_auc_score(y_true, y_pred))


if __name__ == "__main__":
    # 손으로 계산한 값. AUC = (양성>음성 쌍 수 + 0.5 * 동점 쌍 수) / (양성 수 * 음성 수)
    cases = [
        # 완전 예측: 모든 (양성, 음성) 쌍에서 양성이 위 → 4/4
        ("완전 예측", [0, 0, 1, 1], [0, 0, 1, 1], 1.0),
        # 상수 예측: 4쌍 모두 동점 → 4*0.5/4
        ("상수 예측(0.5)", [0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5], 0.5),
        # 상수 예측(타깃 평균, 불균형): 2*8쌍 모두 동점 → 0.5
        ("상수 예측(평균)", [0] * 8 + [1] * 2, [0.2] * 10, 0.5),
        # 역순: 모든 쌍에서 음성이 위 → 0/4
        ("완전 역순", [0, 0, 1, 1], [1, 1, 0, 0], 0.0),
        # 쌍: (.35>.1 승) (.35<.4 패) (.8>.1 승) (.8>.4 승) → 3/4
        ("일반 사례", [0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8], 0.75),
        # 쌍: (.5>.2 승) (.5=.5 동점) → (1 + 0.5)/2
        ("동점 포함", [0, 0, 1], [0.2, 0.5, 0.5], 0.75),
    ]
    for name, y, p, expected in cases:
        got = competition_metric(y, p)
        status = "OK " if abs(got - expected) < 1e-12 else "FAIL"
        print(f"[{status}] {name}: 손계산 {expected:.5f} / 함수 {got:.5f}")
        assert status == "OK ", name
    print("metric 검증 통과")
