"""RBF 커널 SVM 근사. train.py의 fit_predict(kind="svm_rbf")가 부른다.

커널 SVM을 그대로 풀면 학습 fold 56만 행의 커널 행렬이 약 1.25 TB라 RAM(15GB)에 들어가지 않는다. 그래서 RBF 커널
k(x, x') = exp(−γ‖x − x'‖²)을 D차원 무작위 푸리에 특성 φ(x) = √(2/D)·cos(Wx + b)의 내적으로 근사한다
(W ~ N(0, 2γ), b ~ U(0, 2π), Rahimi & Recht 2007). 그 위에서 107-svm-fe와 같은 목적함수
½‖w‖² + C·Σ max(0, 1 − yᵢ(w·φᵢ + c))² (squared hinge + L2, 절편 c는 규제 없음)를 GPU 전체 배치 L-BFGS로 푼다.

입력은 knn.py와 같은 전처리다(고유값 많은 수치 → 학습 fold 분위수 정규, 나머지 → 표준화, 범주 원핫 × cat_weight).
파생 피처의 결측은 변환 뒤 0(anomaly.py·nn.py와 같은 규칙). γ를 정하지 않으면 학습 fold 표본의 제곱 거리 중앙값의 역수다
(median heuristic — 커널 폭이 행 사이 전형적인 거리와 같아진다).
점수는 linear.py처럼 학습 fold 표본 1차원 LR로 확률로 바꾼다.
"""
import numpy as np
import torch

from anomaly import _calibrate
from knn import _features


def fit_predict_svm_rbf(cfg, seed, X_tr, y_tr, X_va, y_va, X_te, cat_cols):
    p = dict(cfg.get("params", {}))
    D, C, gamma = int(p.get("n_features", 1024)), float(p.get("C", 1.0)), p.get("gamma")
    dev = torch.device("cuda")
    ref, (q_va, q_te) = _features(X_tr, [X_va, X_te], cat_cols, p.get("onehot_max_unique", 30),
                                  p.get("cat_weight", 0.5), seed)
    ref, q_va, q_te = (np.nan_to_num(a, nan=0.0) for a in (ref, q_va, q_te))
    g = torch.Generator(device="cpu").manual_seed(seed)
    if gamma is None:
        i = torch.randint(len(ref), (4000,), generator=g)
        a = torch.from_numpy(ref[i[:2000].numpy()])
        b = torch.from_numpy(ref[i[2000:].numpy()])
        gamma = float(1.0 / ((a - b) ** 2).sum(1).median())
    W = (torch.randn(ref.shape[1], D, generator=g) * np.sqrt(2 * gamma)).to(dev)
    b0 = (torch.rand(D, generator=g) * 2 * np.pi).to(dev)

    @torch.no_grad()
    def phi(A, chunk=65536):
        # 결과를 먼저 잡고 조각마다 채운다. 조각을 모아 cat하면 조각들과 결과가 함께 GPU에 있어 2배가 든다
        # (train 전체 70만 행 × 2048 = 5.3GiB → 10.7GiB로 8GB GPU를 넘는다). 값은 같다
        out = torch.empty(len(A), D, device=dev)
        for i in range(0, len(A), chunk):
            out[i:i + chunk] = torch.cos(torch.from_numpy(A[i:i + chunk]).to(dev) @ W + b0)
        return out.mul_(np.sqrt(2.0 / D))

    F = phi(ref)
    y = torch.from_numpy(np.where(y_tr == 1, 1.0, -1.0).astype(np.float32)).to(dev)
    w = torch.zeros(D, device=dev, requires_grad=True)
    c = torch.zeros(1, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([w, c], lr=1, max_iter=int(p.get("max_iter", 500)), history_size=20,
                            tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn="strong_wolfe")
    n = len(y)

    def closure():
        opt.zero_grad()
        m = (1 - y * (F @ w + c)).clamp_min(0)
        loss = (0.5 * (w * w).sum() + C * (m * m).sum()) / n  # n으로 나눠도 해는 같다 (L-BFGS 수치 안정용)
        loss.backward()
        return loss

    opt.step(closure)
    it = int(opt.state[opt._params[0]]["n_iter"])
    print(f"    svm_rbf: γ {gamma:.4g} · D {D} · L-BFGS {it}회 · 목적함수 {closure().item():.6f}", flush=True)

    @torch.no_grad()
    def score(A):
        return (phi(A) @ w + c).cpu().numpy().astype(np.float64)

    cal = np.random.default_rng(seed).choice(len(ref), size=min(200_000, len(ref)), replace=False)
    with torch.no_grad():  # F[cal]로 행을 복사하지 않고(1.5GiB) 점수를 낸 뒤 고른다
        s_cal = (F @ w + c)[torch.from_numpy(cal).to(dev)]
    to_p = _calibrate(s_cal.cpu().numpy().astype(np.float64), y_tr[cal])
    del F
    torch.cuda.empty_cache()
    return to_p(score(q_va)), to_p(score(q_te)), it, None
