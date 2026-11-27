"""그래프 신경망 멤버 (config model.type: gnn). train.py의 fit_predict(kind="gnn")가 run_seed의 nested 분할로 부른다.

이 데이터에는 카드·고객·가맹점 ID와 시간 축이 없다(`EDA.md` `행의 단위`·`그룹 축`). 그래서 그래프를 만들어 쓴다.
노드는 train+test 행 전부다(transductive). model.params.graph로 두 가지 중 하나를 고른다.

- knn (이웃 그래프): 행 ↔ 행. 라벨 미사용 열을 train+test로 분위수 정규화·표준화하고 PCA d차원으로 줄인 공간에서
  유클리드 k-최근접 이웃(자기 제외). 2층 GraphSAGE(평균 모으기)다. 첫 층의 이웃 평균은 입력에 대해 선형이라 미리 계산한다(A·F).
  둘째 층은 직접 이웃의 첫 층 출력을 모은다. 머리에는 자기 행 인코딩, 둘째 층 출력, 직접 이웃 라벨 요약이 들어간다.
  라벨 요약은 이웃 중 fit 행의 비율, fit 이웃의 평활 사기율, 거리 가중 사기율, 사기 수다.
- value (값 그래프): 행 ↔ (키, 값) 노드의 이분 그래프. 키는 target encoding 키(features.te_keys, params.key_groups 포함).
  값 노드 표현은 그 값을 가진 행들(train+test)의 라벨 미사용 피처 평균(PCA 공간), log 행 수, 키 임베딩을 받는 MLP다.
  행은 자기 값 노드들을 주의 가중 평균과 단순 평균으로 모은다. 머리에는 자기 행 인코딩과 모은 값 표현이 들어간다.
- none (대조): 같은 자기 행 인코딩·머리에서 그래프만 뺀 MLP. 그래프의 몫을 이것과의 차이로 잰다.

라벨 규칙(nested):
- 라벨을 입력으로 쓰는 것은 fit 행(바깥 fold k와 멈춤용 holdout을 뺀 학습 행)의 라벨뿐이다. holdout은 epoch 멈춤에만 쓴다.
- 이웃·값 노드로 모으는 피처는 라벨을 쓰지 않은 열만이다. target encoding 계열 열(te_*, tr_* 등)은 다른 행의 라벨을 담고 있다.
  이웃의 그 열을 모으면 2단계를 거쳐 자기 라벨이 돌아올 수 있다. 자기 행의 target encoding 열(fold 규칙을 지킨 값)은 머리에만 들어간다.
- knn의 이웃 라벨은 마지막 층에서 직접 이웃 1단계로만 쓴다. 이웃의 은닉 상태에는 라벨을 싣지 않는다.
  2층 메시지 전달에 라벨을 실으면 이웃의 이웃인 자기 자신의 라벨이 돌아온다.
- value는 라벨을 쓰지 않는다.

그래프·PCA 공간·키 코드는 라벨을 쓰지 않으므로 한 번 만들어 같은 프로세스의 fold·seed가 함께 쓴다(_CACHE).
학습 루프는 src/nn.py와 같은 방식이다. holdout logloss로 epoch를 멈추고 best epoch의 가중치로 예측한다.
곡선은 epoch마다 fit 행 표본(10만 행)과 holdout의 AUC·logloss를 남긴다.
"""
import copy
import re
import time

import numpy as np
import torch
from sklearn.metrics import log_loss
from sklearn.preprocessing import QuantileTransformer, StandardScaler

from metric import competition_metric
from nn import _prep

LABEL_PREFIX = ("te_", "tr_", "tz_", "tn_", "gj_", "cknn")
_CACHE = {}


def label_free(c):
    """대회 라벨을 쓰지 않은 열인가. 난수 기준선 열(noise_*)도 거리 공간을 흐리므로 뺀다."""
    return not (c.startswith(LABEL_PREFIX) or re.match(r"ts\d", c) or c.startswith("noise_"))


def _dev():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _global_space(frames, ids, cols, d, max_u, seed=0):
    """라벨 미사용 열을 전체 행 순서로 모아 분위수 정규화·표준화 → PCA d차원. (kNN용 점수, 표준화한 모델 입력)."""
    key = ("space", tuple(cols), d)
    if key in _CACHE:
        return _CACHE[key]
    t0 = time.time()
    N = sum(len(i) for i in ids)
    G = np.empty((N, len(cols)), np.float32)
    for f, i in zip(frames, ids):
        G[i] = f[cols].to_numpy(np.float32)
    np.nan_to_num(G, copy=False, nan=0.0)
    rng = np.random.default_rng(seed)
    s = rng.choice(N, size=min(200_000, N), replace=False)
    nu = np.array([len(np.unique(G[s, j])) for j in range(G.shape[1])])
    wide, narrow = np.flatnonzero(nu > max_u), np.flatnonzero(nu <= max_u)
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200_000,
                             random_state=seed).fit(G[s][:, wide]) if len(wide) else None
    ss = StandardScaler().fit(G[s][:, narrow]) if len(narrow) else None
    for i in range(0, N, 100_000):
        if qt is not None:
            G[i:i + 100_000, wide] = qt.transform(G[i:i + 100_000, wide])
        if ss is not None:
            G[i:i + 100_000, narrow] = ss.transform(G[i:i + 100_000, narrow])
    dev = _dev()
    with torch.no_grad():
        Gs = torch.from_numpy(G[s]).to(dev)
        mu = Gs.mean(0)
        _, _, V = torch.pca_lowrank(Gs - mu, q=d, center=False)
        del Gs
        F = np.empty((N, d), np.float32)
        for i in range(0, N, 100_000):
            F[i:i + 100_000] = ((torch.from_numpy(G[i:i + 100_000]).to(dev) - mu) @ V).cpu().numpy()
    del G
    Fin = (F - F.mean(0)) / (F.std(0) + 1e-6)
    print(f"    그래프 공간: 라벨 미사용 열 {len(cols)}개 → PCA {d}차원 · {time.time() - t0:.0f}s", flush=True)
    _CACHE[key] = (F, Fin.astype(np.float32))
    return _CACHE[key]


def _knn(F, k, chunk=256):
    """F의 각 행에서 가장 가까운 k개 행(자기 제외)의 번호와 거리. torch GPU, ‖q‖²+‖r‖²−2q·r."""
    key = ("knn", id(F), k)
    if key in _CACHE:
        return _CACHE[key]
    t0 = time.time()
    dev = _dev()
    R = torch.from_numpy(F).to(dev)
    rn = (R * R).sum(1)
    idx = np.empty((len(F), k), np.int32)
    dist = np.empty((len(F), k), np.float32)
    with torch.no_grad():
        for i in range(0, len(F), chunk):
            q = R[i:i + chunk]
            d2 = (q * q).sum(1, keepdim=True) + rn[None, :] - 2 * q @ R.T
            d2[torch.arange(len(q), device=dev), torch.arange(i, i + len(q), device=dev)] = float("inf")  # 자기 제외
            v, j = torch.topk(d2, k, dim=1, largest=False)
            idx[i:i + chunk] = j.cpu().numpy()
            dist[i:i + chunk] = v.clamp(min=0).sqrt().cpu().numpy()
    del R, rn
    print(f"    k-최근접 그래프: {len(F):,}행 × {k} · {time.time() - t0:.0f}s", flush=True)
    _CACHE[key] = (idx, dist)
    return _CACHE[key]


def _value_nodes(F_in, key_groups):
    """(행 × 키) 값 노드 번호, 값 노드 피처(라벨 미사용 피처 평균, log 행 수), 값 노드의 키 번호."""
    key = ("value", tuple(key_groups), id(F_in))
    if key in _CACHE:
        return _CACHE[key]
    import pandas as pd

    from data import load_features
    from features import te_keys

    t0 = time.time()
    X, _, _, X_te, _ = load_features("train")
    both = pd.concat([X, X_te], ignore_index=True)
    del X, X_te
    assert len(both) == len(F_in), "값 그래프는 data: train의 train+test 행 순서와 같아야 한다"
    codes, offs, n_vals = [], [], 0
    for _, code in te_keys(both, tuple(key_groups)):
        _, inv = np.unique(code, return_inverse=True)
        codes.append(inv.astype(np.int32) + n_vals)
        offs.append(n_vals)
        n_vals += int(inv.max()) + 1
    del both
    V_id = np.stack(codes, axis=1)                        # (N, M) 전역 값 노드 번호
    M = V_id.shape[1]
    key_of = np.repeat(np.arange(M), np.diff(np.r_[offs, n_vals])).astype(np.int64)
    dev = _dev()
    with torch.no_grad():
        Ft = torch.from_numpy(F_in).to(dev)
        S = torch.zeros((n_vals, F_in.shape[1]), device=dev)
        C = torch.zeros(n_vals, device=dev)
        for m in range(M):
            c = torch.from_numpy(V_id[:, m].astype(np.int64)).to(dev)
            S.index_add_(0, c, Ft)
            C.index_add_(0, c, torch.ones(len(c), device=dev))
        VF = (S / C[:, None]).cpu().numpy().astype(np.float32)
        logc = torch.log1p(C).cpu().numpy().astype(np.float32)
    del Ft, S, C
    logc = (logc - logc.mean()) / (logc.std() + 1e-6)
    print(f"    값 그래프: 키 {M}개 · 값 노드 {n_vals:,}개 · {time.time() - t0:.0f}s", flush=True)
    _CACHE[key] = (V_id, VF, logc, key_of)
    return _CACHE[key]


def _neighbor_labels(idx, dist, lab_mask, y_all, prior, a=1.0):
    """직접 이웃 라벨 요약 (N, 4): fit 이웃 비율, 평활 사기율 logit, 거리 가중 평활 사기율 logit, log(1+사기 수)."""
    L = lab_mask[idx].astype(np.float32)                 # (N, k) fit 행인가
    Y = y_all[idx] * L
    n_lab, s = L.sum(1), Y.sum(1)
    w = 1.0 / (dist + np.median(dist[:, 0]) + 1e-6) * L
    rate = (s + prior * a) / (n_lab + a)
    wrate = ((w * y_all[idx]).sum(1) + prior * a * w.mean(1)) / (w.sum(1) + a * w.mean(1) + 1e-12)
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731
    out = np.stack([n_lab / idx.shape[1], lg(rate), lg(wrate), np.log1p(s)], axis=1).astype(np.float32)
    return (out - out.mean(0)) / (out.std(0) + 1e-6)


class GNN(torch.nn.Module):
    def __init__(self, graph, n_num, cards, emb_dim_max, d, hidden, dropout, n_lab=4, n_keys=0, d_key=8):
        super().__init__()
        self.graph = graph
        self.embs = torch.nn.ModuleList([torch.nn.Embedding(n, min(emb_dim_max, (n + 1) // 2)) for n in cards])
        d_self = n_num + sum(e.embedding_dim for e in self.embs)
        self.self_mlp = torch.nn.Sequential(torch.nn.Linear(d_self, hidden), torch.nn.ReLU(), torch.nn.Dropout(dropout))
        if graph == "knn":
            self.l1 = torch.nn.Linear(2 * d, hidden)          # [F_j, (A·F)_j] → 첫 층
            self.l2 = torch.nn.Linear(2 * hidden, hidden)     # [h1_i, mean_j h1_j] → 둘째 층
            d_head = 2 * hidden + n_lab
        elif graph == "none":  # 대조: 같은 자기 행 인코딩·머리에서 그래프만 뺀 MLP
            d_head = hidden
        else:
            self.key_emb = torch.nn.Embedding(n_keys, d_key)
            self.val_mlp = torch.nn.Sequential(torch.nn.Linear(d + 1 + d_key, hidden), torch.nn.ReLU())
            self.att = torch.nn.Linear(hidden, 1)
            d_head = 3 * hidden
        self.head = torch.nn.Sequential(torch.nn.Linear(d_head, hidden), torch.nn.ReLU(), torch.nn.Dropout(dropout),
                                        torch.nn.Linear(hidden, 1))

    def forward(self, b, T):
        """b: 대상 행 번호 (B,). T: GPU에 올린 전역 표(자기 행 인코딩, 그래프 표)."""
        xs = torch.cat([T["S"][b]] + [e(T["C"][b, i]) for i, e in enumerate(self.embs)], dim=1)
        parts = [self.self_mlp(xs)]
        if self.graph == "knn":
            nb = T["idx"][b].long()                                            # (B, k)
            h1_i = torch.relu(self.l1(torch.cat([T["F"][b], T["AF"][b]], dim=1)))
            h1_j = torch.relu(self.l1(torch.cat([T["F"][nb], T["AF"][nb]], dim=2)))   # (B, k, h)
            parts += [torch.relu(self.l2(torch.cat([h1_i, h1_j.mean(1)], dim=1))), T["L"][b]]
        elif self.graph == "value":
            v = T["V"][b].long()                                               # (B, M)
            u = self.val_mlp(torch.cat([T["VF"][v], T["logc"][v][..., None], self.key_emb(T["key_of"][v])], dim=2))
            a = torch.softmax(self.att(u).squeeze(-1), dim=1)
            parts += [(a[..., None] * u).sum(1), u.mean(1)]
        return self.head(torch.cat(parts, dim=1)).squeeze(1)


def fit_predict_gnn(cfg, seed, X_fit, y_fit, X_hold, y_hold, X_both, cat_cols, rows):
    """rows: (fit, holdout, fold k + test) 행의 전역 번호 (train 행 0..n-1, test 행 n..). 반환은 fit_predict와 같다."""
    p = dict(cfg.get("params", {}))
    graph = p.get("graph", "knn")
    if graph not in ("knn", "value", "none"):
        raise ValueError(f"gnn params.graph는 knn, value, none(그래프를 뺀 대조) 중 하나: {graph}")
    es = cfg.get("early_stopping_rounds", 4)
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = _dev()
    frames, ids = (X_fit, X_hold, X_both), tuple(np.asarray(r, np.int64) for r in rows)
    N = sum(len(i) for i in ids)
    assert np.array_equal(np.sort(np.concatenate(ids)), np.arange(N)), "fit·holdout·(fold k + test)이 전체 행을 한 번씩 덮어야 한다"
    max_u, d = p.get("onehot_max_unique", 30), p.get("d", 64)
    lf = [c for c in X_fit.columns if c not in cat_cols and label_free(c)]
    if graph != "none" and len(lf) < d:  # 라벨 미사용 열이 d보다 적으면 PCA가 줄일 것이 없다. 열 수만큼만 쓴다(회전이라 거리는 그대로)
        print(f"    그래프 공간: 라벨 미사용 열이 {len(lf)}개라 d를 {d} → {len(lf)}로 줄인다", flush=True)
        d = len(lf)
    F, F_in = _global_space(frames, ids, lf, d, max_u) if graph != "none" else (None, np.zeros((N, 1), np.float32))

    # 자기 행 인코딩: 모든 열(target encoding 포함). 변환은 fit 행으로 맞춘다(src/nn.py와 같은 전처리)
    (tn, tc), (vn, vc), (sn, sc), n_num, cards = _prep(X_fit, X_hold, X_both, cat_cols, max_u, seed)
    S_all = np.empty((N, tn.shape[1]), np.float32)
    C_all = np.empty((N, tc.shape[1]), np.int64)
    for (a, c), i in zip(((tn, tc), (vn, vc), (sn, sc)), ids):
        S_all[i], C_all[i] = a, c
    del tn, tc, vn, vc, sn, sc
    y_all = np.zeros(N, np.float32)
    y_all[ids[0]] = y_fit
    T = {"S": torch.from_numpy(S_all).to(dev), "C": torch.from_numpy(C_all).to(dev), "F": torch.from_numpy(F_in).to(dev)}
    del S_all, C_all
    if graph == "knn":
        k = p.get("k", 16)
        idx, dist = _knn(F, k)
        akey = ("AF", id(F), k)
        if akey not in _CACHE:  # 첫 층의 이웃 평균 A·F (라벨 미사용, 입력에 선형이라 한 번만 계산)
            Ft = T["F"]
            with torch.no_grad():
                _CACHE[akey] = torch.cat([Ft[torch.from_numpy(idx[i:i + 65536].astype(np.int64)).to(dev)].mean(1)
                                          for i in range(0, N, 65536)]).cpu().numpy()
        lab = np.zeros(N, bool)
        lab[ids[0]] = True
        T.update(AF=torch.from_numpy(_CACHE[akey]).to(dev), idx=torch.from_numpy(idx).to(dev),
                 L=torch.from_numpy(_neighbor_labels(idx, dist, lab, y_all, float(y_fit.mean()))).to(dev))
        model = GNN("knn", n_num, cards, p.get("emb_dim_max", 8), d, p.get("hidden", 128), p.get("dropout", 0.1))
    elif graph == "none":
        model = GNN("none", n_num, cards, p.get("emb_dim_max", 8), d, p.get("hidden", 128), p.get("dropout", 0.1))
    else:
        V_id, VF, logc, key_of = _value_nodes(F_in, p.get("key_groups", []))
        T.update(V=torch.from_numpy(V_id).to(dev), VF=torch.from_numpy(VF).to(dev), logc=torch.from_numpy(logc).to(dev),
                 key_of=torch.from_numpy(key_of).to(dev))
        model = GNN("value", n_num, cards, p.get("emb_dim_max", 8), d, p.get("hidden", 128), p.get("dropout", 0.1),
                    n_keys=V_id.shape[1], d_key=p.get("d_key", 8))
    model = model.to(dev)
    y_t = torch.from_numpy(y_all).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=p.get("lr", 1e-3), weight_decay=p.get("weight_decay", 1e-5))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=1)
    bce = torch.nn.BCEWithLogitsLoss()
    bs, pred_bs = p.get("batch_size", 2048), p.get("predict_batch_size", 16384)

    @torch.no_grad()
    def predict(r):
        model.eval()
        out = [torch.sigmoid(model(torch.from_numpy(r[i:i + pred_bs]).to(dev), T)).cpu().numpy()
               for i in range(0, len(r), pred_bs)]
        return np.concatenate(out).astype(np.float64)

    fit_t = torch.from_numpy(ids[0]).to(dev)
    sub = np.random.default_rng(seed).choice(ids[0], size=min(100_000, len(ids[0])), replace=False)
    hist = {k_: [] for k_ in ["train_auc", "train_logloss", "valid_auc", "valid_logloss"]}
    best, best_epoch, best_state, wait = None, 0, None, 0
    t0 = time.time()
    for epoch in range(1, p.get("max_epochs", 30) + 1):
        model.train()
        perm = fit_t[torch.randperm(len(fit_t), device=dev)]
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            bce(model(b, T), y_t[b]).backward()
            opt.step()
        p_tr, p_va = predict(sub), predict(ids[1])
        hist["train_auc"].append(competition_metric(y_all[sub], p_tr))
        hist["train_logloss"].append(log_loss(y_all[sub], p_tr))
        hist["valid_auc"].append(competition_metric(y_hold, p_va))
        hist["valid_logloss"].append(log_loss(y_hold, p_va))
        sched.step(hist["valid_logloss"][-1])
        if best is None or hist["valid_logloss"][-1] < best:
            best, best_epoch, best_state, wait = hist["valid_logloss"][-1], epoch, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= es:
                break
    model.load_state_dict(best_state)
    p_hold, p_both = predict(ids[1]), predict(ids[2])
    print(f"    gnn({graph}): best epoch {best_epoch}/{epoch} · {time.time() - t0:.0f}s", flush=True)
    del T
    torch.cuda.empty_cache()
    curves = {k_: (np.arange(1, len(v) + 1), np.asarray(v)) for k_, v in hist.items()}
    return p_hold, p_both, best_epoch, curves
