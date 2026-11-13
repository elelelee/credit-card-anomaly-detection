"""03-nn: 범주 임베딩 신경망. train.py의 fit_predict(kind="nn")가 부른다.

구조는 config params의 arch로 고른다: mlp(기본) | tabm | ftt(FT-Transformer) | dcn(DCN-v2) | deepfm. 학습 루프·전처리는 공통이다.

입력 전처리는 학습 fold에서만 맞춘다:
- 고유값이 많은 수치 열 → QuantileTransformer(정규분포), 나머지 수치·bool → 표준화
- 문자열 범주 → 임베딩 (차원 = min(emb_dim_max, (수준 수 + 1) // 2))
early stopping은 검증 fold의 logloss 또는 AUC(early_stopping_metric)로 epoch 단위로 판단하고 best epoch의 가중치로 예측한다.
곡선은 epoch마다 학습셋 표본(10만 행)과 검증 fold의 AUC·logloss를 기록한다(eval 모드, dropout 끔).
"""
import copy

import numpy as np
import torch
from sklearn.metrics import log_loss
from sklearn.preprocessing import QuantileTransformer, StandardScaler

from metric import competition_metric


class MLP(torch.nn.Module):
    """범주 임베딩 + MLP. edges를 주면 수치 열을 TabM과 같은 PLE → 열별 선형 → ReLU 임베딩(d_num차원)으로 바꿔 넣는다.
    edges가 None이면(기본) 전처리된 수치 값을 그대로 넣는다 — 이전 실험과 같다."""

    def __init__(self, n_num, cards, emb_dim_max, hidden, dropout, edges=None, d_num=16):
        super().__init__()
        self.embs = torch.nn.ModuleList(
            [torch.nn.Embedding(n, min(emb_dim_max, (n + 1) // 2)) for n in cards])
        self.ple = PLE(edges) if edges is not None else None
        if self.ple is not None:
            self.num_w = torch.nn.Parameter(torch.randn(n_num, self.ple.T, d_num) / np.sqrt(self.ple.T))
            self.num_b = torch.nn.Parameter(torch.zeros(n_num, d_num))
        d = (n_num * d_num if self.ple is not None else n_num) + sum(e.embedding_dim for e in self.embs)
        layers = []
        for h in hidden:
            layers += [torch.nn.Linear(d, h), torch.nn.BatchNorm1d(h), torch.nn.ReLU(), torch.nn.Dropout(dropout)]
            d = h
        layers.append(torch.nn.Linear(d, 1))
        self.net = torch.nn.Sequential(*layers)

    def forward(self, xn, xc):
        if self.ple is not None:
            xn = torch.relu(torch.einsum("bnt,ntd->bnd", self.ple(xn), self.num_w) + self.num_b).flatten(1)
        parts = [xn] + [emb(xc[:, i]) for i, emb in enumerate(self.embs)]
        return self.net(torch.cat(parts, dim=1)).squeeze(1)


def quantile_edges(xn, n_bins, seed, max_rows=200_000, discrete_max=0):
    """수치 열마다 학습 fold 분위수 구간 경계. 같은 값이 몰린 경계는 합친다. 구간이 1개뿐인 열도 경계 2개를 갖게 한다.

    discrete_max: 고유값이 이 개수 이하인 열은 분위수 대신 이웃한 값의 중간점을 경계로 써서 값마다 구간 하나를 준다.
    분위수로만 자르면 0이 90%인 bool 열은 경계가 [0, 1] 둘로 합쳐져 구간 1개가 된다 — 구간 번호만 쓰는 DeepFM에서는 그 열의 정보가
    사라진다(`058`). 구간 안의 위치도 쓰는 PLE(TabM)에서는 값이 남는다. 0이면 이전과 같다
    """
    rng = np.random.default_rng(seed)
    s = xn[rng.choice(len(xn), size=min(max_rows, len(xn)), replace=False)]
    edges = []
    for j in range(xn.shape[1]):
        u = np.unique(s[:, j])
        if len(u) <= discrete_max:
            edges.append(np.r_[u[0] - 0.5, (u[:-1] + u[1:]) / 2, u[-1] + 0.5])
            continue
        e = np.unique(np.quantile(s[:, j], np.linspace(0, 1, n_bins + 1)))
        edges.append(e if len(e) >= 2 else np.array([e[0] - 0.5, e[0] + 0.5]))
    return edges


class PLE(torch.nn.Module):
    """piecewise linear encoding (Gorishniy et al. 2022). 수치 열 j의 구간 t 값: 경계 왼쪽이면 0, 오른쪽이면 1, 안이면 비율.
    첫 구간은 아래로, 마지막 구간은 위로 자르지 않는다. 출력 (B, n_num, T) — 열마다 구간 수가 달라 남는 칸은 0."""

    def __init__(self, edges):
        super().__init__()
        T = max(len(e) - 1 for e in edges)
        left, width = np.zeros((len(edges), T), np.float32), np.ones((len(edges), T), np.float32)
        mask, first, last = (np.zeros((len(edges), T), bool) for _ in range(3))
        for j, e in enumerate(edges):
            t = len(e) - 1
            left[j, :t], width[j, :t], mask[j, :t] = e[:-1], np.maximum(np.diff(e), 1e-6), True
            first[j, 0], last[j, t - 1] = True, True
        for name, a in dict(left=left, width=width, mask=mask, first=first, last=last).items():
            self.register_buffer(name, torch.from_numpy(a))
        self.T = T

    def forward(self, x):
        z = (x[:, :, None] - self.left) / self.width
        z = torch.where(self.first & self.last, z,
                        torch.where(self.first, z.clamp(max=1), torch.where(self.last, z.clamp(min=0), z.clamp(0, 1))))
        return z * self.mask


class TabM(torch.nn.Module):
    """TabM-mini (Gorishniy et al. 2024): 공유 MLP 하나를 k개 멤버가 쓰고, 멤버마다 입력에 ±1 스케일 벡터를 곱해 다르게 학습된다.
    수치 열은 PLE → 열별 선형 → ReLU 임베딩. 출력 (B, k) logit — 학습은 k개 손실의 평균, 예측은 k개 확률의 평균."""

    def __init__(self, n_num, cards, emb_dim_max, edges, d_num, hidden, dropout, k):
        super().__init__()
        self.ple = PLE(edges)
        self.num_w = torch.nn.Parameter(torch.randn(n_num, self.ple.T, d_num) / np.sqrt(self.ple.T))
        self.num_b = torch.nn.Parameter(torch.zeros(n_num, d_num))
        self.embs = torch.nn.ModuleList(
            [torch.nn.Embedding(n, min(emb_dim_max, (n + 1) // 2)) for n in cards])
        d = n_num * d_num + sum(e.embedding_dim for e in self.embs)
        self.r = torch.nn.Parameter(torch.randint(0, 2, (k, d)).float() * 2 - 1)
        layers = []
        for h in hidden:
            layers += [torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Dropout(dropout)]
            d = h
        self.mlp = torch.nn.Sequential(*layers)
        self.head_w = torch.nn.Parameter(torch.randn(k, d) / np.sqrt(d))
        self.head_b = torch.nn.Parameter(torch.zeros(k))

    def forward(self, xn, xc):
        num = torch.relu(torch.einsum("bnt,ntd->bnd", self.ple(xn), self.num_w) + self.num_b).flatten(1)
        x = torch.cat([num] + [emb(xc[:, i]) for i, emb in enumerate(self.embs)], dim=1)
        h = self.mlp(x[:, None, :] * self.r)  # (B, k, h)
        return torch.einsum("bkh,kh->bk", h, self.head_w) + self.head_b


class FTTransformer(torch.nn.Module):
    """FT-Transformer (Gorishniy et al. 2021): 열마다 토큰 하나(수치는 x·w_j + b_j, 범주는 임베딩) + CLS 토큰 → Transformer → CLS로 예측.
    열 사이의 상호작용을 attention으로 고른다."""

    def __init__(self, n_num, cards, d, n_layers, n_heads, ffn_mult, dropout):
        super().__init__()
        self.num_w = torch.nn.Parameter(torch.randn(n_num, d) / np.sqrt(d))
        self.num_b = torch.nn.Parameter(torch.zeros(n_num, d))
        self.embs = torch.nn.ModuleList([torch.nn.Embedding(n, d) for n in cards])
        self.cls = torch.nn.Parameter(torch.randn(1, 1, d) / np.sqrt(d))
        layer = torch.nn.TransformerEncoderLayer(d, n_heads, dim_feedforward=int(d * ffn_mult), dropout=dropout,
                                                 activation="gelu", batch_first=True, norm_first=True)
        self.enc = torch.nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = torch.nn.Sequential(torch.nn.LayerNorm(d), torch.nn.ReLU(), torch.nn.Linear(d, 1))

    def forward(self, xn, xc):
        tok = [xn[:, :, None] * self.num_w + self.num_b]
        if self.embs:
            tok.append(torch.stack([emb(xc[:, i]) for i, emb in enumerate(self.embs)], dim=1))
        x = torch.cat([self.cls.expand(len(xn), -1, -1)] + tok, dim=1)
        return self.head(self.enc(x)[:, 0]).squeeze(1)


class DCN(torch.nn.Module):
    """DCN-v2 (Wang et al. 2021) 병렬형: cross 층 x_{l+1} = x0 ⊙ (W x_l + b) + x_l 로 명시적 곱 상호작용을 쌓고,
    같은 입력의 MLP와 나란히 붙여 예측한다. 입력은 MLP와 같다."""

    def __init__(self, n_num, cards, emb_dim_max, n_cross, hidden, dropout):
        super().__init__()
        self.embs = torch.nn.ModuleList(
            [torch.nn.Embedding(n, min(emb_dim_max, (n + 1) // 2)) for n in cards])
        d0 = n_num + sum(e.embedding_dim for e in self.embs)
        self.cross = torch.nn.ModuleList([torch.nn.Linear(d0, d0) for _ in range(n_cross)])
        layers, d = [], d0
        for h in hidden:
            layers += [torch.nn.Linear(d, h), torch.nn.BatchNorm1d(h), torch.nn.ReLU(), torch.nn.Dropout(dropout)]
            d = h
        self.deep = torch.nn.Sequential(*layers)
        self.head = torch.nn.Linear(d0 + d, 1)

    def forward(self, xn, xc):
        x0 = torch.cat([xn] + [emb(xc[:, i]) for i, emb in enumerate(self.embs)], dim=1)
        x = x0
        for lin in self.cross:
            x = x0 * lin(x) + x
        return self.head(torch.cat([x, self.deep(x0)], dim=1)).squeeze(1)


class DeepFM(torch.nn.Module):
    """DeepFM (Guo et al. 2017): 모든 열을 범주로 본다(수치는 학습 fold 분위수 구간 번호). 1차 항 + 필드 임베딩의 모든 쌍 내적(FM)
    + 필드 임베딩을 이어 붙인 MLP. 구간 안의 값 차이는 버리는 대신 값마다 다른(단조가 아닌) 효과를 그대로 배운다."""

    def __init__(self, n_num, cards, edges, k, hidden, dropout):
        super().__init__()
        T = max(len(e) - 2 for e in edges)
        inner = np.full((n_num, max(T, 1)), np.inf, np.float32)  # 안쪽 경계. 남는 칸은 +inf라 구간 번호에 더해지지 않는다
        for j, e in enumerate(edges):
            inner[j, :len(e) - 2] = e[1:-1]
        self.register_buffer("inner", torch.from_numpy(inner))
        field_cards = [len(e) - 1 for e in edges] + list(cards)
        self.register_buffer("offsets", torch.tensor(np.r_[0, np.cumsum(field_cards)[:-1]], dtype=torch.long))
        total = int(sum(field_cards))
        self.w1 = torch.nn.Embedding(total, 1)
        self.v = torch.nn.Embedding(total, k)
        torch.nn.init.normal_(self.w1.weight, std=0.01)
        torch.nn.init.normal_(self.v.weight, std=0.01)
        self.bias = torch.nn.Parameter(torch.zeros(1))
        layers, d = [], len(field_cards) * k
        for h in hidden:
            layers += [torch.nn.Linear(d, h), torch.nn.BatchNorm1d(h), torch.nn.ReLU(), torch.nn.Dropout(dropout)]
            d = h
        layers.append(torch.nn.Linear(d, 1))
        self.deep = torch.nn.Sequential(*layers)

    def forward(self, xn, xc):
        nb = (xn[:, :, None] > self.inner).sum(-1)  # 수치 열의 구간 번호 (B, n_num)
        idx = torch.cat([nb, xc], dim=1) + self.offsets
        v = self.v(idx)  # (B, F, k)
        fm = 0.5 * (v.sum(1) ** 2 - (v ** 2).sum(1)).sum(1)
        return self.bias + self.w1(idx).sum((1, 2)) + fm + self.deep(v.flatten(1)).squeeze(1)


def build_model(p, n_num, cards, tn, seed):
    """config params의 arch(기본 mlp)로 모델을 만든다. tn: 학습 fold의 수치 입력(구간 경계를 정할 때만 쓴다)."""
    arch = p.get("arch", "mlp")
    if arch == "mlp":  # num_embedding: ple이면 수치 열을 PLE 임베딩으로 (TabM과 같은 n_bins·d_num)
        edges = quantile_edges(tn, p.get("n_bins", 32), seed) if p.get("num_embedding") == "ple" else None
        return MLP(n_num, cards, p.get("emb_dim_max", 8), p.get("hidden", [256, 128]), p.get("dropout", 0.3),
                   edges=edges, d_num=p.get("d_num", 16))
    if arch == "tabm":
        return TabM(n_num, cards, p.get("emb_dim_max", 8), quantile_edges(tn, p.get("n_bins", 32), seed),
                    p.get("d_num", 16), p.get("hidden", [256, 256, 256]), p.get("dropout", 0.1), p.get("k", 32))
    if arch == "ftt":
        return FTTransformer(n_num, cards, p.get("d", 96), p.get("n_layers", 3), p.get("n_heads", 8),
                             p.get("ffn_mult", 2.0), p.get("dropout", 0.1))
    if arch == "dcn":
        return DCN(n_num, cards, p.get("emb_dim_max", 8), p.get("n_cross", 3), p.get("hidden", [256, 128]),
                   p.get("dropout", 0.3))
    if arch == "deepfm":
        return DeepFM(n_num, cards, quantile_edges(tn, p.get("n_bins", 32), seed, discrete_max=p.get("discrete_max", 0)),
                      p.get("k", 16),
                      p.get("hidden", [256, 128]), p.get("dropout", 0.3))
    raise ValueError(f"알 수 없는 arch: {arch}")


def _prep(X_tr, X_va, X_te, cat_cols, max_u, seed):
    num = [c for c in X_tr.columns if c not in cat_cols]
    wide = [c for c in num if X_tr[c].nunique() > max_u]
    narrow = [c for c in num if c not in wide]
    # 변환기에는 numpy 배열로 넘긴다. 파생 피처 열 이름에 str과 np.str_가 섞이면 sklearn이 DataFrame 입력을 거부한다(`083`). 값은 같다
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200_000,
                             random_state=seed).fit(X_tr[wide].to_numpy())
    ss = StandardScaler().fit(X_tr[narrow].to_numpy(np.float32))

    def enc(X, chunk=100_000):
        # 행 단위로 끊어 float32 배열에 바로 채운다. 열이 수백 개(파생 피처)일 때 float64 중간 배열이 RAM을 넘지 않게 한다.
        # 결측(파생 피처의 0 나누기 등)은 변환 뒤 0으로 둔다 — 분위수 정규에서는 중앙값, 표준화에서는 평균 자리다.
        # 원본 24개에는 결측이 없어 이전 실험의 값은 그대로다
        xn = np.empty((len(X), len(wide) + len(narrow)), dtype=np.float32)
        for i in range(0, len(X), chunk):
            part = X.iloc[i:i + chunk]
            xn[i:i + chunk, :len(wide)] = qt.transform(part[wide].to_numpy())
            xn[i:i + chunk, len(wide):] = ss.transform(part[narrow].to_numpy(np.float32))
        np.nan_to_num(xn, copy=False, nan=0.0)
        xc = np.stack([X[c].cat.codes.to_numpy() for c in cat_cols], axis=1).astype(np.int64)
        return xn, xc

    cards = [len(X_tr[c].cat.categories) for c in cat_cols]
    return enc(X_tr), enc(X_va), enc(X_te), len(num), cards


def fit_predict_nn(cfg, seed, X_tr, y_tr, X_va, y_va, X_te, cat_cols):
    p = dict(cfg.get("params", {}))
    es = cfg.get("early_stopping_rounds", 5)
    es_metric = cfg.get("early_stopping_metric", "logloss")
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    (tn, tc), (vn, vc), (sn, sc), n_num, cards = _prep(X_tr, X_va, X_te, cat_cols, p.get("onehot_max_unique", 30), seed)
    to = lambda a: torch.from_numpy(a).to(dev)  # noqa: E731
    tn_t, tc_t, ty_t = to(tn), to(tc), to(y_tr.astype(np.float32))
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(tn), size=min(100_000, len(tn)), replace=False)  # 학습셋 곡선용 표본

    model = build_model(p, n_num, cards, tn, seed).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=p.get("lr", 1e-3), weight_decay=p.get("weight_decay", 1e-5))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)
    bce = torch.nn.BCEWithLogitsLoss()
    bs = p.get("batch_size", 2048)
    # TabM은 (행 × k × hidden) 활성값이 생겨 큰 배치로 예측하면 GPU 메모리(8GB)를 넘는다
    pred_bs = p.get("predict_batch_size", 8192 if p.get("arch") == "tabm" else 65536)

    def loss_fn(out, yb):  # TabM은 (B, k) logit: 멤버 k개의 손실 평균
        return bce(out, yb[:, None].expand_as(out) if out.dim() == 2 else yb)

    @torch.no_grad()
    def predict(xn, xc):
        model.eval()
        out = []
        for i in range(0, len(xn), pred_bs):
            prob = torch.sigmoid(model(to(xn[i:i + pred_bs]), to(xc[i:i + pred_bs])))
            out.append((prob.mean(1) if prob.dim() == 2 else prob).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    hist = {k: [] for k in ["train_auc", "train_logloss", "valid_auc", "valid_logloss"]}
    best_score, best_epoch, best_state, wait = None, 0, None, 0
    for epoch in range(1, p.get("max_epochs", 40) + 1):
        model.train()
        perm = torch.randperm(len(tn_t), device=dev)
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss_fn(model(tn_t[idx], tc_t[idx]), ty_t[idx]).backward()
            opt.step()
        p_tr, p_va = predict(tn[sub], tc[sub]), predict(vn, vc)
        hist["train_auc"].append(competition_metric(y_tr[sub], p_tr))
        hist["train_logloss"].append(log_loss(y_tr[sub], p_tr))
        hist["valid_auc"].append(competition_metric(y_va, p_va))
        hist["valid_logloss"].append(log_loss(y_va, p_va))
        sched.step(hist["valid_logloss"][-1])
        score = hist["valid_logloss"][-1] if es_metric == "logloss" else -hist["valid_auc"][-1]
        if best_score is None or score < best_score:
            best_score, best_epoch, best_state, wait = score, epoch, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= es:
                break
    model.load_state_dict(best_state)
    curves = {k: (np.arange(1, len(v) + 1), np.asarray(v)) for k, v in hist.items()}
    return predict(vn, vc), predict(sn, sc), best_epoch, curves
