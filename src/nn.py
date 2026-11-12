"""03-nn: 범주 임베딩 + MLP. train.py의 fit_predict(kind="nn")가 부른다.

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
    def __init__(self, n_num, cards, emb_dim_max, hidden, dropout):
        super().__init__()
        self.embs = torch.nn.ModuleList(
            [torch.nn.Embedding(n, min(emb_dim_max, (n + 1) // 2)) for n in cards])
        d = n_num + sum(e.embedding_dim for e in self.embs)
        layers = []
        for h in hidden:
            layers += [torch.nn.Linear(d, h), torch.nn.BatchNorm1d(h), torch.nn.ReLU(), torch.nn.Dropout(dropout)]
            d = h
        layers.append(torch.nn.Linear(d, 1))
        self.net = torch.nn.Sequential(*layers)

    def forward(self, xn, xc):
        parts = [xn] + [emb(xc[:, i]) for i, emb in enumerate(self.embs)]
        return self.net(torch.cat(parts, dim=1)).squeeze(1)


def _prep(X_tr, X_va, X_te, cat_cols, max_u, seed):
    num = [c for c in X_tr.columns if c not in cat_cols]
    wide = [c for c in num if X_tr[c].nunique() > max_u]
    narrow = [c for c in num if c not in wide]
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200_000,
                             random_state=seed).fit(X_tr[wide])
    ss = StandardScaler().fit(X_tr[narrow].astype(np.float32))

    def enc(X):
        xn = np.hstack([qt.transform(X[wide]), ss.transform(X[narrow].astype(np.float32))]).astype(np.float32)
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

    model = MLP(n_num, cards, p.get("emb_dim_max", 8), p.get("hidden", [256, 128]), p.get("dropout", 0.3)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=p.get("lr", 1e-3), weight_decay=p.get("weight_decay", 1e-5))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    bs = p.get("batch_size", 2048)

    @torch.no_grad()
    def predict(xn, xc):
        model.eval()
        out = []
        for i in range(0, len(xn), 65536):
            out.append(torch.sigmoid(model(to(xn[i:i + 65536]), to(xc[i:i + 65536]))).cpu().numpy())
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
