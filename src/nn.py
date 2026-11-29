"""03-nn: 범주 임베딩 신경망. train.py의 fit_predict(kind="nn")가 부른다.

구조는 config params의 arch로 고른다: mlp(기본) | denselight | tabm | ftt(FT-Transformer) | dcn(DCN-v2) | deepfm | node | tabnet | grownet | mnca | sae.
학습 루프·전처리는 공통이다. grownet은 단계별 부스팅 루프(fit_predict_grownet), mnca는 학습 행을 후보로 쓰는 루프(fit_predict_mnca)를 따로 쓴다.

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


class DenseLight(torch.nn.Module):
    """LightAutoML의 denselight (lightautoml/ml_algo/torch_based/nn_models.py DenseLightModel, concat_input=True).

    입력(수치 값 또는 PLE 임베딩 + 범주 임베딩을 이은 것) → 입력 dropout → 은닉 블록(Linear(bias 없음) → BatchNorm → ReLU → Dropout)을
    쌓되, 둘째 블록부터는 앞 블록의 출력에 원본 입력을 다시 이어 붙여 넣는다. 마지막 블록의 출력 → Linear → logit.
    MLP와 다른 점은 입력을 블록마다 다시 넣는 것 하나다(ResNet처럼 더하지 않고 잇는다. DenseNet처럼 중간 출력을 다 잇는 `dense`와도 다르다).
    LightAutoML은 다시 넣는 입력 사본을 detach한다 — 임베딩은 첫 블록을 통해서만 기울기를 받는다. detach_input으로 따른다."""

    def __init__(self, n_num, cards, emb_dim_max, hidden, dropout, edges=None, d_num=16, input_dropout=0.1,
                 detach_input=True):
        super().__init__()
        self.embs = torch.nn.ModuleList(
            [torch.nn.Embedding(n, min(emb_dim_max, (n + 1) // 2)) for n in cards])
        self.ple = PLE(edges) if edges is not None else None
        if self.ple is not None:
            self.num_w = torch.nn.Parameter(torch.randn(n_num, self.ple.T, d_num) / np.sqrt(self.ple.T))
            self.num_b = torch.nn.Parameter(torch.zeros(n_num, d_num))
        d_in = (n_num * d_num if self.ple is not None else n_num) + sum(e.embedding_dim for e in self.embs)
        self.drop0 = torch.nn.Dropout(input_dropout)
        self.detach_input = detach_input
        blocks, d = [], d_in
        for h in hidden:
            blocks.append(torch.nn.Sequential(torch.nn.Linear(d, h, bias=False), torch.nn.BatchNorm1d(h),
                                              torch.nn.ReLU(), torch.nn.Dropout(dropout)))
            d = d_in + h
        self.blocks = torch.nn.ModuleList(blocks)
        self.fc = torch.nn.Linear(hidden[-1], 1)

    def forward(self, xn, xc):
        if self.ple is not None:
            xn = torch.relu(torch.einsum("bnt,ntd->bnd", self.ple(xn), self.num_w) + self.num_b).flatten(1)
        x = torch.cat([xn] + [emb(xc[:, i]) for i, emb in enumerate(self.embs)], dim=1)
        inp = x.detach() if self.detach_input else x
        x = self.drop0(x)
        for j, block in enumerate(self.blocks):
            x = block(x if j == 0 else torch.cat([x, inp], dim=1))
        return self.fc(x).squeeze(1)


class SAE(torch.nn.Module):
    """지도 오토인코더 + MLP. Jane Street Market Prediction(2021) 1위 구조를 범주 임베딩 입력으로 옮긴 것.

    입력 벡터(수치 + 범주 임베딩, BatchNorm)를 흐린 뒤 인코더가 code로 줄이고, 디코더가 흐리기 전 값을 복원한다
    (수치는 MSE, 범주는 열마다 cross entropy의 평균). 디코더 은닉에 보조 분류기를 달고, 본 MLP는 [흐리지 않은 입력, code]를 받는다.
    세 손실(본 분류 + w_ae·보조 분류 + w_rec·복원)을 한 번에 학습한다 — fold 학습 행만 쓰므로 누출이 없다.
    noise: none | gauss(입력 벡터에 N(0, noise_std)) | swap(칸마다 확률 noise_p로 같은 배치 다른 행의 값으로 바꾼다 — 수치·범주 모두.
    값을 그대로 둔 채 어느 칸이 바뀌었는지 모르고 원래 값을 맞혀야 한다). w_rec = w_ae = 0, noise none이면 code 가지가 달린 보통 MLP다.
    예측(forward)은 흐리지 않은 입력으로 본 MLP의 logit만 낸다."""

    def __init__(self, n_num, cards, emb_dim_max, code_dim, dec_hidden, hidden, dropout, noise, noise_std, noise_p, w_rec, w_ae):
        super().__init__()
        self.embs = torch.nn.ModuleList(
            [torch.nn.Embedding(n, min(emb_dim_max, (n + 1) // 2)) for n in cards])
        self.n_num, self.cards = n_num, list(cards)
        self.noise, self.noise_std, self.noise_p, self.w_rec, self.w_ae = noise, noise_std, noise_p, w_rec, w_ae
        d_in = n_num + sum(e.embedding_dim for e in self.embs)
        act = torch.nn.SiLU
        self.bn_in = torch.nn.BatchNorm1d(d_in)
        self.enc = torch.nn.Sequential(torch.nn.Linear(d_in, code_dim), torch.nn.BatchNorm1d(code_dim), act())
        self.dec = torch.nn.Sequential(torch.nn.Dropout(dropout), torch.nn.Linear(code_dim, dec_hidden),
                                       torch.nn.BatchNorm1d(dec_hidden), act())
        self.rec_num = torch.nn.Linear(dec_hidden, n_num) if n_num else None
        self.rec_cat = torch.nn.Linear(dec_hidden, sum(cards)) if cards else None
        self.ae_head = torch.nn.Sequential(torch.nn.Dropout(dropout), torch.nn.Linear(dec_hidden, 1))
        layers, d = [], d_in + code_dim
        for h in hidden:
            layers += [torch.nn.Linear(d, h), torch.nn.BatchNorm1d(h), act(), torch.nn.Dropout(dropout)]
            d = h
        layers.append(torch.nn.Linear(d, 1))
        self.net = torch.nn.Sequential(*layers)

    def _input(self, xn, xc):
        return self.bn_in(torch.cat([xn] + [emb(xc[:, i]) for i, emb in enumerate(self.embs)], dim=1))

    def forward(self, xn, xc):
        x = self._input(xn, xc)
        return self.net(torch.cat([x, self.enc(x)], dim=1)).squeeze(1)

    def train_loss(self, xn, xc, y, bce):
        x = self._input(xn, xc)
        if self.noise == "gauss":
            xz = x + self.noise_std * torch.randn_like(x)
        elif self.noise == "swap":
            perm = torch.randperm(len(xn), device=xn.device)
            xn_z = torch.where(torch.rand(xn.shape, device=xn.device) < self.noise_p, xn[perm], xn)
            xc_z = torch.where(torch.rand(xc.shape, device=xc.device) < self.noise_p, xc[perm], xc)
            xz = self._input(xn_z, xc_z)
        elif self.noise in (None, "none"):
            xz = x
        else:
            raise ValueError(f"알 수 없는 noise: {self.noise}")
        code = self.enc(xz)
        loss = bce(self.net(torch.cat([x, code], dim=1)).squeeze(1), y)
        if self.w_ae or self.w_rec:
            h = self.dec(code)
            if self.w_ae:
                loss = loss + self.w_ae * bce(self.ae_head(h).squeeze(1), y)
            if self.w_rec:
                rec = torch.nn.functional.mse_loss(self.rec_num(h), xn) if self.rec_num is not None else 0.0
                if self.rec_cat is not None:
                    ce = [torch.nn.functional.cross_entropy(lg, xc[:, i])
                          for i, lg in enumerate(self.rec_cat(h).split(self.cards, dim=1))]
                    rec = rec + torch.stack(ce).mean()
                loss = loss + self.w_rec * rec
        return loss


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


def sparsemax(z, dim=-1):
    """softmax처럼 합이 1인 가중치를 내되 작은 값은 정확히 0으로 만든다 (Martins & Astudillo 2016). 단체(simplex) 위로의 사영."""
    zs, _ = torch.sort(z, dim=dim, descending=True)
    shape = [1] * z.dim()
    shape[dim] = -1
    k = torch.arange(1, z.size(dim) + 1, device=z.device, dtype=z.dtype).view(shape)
    cs = zs.cumsum(dim)
    n = ((1 + k * zs) > cs).sum(dim, keepdim=True)  # 0이 아닌 칸 수
    tau = (cs.gather(dim, n - 1) - 1) / n
    return torch.clamp(z - tau, min=0)


class ODST(torch.nn.Module):
    """NODE의 한 층: 깊이 depth인 망각 트리(같은 깊이의 모든 노드가 같은 분할을 쓴다) n_trees개.
    분할 피처는 sparsemax 가중합으로, 좌우 선택은 sparsemoid로 부드럽게 해 경사 하강으로 학습한다. 출력 (B, n_trees)."""

    def __init__(self, d_in, n_trees, depth):
        super().__init__()
        self.feat = torch.nn.Parameter(torch.rand(n_trees, depth, d_in))
        self.thr = torch.nn.Parameter(torch.randn(n_trees, depth))  # 입력이 정규·표준화돼 있어 분할점을 표준정규에서 뽑는다
        self.log_temp = torch.nn.Parameter(torch.zeros(n_trees, depth))
        self.resp = torch.nn.Parameter(torch.randn(n_trees, 2 ** depth))
        self.depth = depth

    def forward(self, x):
        f = torch.einsum("bd,tkd->btk", x, sparsemax(self.feat, -1))
        p = torch.clamp(0.5 * (f - self.thr) * torch.exp(-self.log_temp) + 0.5, 0, 1)  # sparsemoid: 오른쪽으로 갈 확률
        pp = torch.stack([1 - p, p], -1)  # (B, T, depth, 2)
        leaf = pp[:, :, 0]
        for k in range(1, self.depth):  # 잎 확률 = 깊이마다 고른 쪽 확률의 곱
            leaf = (leaf[..., :, None] * pp[:, :, k, None, :]).flatten(-2)
        return (leaf * self.resp).sum(-1)


class NODE(torch.nn.Module):
    """Neural Oblivious Decision Ensembles (Popov et al. 2019): ODST 층을 쌓되 층마다 입력에 앞 층들의 트리 출력을 이어 붙이고
    (dense 연결), 모든 층의 트리 출력 평균을 logit으로 쓴다. 트리의 함수 꼴(축 정렬 분할의 곱)을 신경망 학습으로 맞춘다."""

    def __init__(self, n_num, cards, emb_dim_max, n_trees, depth, n_layers, dropout):
        super().__init__()
        self.embs = torch.nn.ModuleList(
            [torch.nn.Embedding(n, min(emb_dim_max, (n + 1) // 2)) for n in cards])
        d = n_num + sum(e.embedding_dim for e in self.embs)
        self.layers = torch.nn.ModuleList([ODST(d + i * n_trees, n_trees, depth) for i in range(n_layers)])
        self.drop = torch.nn.Dropout(dropout)

    def forward(self, xn, xc):
        x = torch.cat([xn] + [emb(xc[:, i]) for i, emb in enumerate(self.embs)], dim=1)
        outs = []
        for layer in self.layers:
            h = layer(x)
            outs.append(h)
            x = torch.cat([x, self.drop(h)], dim=1)
        return torch.cat(outs, dim=1).mean(1)


class _GLU(torch.nn.Module):
    """선형 → BatchNorm → 절반은 값, 절반은 sigmoid 문(gate). fc를 밖에서 받아 TabNet의 단계들이 가중치를 나눠 쓰게 한다."""

    def __init__(self, fc, d_out):
        super().__init__()
        self.fc, self.bn = fc, torch.nn.BatchNorm1d(2 * d_out)

    def forward(self, x):
        a, b = self.bn(self.fc(x)).chunk(2, -1)
        return a * torch.sigmoid(b)


class TabNet(torch.nn.Module):
    """TabNet (Arik & Pfister 2019): 결정 단계마다 sparsemax 주의 마스크로 피처 일부만 골라 읽고, 이미 쓴 피처는 prior로 덜 고르게 한다.
    단계의 출력을 더해 예측한다. 행마다 다른 피처 부분집합을 차례로 보는 구조라 모든 열을 한꺼번에 섞는 MLP와 다르다.
    희소성 손실(lambda_sparse)과 ghost BatchNorm은 넣지 않았다."""

    def __init__(self, n_num, cards, emb_dim_max, n_d, n_a, n_steps, gamma, n_shared=2, n_indep=2):
        super().__init__()
        self.embs = torch.nn.ModuleList(
            [torch.nn.Embedding(n, min(emb_dim_max, (n + 1) // 2)) for n in cards])
        d = n_num + sum(e.embedding_dim for e in self.embs)
        h = n_d + n_a
        lin = lambda i: torch.nn.Linear(i, 2 * h, bias=False)  # noqa: E731
        shared = [lin(d)] + [lin(h) for _ in range(n_shared - 1)]
        block = lambda: torch.nn.ModuleList(  # noqa: E731  피처 변환기: 단계가 나눠 쓰는 층 + 단계마다 따로 갖는 층
            [_GLU(fc, h) for fc in shared] + [_GLU(lin(h), h) for _ in range(n_indep)])
        self.bn = torch.nn.BatchNorm1d(d)
        self.first = block()
        self.steps = torch.nn.ModuleList([block() for _ in range(n_steps)])
        self.att = torch.nn.ModuleList(
            [torch.nn.Sequential(torch.nn.Linear(n_a, d, bias=False), torch.nn.BatchNorm1d(d)) for _ in range(n_steps)])
        self.head = torch.nn.Linear(n_d, 1)
        self.n_d, self.gamma = n_d, gamma

    @staticmethod
    def _ft(block, x):
        h = block[0](x)
        for g in list(block)[1:]:
            h = (h + g(h)) * 0.5 ** 0.5
        return h

    def forward(self, xn, xc):
        x = self.bn(torch.cat([xn] + [emb(xc[:, i]) for i, emb in enumerate(self.embs)], dim=1))
        prior, a, out = torch.ones_like(x), self._ft(self.first, x)[:, self.n_d:], 0
        for block, att in zip(self.steps, self.att):
            m = sparsemax(att(a) * prior)
            prior = prior * (self.gamma - m)
            h = self._ft(block, m * x)
            out = out + torch.relu(h[:, :self.n_d])
            a = h[:, self.n_d:]
        return self.head(out).squeeze(1)


class _GrowLearner(torch.nn.Module):
    """GrowNet의 약한 학습기: 얕은 MLP. 둘째 단계부터는 앞 단계 학습기의 마지막 은닉 출력(d_prev차원)을 입력에 이어 받는다.
    범주 임베딩은 학습기마다 따로 둔다 — 나눠 쓰면 새 단계를 학습할 때 고정해 둔 앞 단계의 출력이 함께 바뀐다."""

    def __init__(self, n_num, cards, emb_dim_max, hidden, dropout, d_prev):
        super().__init__()
        self.embs = torch.nn.ModuleList(
            [torch.nn.Embedding(n, min(emb_dim_max, (n + 1) // 2)) for n in cards])
        d = n_num + sum(e.embedding_dim for e in self.embs) + d_prev
        self.bn = torch.nn.BatchNorm1d(d)  # 앞 단계 은닉 출력은 눈금이 정해져 있지 않아 입력에서 맞춘다
        layers = []
        for h in hidden:
            layers += [torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Dropout(dropout)]
            d = h
        self.body = torch.nn.Sequential(*layers)
        self.out = torch.nn.Linear(d, 1)

    def forward(self, xn, xc, prev=None):
        parts = [xn] + [emb(xc[:, i]) for i, emb in enumerate(self.embs)] + ([] if prev is None else [prev])
        h = self.body(self.bn(torch.cat(parts, dim=1)))
        return h, self.out(h).squeeze(1)


class GrowNet(torch.nn.Module):
    """GrowNet (Badirli et al. 2020): 얕은 MLP를 약한 학습기로 쌓는 부스팅. 출력 = boost_rate × Σ 학습기 출력.
    시작 점수(상수 또는 GLM logit)는 밖에서 더한다. boost_rate는 보정 단계에서 함께 학습한다."""

    def __init__(self, boost_rate):
        super().__init__()
        self.learners = torch.nn.ModuleList()
        self.boost_rate = torch.nn.Parameter(torch.tensor(float(boost_rate)))

    def forward(self, xn, xc):
        """(마지막 학습기의 은닉 출력, 앙상블 출력). 학습기가 없으면 (None, 0)."""
        prev, total = None, torch.zeros(len(xn), device=xn.device)
        for m in self.learners:
            prev, o = m(xn, xc, prev)
            total = total + o
        return prev, self.boost_rate * total


def _boost_target(F, y, mode="newton"):
    """단계 학습기가 맞출 (목표, 행 가중치). F: 지금까지의 앙상블 logit, y: 0/1 라벨. 손실은 mean(가중치 × (출력 − 목표)²).

    newton(논문의 2차 방식): logloss의 기울기 g = p − y, 곡률 h = p(1 − p)로 목표 −g/h, 가중치 h.
    가중 제곱 오차의 최소점이 Newton 한 걸음과 같다. 사기 행인데 p가 작으면 목표가 1/p로 커진다(p 0.001 → 1,000).
    """
    p = torch.sigmoid(F)
    if mode == "newton":
        h = torch.clamp(p * (1 - p), min=1e-6)
        return (y - p) / h, h
    if mode == "custom":
        # TODO(사용자): 사기 1.7% 데이터에 맞는 목표·가중치를 여기에 정의한다 (5~10줄).
        # 반환: (target, weight) — 둘 다 F와 같은 모양의 텐서. 아래 중 하나를 고르거나 섞는다.
        #   - 1차 방식: target = y − p, weight = 1 (고전 gradient boosting. 목표가 [−1, 1]에 묶인다)
        #   - 잘린 Newton: newton의 target을 ±c로 자른다 (c를 얼마로 둘지가 결정 사항)
        #   - 가중치 바닥: h에 하한을 둬 확신 있는 정상 행이 손실에서 사라지지 않게 한다
        raise NotImplementedError("_boost_target의 custom 방식은 아직 정의되지 않았다")
    raise ValueError(f"알 수 없는 stage_loss: {mode}")


def fit_predict_grownet(cfg, seed, X_tr, y_tr, X_va, y_va, X_te, cat_cols, margins=None):
    """arch grownet. 단계마다 ① 지금까지의 앙상블 출력으로 목표를 만들어 새 학습기 하나를 맞추고(앞 단계는 고정)
    ② 둘째 단계부터 모든 학습기와 boost_rate를 logloss로 함께 다시 맞춘다(보정 단계).
    멈춤은 검증 셋 기준 단계 단위이고, 가장 좋았던 단계까지의 학습기·가중치로 예측한다. 곡선의 가로축은 단계 수다.
    margins를 주면 시작 점수가 GLM logit이고(GLM 시작), 없으면 학습 행 사기율의 logit 상수다."""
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

    rate = float(np.clip(y_tr.mean(), 1e-6, 1 - 1e-6))
    c0 = float(np.log(rate / (1 - rate)))
    m_tr, m_va, m_te = margins if margins is not None else (None, None, None)
    base = lambda m, n: np.full(n, c0, np.float32) if m is None else np.asarray(m, np.float32)  # noqa: E731
    b_tr, b_va, b_te = base(m_tr, len(tn)), base(m_va, len(vn)), base(m_te, len(sn))
    btr_t = to(b_tr)

    hidden, dropout = p.get("hidden", [64, 64]), p.get("dropout", 0.0)
    lr, wd, bs = p.get("lr", 1e-3), p.get("weight_decay", 1e-5), p.get("batch_size", 2048)
    correct_lr = p.get("correct_lr", lr)
    pred_bs = p.get("predict_batch_size", 65536)
    mode = p.get("stage_loss", "newton")
    model = GrowNet(p.get("boost_rate", 1.0)).to(dev)
    bce = torch.nn.BCEWithLogitsLoss()

    @torch.no_grad()
    def ensemble(xn_t, xc_t):  # 전체 행의 (은닉 출력, 앙상블 출력)을 장치에 둔 채로 돌려준다
        model.eval()
        prevs, outs = [], []
        for i in range(0, len(xn_t), pred_bs):
            prev, out = model(xn_t[i:i + pred_bs], xc_t[i:i + pred_bs])
            prevs.append(prev)
            outs.append(out)
        return (None if prevs[0] is None else torch.cat(prevs)), torch.cat(outs)

    @torch.no_grad()
    def predict(xn, xc, b):
        model.eval()
        out = []
        for i in range(0, len(xn), pred_bs):
            logit = model(to(xn[i:i + pred_bs]), to(xc[i:i + pred_bs]))[1] + to(b[i:i + pred_bs])
            out.append(torch.sigmoid(logit).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    hist = {k: [] for k in ["train_auc", "train_logloss", "valid_auc", "valid_logloss"]}
    best_score, best_stage, best_state, wait = None, 0, None, 0
    for stage in range(1, p.get("n_stages", 30) + 1):
        # ① 새 학습기: 앞 단계는 고정이라 그 출력을 한 번만 계산해 두고 쓴다
        prev_tr, out_tr = ensemble(tn_t, tc_t)
        target, weight = _boost_target(btr_t + out_tr, ty_t, mode)
        learner = _GrowLearner(n_num, cards, p.get("emb_dim_max", 8), hidden, dropout,
                               0 if prev_tr is None else prev_tr.shape[1]).to(dev)
        opt = torch.optim.AdamW(learner.parameters(), lr=lr, weight_decay=wd)
        rate_now = model.boost_rate.detach()
        for _ in range(p.get("epochs_per_stage", 1)):
            learner.train()
            perm = torch.randperm(len(tn_t), device=dev)
            for i in range(0, len(perm), bs):
                idx = perm[i:i + bs]
                opt.zero_grad()
                _, o = learner(tn_t[idx], tc_t[idx], None if prev_tr is None else prev_tr[idx])
                (weight[idx] * (rate_now * o - target[idx]) ** 2).mean().backward()
                opt.step()
        model.learners.append(learner)
        del prev_tr, out_tr, target, weight

        # ② 보정 단계: 학습기 전부와 boost_rate를 logloss로 함께 맞춘다 (논문과 같이 둘째 단계부터)
        if stage > 1:
            opt_c = torch.optim.AdamW(model.parameters(), lr=correct_lr, weight_decay=wd)
            for _ in range(p.get("correct_epochs", 1)):
                model.train()
                perm = torch.randperm(len(tn_t), device=dev)
                for i in range(0, len(perm), bs):
                    idx = perm[i:i + bs]
                    opt_c.zero_grad()
                    bce(btr_t[idx] + model(tn_t[idx], tc_t[idx])[1], ty_t[idx]).backward()
                    opt_c.step()

        p_tr, p_va = predict(tn[sub], tc[sub], b_tr[sub]), predict(vn, vc, b_va)
        hist["train_auc"].append(competition_metric(y_tr[sub], p_tr))
        hist["train_logloss"].append(log_loss(y_tr[sub], p_tr))
        hist["valid_auc"].append(competition_metric(y_va, p_va))
        hist["valid_logloss"].append(log_loss(y_va, p_va))
        score = hist["valid_logloss"][-1] if es_metric == "logloss" else -hist["valid_auc"][-1]
        if best_score is None or score < best_score:
            best_score, best_stage, best_state, wait = score, stage, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= es:
                break
    del model.learners[best_stage:]  # 보정 단계가 앞 학습기도 바꾸므로 가장 좋았던 단계의 가중치로 되돌린다
    model.load_state_dict(best_state)
    curves = {k: (np.arange(1, len(v) + 1), np.asarray(v)) for k, v in hist.items()}
    return predict(vn, vc, b_va), predict(sn, sc, b_te), best_stage, curves


class MNCA(torch.nn.Module):
    """ModernNCA(Ye et al. 2024)의 인코더: 선형 사영 뒤 잔차 블록(BatchNorm → 선형 → ReLU → dropout → 선형).
    예측 머리가 없다 — 이 공간의 거리로 고른 학습 행 라벨의 가중 평균이 곧 예측이다(_nca_lse).
    원 논문은 수치 열에 주기 임베딩(PLR)을 쓰지만 여기서는 _prep이 변환한 값을 그대로 넣는다."""

    def __init__(self, n_num, cards, emb_dim_max, dim, n_blocks, d_block, dropout):
        super().__init__()
        self.embs = torch.nn.ModuleList(
            [torch.nn.Embedding(n, min(emb_dim_max, (n + 1) // 2)) for n in cards])
        self.proj = torch.nn.Linear(n_num + sum(e.embedding_dim for e in self.embs), dim)
        self.blocks = torch.nn.ModuleList([
            torch.nn.Sequential(torch.nn.BatchNorm1d(dim), torch.nn.Linear(dim, d_block), torch.nn.ReLU(),
                                torch.nn.Dropout(dropout), torch.nn.Linear(d_block, dim)) for _ in range(n_blocks)])
        self.post = torch.nn.BatchNorm1d(dim) if n_blocks else torch.nn.Identity()

    def forward(self, xn, xc):
        x = self.proj(torch.cat([xn] + [emb(xc[:, i]) for i, emb in enumerate(self.embs)], dim=1))
        for block in self.blocks:
            x = x + block(x)
        return self.post(x)


def _nca_lse(q, cand, cand_y, temp, same=None):
    """질의 q(B, d)와 후보 cand(M, d)의 유클리드 거리 d로 (logsumexp(−d/T | 사기 후보), logsumexp(−d/T | 정상 후보)).
    둘의 차가 soft 최근접 이웃 확률(이웃 가중치 softmax(−d/T)로 평균한 라벨)의 logit이다. 후보를 조각내 부를 때는
    조각별 값을 logaddexp로 합친다. same: 자기 자신인 (질의, 후보) 쌍(B, M) — 학습 행을 질의로 쓸 때 뺀다."""
    d2 = (q * q).sum(1, keepdim=True) - 2 * q @ cand.T + (cand * cand).sum(1)[None, :]
    s = -torch.sqrt(d2.clamp_min(1e-12)) / temp  # 0에서 sqrt의 기울기가 발산하지 않게 바닥을 둔다
    if same is not None:
        s = s.masked_fill(same, -torch.inf)
    pos = (cand_y > 0.5)[None, :]
    return (torch.logsumexp(s.masked_fill(~pos, -torch.inf), dim=1),
            torch.logsumexp(s.masked_fill(pos, -torch.inf), dim=1))


def fit_predict_mnca(cfg, seed, X_tr, y_tr, X_va, y_va, X_te, cat_cols):
    """arch mnca. 배치마다 학습 행에서 후보 n_candidates개를 무작위로 뽑아(복원 추출, 자기 자신은 마스크) 배치 행의 라벨을
    후보 라벨의 거리 가중 평균으로 맞히게 인코더를 학습한다. 예측 때는 학습 행 전부가 후보다.
    후보 라벨은 학습 행의 것만 쓴다 — 검증·test 행은 질의로만 들어간다. 멈춤·곡선은 공통 루프와 같다(epoch 단위)."""
    p = dict(cfg.get("params", {}))
    es = cfg.get("early_stopping_rounds", 5)
    es_metric = cfg.get("early_stopping_metric", "logloss")
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    (tn, tc), (vn, vc), (sn, sc), n_num, cards = _prep(X_tr, X_va, X_te, cat_cols, p.get("onehot_max_unique", 30), seed)
    to = lambda a: torch.from_numpy(a).to(dev)  # noqa: E731
    tn_t, tc_t, ty_t = to(tn), to(tc), to(y_tr.astype(np.float32))
    n = len(tn_t)
    rng = np.random.default_rng(seed)
    sub = np.sort(rng.choice(n, size=min(50_000, n), replace=False))  # 학습셋 곡선용 표본 (자기 자신은 후보에서 뺀다)

    model = MNCA(n_num, cards, p.get("emb_dim_max", 8), p.get("dim", 256), p.get("n_blocks", 1),
                 p.get("d_block", 512), p.get("dropout", 0.1)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=p.get("lr", 1e-3), weight_decay=p.get("weight_decay", 1e-5))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)
    bce = torch.nn.BCEWithLogitsLoss()
    bs, n_cand, temp = p.get("batch_size", 2048), min(p.get("n_candidates", 50_000), n), p.get("temperature", 1.0)
    q_bs, c_bs = p.get("predict_batch_size", 2048), p.get("candidate_chunk", 65536)

    @torch.no_grad()
    def encode_train():
        model.eval()
        return torch.cat([model(tn_t[i:i + 65536], tc_t[i:i + 65536]) for i in range(0, n, 65536)])

    @torch.no_grad()
    def predict(xn, xc, cand, rows=None):  # rows: 질의가 학습 행일 때 그 행 번호
        model.eval()
        out = []
        for i in range(0, len(xn), q_bs):
            q = model(to(xn[i:i + q_bs]), to(xc[i:i + q_bs]))
            qi = None if rows is None else to(rows[i:i + q_bs])[:, None]
            lp = ln = None
            for j in range(0, n, c_bs):
                same = None if qi is None else qi == torch.arange(j, min(j + c_bs, n), device=dev)[None, :]
                a, b = _nca_lse(q, cand[j:j + c_bs], ty_t[j:j + c_bs], temp, same)
                lp, ln = (a, b) if lp is None else (torch.logaddexp(lp, a), torch.logaddexp(ln, b))
            out.append(torch.sigmoid(lp - ln).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    hist = {k: [] for k in ["train_auc", "train_logloss", "valid_auc", "valid_logloss"]}
    best_score, best_epoch, best_state, wait = None, 0, None, 0
    for epoch in range(1, p.get("max_epochs", 40) + 1):
        model.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            cidx = torch.randint(0, n, (n_cand,), device=dev)
            both = torch.cat([idx, cidx])  # 질의와 후보를 한 번에 인코딩해 BatchNorm 통계를 같이 쓴다
            emb = model(tn_t[both], tc_t[both])
            lp, ln = _nca_lse(emb[:len(idx)], emb[len(idx):], ty_t[cidx], temp, idx[:, None] == cidx[None, :])
            opt.zero_grad()
            bce(lp - ln, ty_t[idx]).backward()
            opt.step()
        cand = encode_train()
        p_tr, p_va = predict(tn[sub], tc[sub], cand, rows=sub), predict(vn, vc, cand)
        del cand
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
    cand = encode_train()
    curves = {k: (np.arange(1, len(v) + 1), np.asarray(v)) for k, v in hist.items()}
    return predict(vn, vc, cand), predict(sn, sc, cand), best_epoch, curves


def build_model(p, n_num, cards, tn, seed):
    """config params의 arch(기본 mlp)로 모델을 만든다. tn: 학습 fold의 수치 입력(구간 경계를 정할 때만 쓴다)."""
    arch = p.get("arch", "mlp")
    if arch == "mlp":  # num_embedding: ple이면 수치 열을 PLE 임베딩으로 (TabM과 같은 n_bins·d_num)
        edges = quantile_edges(tn, p.get("n_bins", 32), seed) if p.get("num_embedding") == "ple" else None
        return MLP(n_num, cards, p.get("emb_dim_max", 8), p.get("hidden", [256, 128]), p.get("dropout", 0.3),
                   edges=edges, d_num=p.get("d_num", 16))
    if arch == "denselight":  # 기본값은 LightAutoML TorchModel이 denselight에 주는 값(은닉 512 × 3, dropout 0.1, 입력 dropout 0.1)
        edges = quantile_edges(tn, p.get("n_bins", 32), seed) if p.get("num_embedding") == "ple" else None
        return DenseLight(n_num, cards, p.get("emb_dim_max", 8), p.get("hidden", [512, 512, 512]), p.get("dropout", 0.1),
                          edges=edges, d_num=p.get("d_num", 16), input_dropout=p.get("input_dropout", 0.1),
                          detach_input=p.get("detach_input", True))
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
    if arch == "node":
        return NODE(n_num, cards, p.get("emb_dim_max", 8), p.get("n_trees", 512), p.get("depth", 6),
                    p.get("n_layers", 2), p.get("dropout", 0.0))
    if arch == "tabnet":
        return TabNet(n_num, cards, p.get("emb_dim_max", 8), p.get("n_d", 32), p.get("n_a", 32), p.get("n_steps", 4),
                      p.get("gamma", 1.5))
    if arch == "sae":
        return SAE(n_num, cards, p.get("emb_dim_max", 8), p.get("code_dim", 64), p.get("dec_hidden", 256),
                   p.get("hidden", [512, 256]), p.get("dropout", 0.2), p.get("noise", "gauss"), p.get("noise_std", 0.1),
                   p.get("noise_p", 0.15), p.get("w_rec", 1.0), p.get("w_ae", 1.0))
    raise ValueError(f"알 수 없는 arch: {arch}")


def _prep(X_tr, X_va, X_te, cat_cols, max_u, seed, return_enc=False):
    num = [c for c in X_tr.columns if c not in cat_cols]
    wide = [c for c in num if X_tr[c].nunique() > max_u]
    narrow = [c for c in num if c not in wide]
    # 변환기에는 numpy 배열로 넘긴다. 파생 피처 열 이름에 str과 np.str_가 섞이면 sklearn이 DataFrame 입력을 거부한다(`083`). 값은 같다
    # 한쪽 목록이 비면(열을 골라 뺀 입력 — 419) 그 변환은 맞추지 않는다. 둘 다 있으면 이전과 같다
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200_000,
                             random_state=seed).fit(X_tr[wide].to_numpy()) if wide else None
    ss = StandardScaler().fit(X_tr[narrow].to_numpy(np.float32)) if narrow else None

    def enc(X, chunk=100_000):
        # 행 단위로 끊어 float32 배열에 바로 채운다. 열이 수백 개(파생 피처)일 때 float64 중간 배열이 RAM을 넘지 않게 한다.
        # 결측(파생 피처의 0 나누기 등)은 변환 뒤 0으로 둔다 — 분위수 정규에서는 중앙값, 표준화에서는 평균 자리다.
        # 원본 24개에는 결측이 없어 이전 실험의 값은 그대로다
        xn = np.empty((len(X), len(wide) + len(narrow)), dtype=np.float32)
        for i in range(0, len(X), chunk):
            part = X.iloc[i:i + chunk]
            if wide:
                xn[i:i + chunk, :len(wide)] = qt.transform(part[wide].to_numpy())
            if narrow:
                xn[i:i + chunk, len(wide):] = ss.transform(part[narrow].to_numpy(np.float32))
        np.nan_to_num(xn, copy=False, nan=0.0)
        xc = np.stack([X[c].cat.codes.to_numpy() for c in cat_cols], axis=1).astype(np.int64)
        return xn, xc

    cards = [len(X_tr[c].cat.categories) for c in cat_cols]
    if return_enc:  # 학습 fold로 맞춘 변환을 다른 행(열 하나를 지운 holdout 등)에 다시 쓸 때 (src/col_select_ablate.py)
        return enc(X_tr), enc(X_va), enc(X_te), len(num), cards, enc
    return enc(X_tr), enc(X_va), enc(X_te), len(num), cards


def _zero_head(model):
    """GLM 시작: 마지막 층을 0으로 두어 첫 출력이 0(= 예측이 GLM 단독)이 되게 한다. 은닉층은 첫 걸음 뒤부터 기울기를 받는다."""
    if isinstance(model, MLP):
        torch.nn.init.zeros_(model.net[-1].weight)
        torch.nn.init.zeros_(model.net[-1].bias)
    elif isinstance(model, TabM):
        torch.nn.init.zeros_(model.head_w)
        torch.nn.init.zeros_(model.head_b)
    else:
        raise ValueError(f"GLM 시작은 mlp·tabm만 지원한다: {type(model).__name__}")


def fit_predict_nn(cfg, seed, X_tr, y_tr, X_va, y_va, X_te, cat_cols, margins=None, out=None):
    """margins: (학습, 검증, test) 행의 GLM logit (train.py glm_start). 주면 출력 logit에 더해 학습·예측한다(GLM 시작).
    out: dict에 want_predictor가 참이면 out["predictor"]에 (DataFrame → 확률) 함수를 담는다 — 학습 fold로 맞춘 전처리와 best epoch 모델로
    다른 행을 예측한다(열 하나를 지운 holdout, src/col_select_ablate.py). GLM 시작·grownet·mnca는 지원하지 않는다."""
    want = bool(out is not None and out.get("want_predictor"))
    if want and (margins is not None or p_arch(cfg) in ("grownet", "mnca")):
        raise ValueError("predictor는 GLM 시작·grownet·mnca를 지원하지 않는다")
    p = dict(cfg.get("params", {}))
    if p.get("arch") == "grownet":  # 단계별 부스팅이라 학습 루프가 다르다
        return fit_predict_grownet(cfg, seed, X_tr, y_tr, X_va, y_va, X_te, cat_cols, margins=margins)
    if p.get("arch") == "mnca":  # 예측이 학습 행 라벨의 거리 가중 평균이라 학습·예측 루프가 다르다
        if margins is not None:
            raise ValueError("mnca에는 출력 offset(GLM 시작) 자리가 없다. train.py가 GLM logit을 입력 열로 넣는다")
        return fit_predict_mnca(cfg, seed, X_tr, y_tr, X_va, y_va, X_te, cat_cols)
    es = cfg.get("early_stopping_rounds", 5)
    es_metric = cfg.get("early_stopping_metric", "logloss")
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    (tn, tc), (vn, vc), (sn, sc), n_num, cards, enc = _prep(X_tr, X_va, X_te, cat_cols, p.get("onehot_max_unique", 30), seed,
                                                            return_enc=True)
    to = lambda a: torch.from_numpy(a).to(dev)  # noqa: E731
    tn_t, tc_t, ty_t = to(tn), to(tc), to(y_tr.astype(np.float32))
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(tn), size=min(100_000, len(tn)), replace=False)  # 학습셋 곡선용 표본

    model = build_model(p, n_num, cards, tn, seed).to(dev)
    if margins is not None and hasattr(model, "train_loss"):
        raise ValueError("sae에는 출력 offset(GLM 시작)을 넣지 않았다")
    m_tr, m_va, m_te = margins if margins is not None else (None, None, None)
    if margins is not None:
        _zero_head(model)
    mtr_t = to(np.asarray(m_tr, np.float32)) if m_tr is not None else None

    def add(out, m):  # GLM 시작: 출력 logit에 GLM logit을 더한다. TabM 출력은 (B, k)
        if m is None:
            return out
        return out + (m[:, None] if out.dim() == 2 else m)

    opt =torch.optim.AdamW(model.parameters(), lr=p.get("lr", 1e-3), weight_decay=p.get("weight_decay", 1e-5))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)
    bce = torch.nn.BCEWithLogitsLoss()
    bs = p.get("batch_size", 2048)
    # TabM은 (행 × k × hidden) 활성값이 생겨 큰 배치로 예측하면 GPU 메모리(8GB)를 넘는다.
    # PLE 수치 임베딩도 (행 × 수치 열 × 구간 수) 중간 텐서가 커서, 122열 입력에서 65536행 예측이 4.85GB를 잡는다(2026-11-29 측정 — 학습은 0.5GB).
    # 예측 배치는 결과를 바꾸지 않으므로 PLE를 쓰면 8192로 둔다
    big = p.get("arch") == "tabm" or p.get("num_embedding") == "ple"
    pred_bs = p.get("predict_batch_size", 8192 if big else 65536)

    def loss_fn(out, yb):  # TabM은 (B, k) logit: 멤버 k개의 손실 평균
        return bce(out, yb[:, None].expand_as(out) if out.dim() == 2 else yb)

    @torch.no_grad()
    def predict(xn, xc, m=None):
        model.eval()
        out = []
        for i in range(0, len(xn), pred_bs):
            mb = None if m is None else to(np.asarray(m[i:i + pred_bs], np.float32))
            prob = torch.sigmoid(add(model(to(xn[i:i + pred_bs]), to(xc[i:i + pred_bs])), mb))
            out.append((prob.mean(1) if prob.dim() == 2 else prob).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    hist = {k: [] for k in ["train_auc", "train_logloss", "valid_auc", "valid_logloss"]}
    best_score, best_epoch, best_state, wait = None, 0, None, 0
    # fixed_epochs: N — 검증 셋으로 아무것도 고르지 않는다. N epoch를 학습률 그대로 다 돌고 마지막 epoch의 가중치를 쓴다
    # (넘치게 학습한 판을 일부러 만들 때 — 336의 RealMLP와 같은 방식). 검증 셋은 곡선 기록에만 쓰인다
    fixed = p.get("fixed_epochs")
    for epoch in range(1, int(fixed or p.get("max_epochs", 40)) + 1):
        model.train()
        perm = torch.randperm(len(tn_t), device=dev)
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            if hasattr(model, "train_loss"):  # sae: 본 분류 + 보조 분류 + 복원 손실을 모델이 직접 계산한다
                model.train_loss(tn_t[idx], tc_t[idx], ty_t[idx], bce).backward()
            else:
                loss_fn(add(model(tn_t[idx], tc_t[idx]), None if mtr_t is None else mtr_t[idx]), ty_t[idx]).backward()
            opt.step()
        p_tr, p_va = predict(tn[sub], tc[sub], None if m_tr is None else m_tr[sub]), predict(vn, vc, m_va)
        hist["train_auc"].append(competition_metric(y_tr[sub], p_tr))
        hist["train_logloss"].append(log_loss(y_tr[sub], p_tr))
        hist["valid_auc"].append(competition_metric(y_va, p_va))
        hist["valid_logloss"].append(log_loss(y_va, p_va))
        if fixed:
            best_epoch = epoch
            continue
        sched.step(hist["valid_logloss"][-1])
        score = hist["valid_logloss"][-1] if es_metric == "logloss" else -hist["valid_auc"][-1]
        if best_score is None or score < best_score:
            best_score, best_epoch, best_state, wait = score, epoch, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= es:
                break
    if not fixed:
        model.load_state_dict(best_state)
    curves = {k: (np.arange(1, len(v) + 1), np.asarray(v)) for k, v in hist.items()}
    if want:
        out["predictor"] = lambda X: predict(*enc(X))
    p_va_out, p_te_out = predict(vn, vc, m_va), predict(sn, sc, m_te)
    if not want:  # 다음 seed·fold나 다른 프로세스가 GPU 메모리를 쓸 수 있게 잡아 둔 캐시를 놓는다 (예측 함수를 넘길 때는 모델을 남긴다)
        del model, opt, tn_t, tc_t, ty_t
        torch.cuda.empty_cache()
    return p_va_out, p_te_out, best_epoch, curves


def p_arch(cfg):
    return dict(cfg.get("params", {})).get("arch", "mlp")
