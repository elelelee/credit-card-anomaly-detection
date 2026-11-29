"""413: MLP 입력 열을 하나씩 빼 보는 backward 선택. 바깥 fold마다 그 fold의 학습 행 안 holdout으로만 고른다 (nested, CLAUDE.md).

한 라운드에 모델 M개를 텐서 한 묶음(앞 차원 M)으로 동시에 학습한다 — 작은 MLP 하나는 GPU를 다 쓰지 못해서다:
- 기준 모델 1개: 지금 남은 열 전부
- placebo P개: 기준과 같되 초기값만 아주 조금(파라미터 표준편차 × placebo_eps) 흔든 것. 학습 무작위성이 낳는 차이의 폭을 잰다
- 지금 남은 열에서 하나씩 뺀 모델 n개
모든 모델은 같은 초기값(멤버 config로 만든 seed 초기값을 복사)·같은 배치 순서·같은 dropout 마스크를 쓴다(공통 난수). 기준과 뺀 모델의
차이에 학습 무작위성이 덜 섞이게 하려는 것이다. 열을 빼는 것은 그 열의 입력(PLE 임베딩 또는 범주 임베딩 출력)을 0으로 두는 것이고,
첫 층에서 그 열이 없는 모델과 같다. 학습 설정(구조·학습률·감쇠·멈춤)은 멤버 config의 nn 설정을 그대로 따른다(src/nn.py fit_predict_nn).

점수는 모델마다 holdout logloss의 최솟값(best epoch). Δ_c = (c를 뺀 모델) − (기준), 음수면 빼서 좋아진 것이다.
규칙(돌리기 전에 정함, 2026-11-29): 라운드마다 Δ_c < −(placebo |Δ|의 최댓값)인 열을 Δ가 작은 순으로 최대 max_drop_per_round개 빼되,
순위 상관 군집(평균 연결 |ρ| > cluster_rho)마다 하나까지만 뺀다 — 겹치는 열 둘은 혼자서는 둘 다 없어도 되는 것처럼 보이므로 한 번에
빼지 않고, 빼고 난 뒤 다음 라운드에서 다시 잰다. 뺄 열이 없거나 max_rounds에 닿으면 멈춘다.

확인용 holdout (config check_holdout, 2026-11-30 사용자 결정 — `425`부터): 고르는 holdout(A — 멈춤 시점·Δ·placebo)과 겹치지 않게 학습 행에서 사기 비율을
맞춰 check_holdout 비율을 더 뗀다(B). B는 고르는 데 쓰지 않고, 라운드마다 열을 줄여 다시 학습한 기준 모델을 B의 check_metric(auc 기본 — 대회 지표)으로
직전 라운드와 비교하는 데만 쓴다. 조금이라도 나빠지면 직전에 뺀 열을 되돌리고 멈춘다. 같은 holdout으로 고르고 확인하면 그 행에 맞춘 선택도 확인을
통과하기 때문이다(`422` fold 2: 고른 holdout에서 AUC +0.0049, 바깥 fold −0.00097). max_rounds 라운드에서 뺀 열도 기준 모델만 한 번 더 학습해
같은 확인을 거친다. check_holdout이 없으면 이전(413·422)과 같다.

config (exp/<exp_id>/config.yaml): member(고를 멤버의 config), seed, placebo, placebo_eps, max_drop_per_round, cluster_rho,
max_rounds, model_chunk(한 번에 forward하는 모델 수), parts(0~4 = 바깥 fold, full = test refit용 train 전체),
full_rule(majority면 full을 다시 고르지 않고 바깥 fold 다섯 선택 중 3개 이상에서 남은 열로 — 모두 train 라벨만 쓴다).
출력: cols_<part>.txt(남은 열, 원래 열 순서), rounds.jsonl(라운드마다 모델별 점수), metrics.json
"""
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # 결정적 GPU 연산 (train.py set_deterministic과 같다)
import numpy as np
import pandas as pd
import torch
import yaml
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import load_features, load_folds, load_test_ids  # noqa: E402
from features import add_features, select_features  # noqa: E402
from metric import competition_metric  # noqa: E402
from nn import MLP, _prep, build_model  # noqa: E402


class BatchedMLP(torch.nn.Module):
    """src/nn.py MLP(PLE 수치 임베딩) M개를 앞 차원으로 쌓은 것. 초기값은 ref를 복사한다. mask_num (M, n_num)·mask_cat (M, n_cat)이 0인 열은 뺀 것."""

    def __init__(self, ref, M, mask_num, mask_cat):
        super().__init__()
        assert isinstance(ref, MLP) and ref.ple is not None, "PLE 수치 임베딩 MLP만 지원한다"

        def rep(t):
            return torch.nn.Parameter(t.detach().clone()[None].repeat(M, *[1] * t.dim()))

        self.ple = ref.ple
        self.num_w, self.num_b = rep(ref.num_w), rep(ref.num_b)
        self.embs = torch.nn.ParameterList([rep(e.weight) for e in ref.embs])
        lin = [m for m in ref.net if isinstance(m, torch.nn.Linear)]
        bns = [m for m in ref.net if isinstance(m, torch.nn.BatchNorm1d)]
        self.Ws = torch.nn.ParameterList([rep(m.weight.T) for m in lin])  # (M, d_in, d_out)
        self.bs = torch.nn.ParameterList([rep(m.bias) for m in lin])
        self.gam = torch.nn.ParameterList([rep(b.weight) for b in bns])
        self.bet = torch.nn.ParameterList([rep(b.bias) for b in bns])
        for i, b in enumerate(bns):
            self.register_buffer(f"rm{i}", b.running_mean[None].repeat(M, 1).clone())
            self.register_buffer(f"rv{i}", b.running_var[None].repeat(M, 1).clone())
        self.n_bn = len(bns)
        self.p = next(m.p for m in ref.net if isinstance(m, torch.nn.Dropout))
        self.hidden = [m.weight.shape[0] for m in lin[:-1]]
        # 열을 빼는 마스크는 첫 층 가중치의 행에 건다: 그 열의 입력 칸에 곱해지는 행이 0이면 입력을 0으로 둔 것과 출력·기울기가 같다
        # (빠진 열의 임베딩 파라미터도 기울기 0). 큰 활성값 (M, B, n·d)에 마스크를 곱하는 메모리 왕복을 없앤다
        d_num = ref.num_w.shape[2]
        dims = [e.embedding_dim for e in ref.embs]
        row = torch.cat([mask_num.float().repeat_interleave(d_num, dim=1)]
                        + [mask_cat[:, i:i + 1].float().expand(-1, k) for i, k in enumerate(dims)], dim=1)
        self.register_buffer("row_mask", row)  # (M, 첫 층 입력 차원)
        self.n_num_in = mask_num.shape[1] * d_num
        self.cat_off = np.cumsum([self.n_num_in] + dims).tolist()

    def forward(self, z, xc, idx, drop=None):
        """z: PLE 출력 (B, n_num, T) — 모델 공통. idx: 이 묶음의 모델 번호. drop: 학습 때 층마다 (B, h) dropout 배율(모델 공통). 출력 (len(idx), B) logit."""
        e = torch.relu(torch.einsum("bnt,mntd->mbnd", z, self.num_w[idx]) + self.num_b[idx][:, None]).flatten(2)
        W0 = self.Ws[0][idx] * self.row_mask[idx][:, :, None]
        x = torch.baddbmm(self.bs[0][idx][:, None], e, W0[:, :self.n_num_in])
        for i, E in enumerate(self.embs):  # 범주 임베딩은 이어 붙이지 않고 첫 층의 해당 행과 따로 곱해 더한다
            x = x + torch.bmm(E[idx][:, xc[:, i]], W0[:, self.cat_off[i]:self.cat_off[i + 1]])
        for j in range(self.n_bn):
            if j > 0:
                x = torch.baddbmm(self.bs[j][idx][:, None], x, self.Ws[j][idx])
            rm, rv = getattr(self, f"rm{j}"), getattr(self, f"rv{j}")
            if drop is not None:  # BatchNorm1d 학습 모드와 같다: 배치 통계로 정규화하고 이동 평균(momentum 0.1, 불편 분산)을 갱신
                mu, var = x.mean(1), x.var(1, unbiased=False)
                with torch.no_grad():
                    n = x.shape[1]
                    rm[idx] = 0.9 * rm[idx] + 0.1 * mu
                    rv[idx] = 0.9 * rv[idx] + 0.1 * var * n / (n - 1)
            else:
                mu, var = rm[idx], rv[idx]
            x = (x - mu[:, None]) / torch.sqrt(var[:, None] + 1e-5) * self.gam[j][idx][:, None] + self.bet[j][idx][:, None]
            x = torch.relu(x)
            if drop is not None:
                x = x * drop[j]
        return torch.baddbmm(self.bs[-1][idx][:, None], x, self.Ws[-1][idx]).squeeze(2)


class BatchedAdamW:
    """torch.optim.AdamW와 같은 갱신을 모델마다 다른 학습률(lr 벡터, 길이 M)로. lr 0인 모델은 바뀌지 않는다."""

    def __init__(self, params, lr, wd, betas=(0.9, 0.999), eps=1e-8):
        self.params, self.lr, self.wd, self.b1, self.b2, self.eps = list(params), lr, wd, betas[0], betas[1], eps
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t = 0

    @torch.no_grad()
    def step(self):
        self.t += 1
        bc1, bc2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for p, m, v in zip(self.params, self.m, self.v):
            g = p.grad if p.grad is not None else torch.zeros_like(p)
            lr = self.lr.view(-1, *[1] * (p.dim() - 1))
            p.mul_(1 - lr * self.wd)
            m.mul_(self.b1).add_(g, alpha=1 - self.b1)
            v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            p.sub_(lr / bc1 * m / (v.sqrt() / math.sqrt(bc2) + self.eps))

    def zero_grad(self):
        for p in self.params:
            p.grad = None


def train_round(ref, data, mask_num, mask_cat, mcfg, scfg, n_placebo, dev, log, check=None):
    """모델 M개를 함께 학습하고 모델마다 (best holdout logloss, best epoch, 그 epoch의 holdout AUC)를 돌려준다.
    check = (B 수치 텐서, B 범주 텐서, B 라벨)이면 기준 모델(0번)이 A로 고른 best epoch에서 낸 B 예측의 (logloss, AUC)를 넷째 값으로 더 돌려준다."""
    p = mcfg["params"]
    tn_t, tc_t, ty_t, vn_t, vc_t, vy = data
    M = mask_num.shape[0]
    model = BatchedMLP(ref, M, mask_num, mask_cat).to(dev)
    g = torch.Generator(device="cpu").manual_seed(int(scfg["seed"]) + 7)
    with torch.no_grad():  # placebo: 모델 1..P의 초기값을 조금 흔든다
        for q in model.parameters():
            sd = float(q[0].float().std()) if q[0].numel() > 1 else 0.0
            for i in range(1, 1 + n_placebo):
                q[i] += float(scfg["placebo_eps"]) * sd * torch.randn(q[i].shape, generator=g).to(dev)
    lr = torch.full((M,), float(p.get("lr", 1e-3)), device=dev)
    opt = BatchedAdamW(model.parameters(), lr, float(p.get("weight_decay", 1e-5)))
    bs, es, max_ep = int(p.get("batch_size", 2048)), int(mcfg.get("early_stopping_rounds", 5)), int(p.get("max_epochs", 40))
    chunk = int(scfg.get("model_chunk", 16))
    best = torch.full((M,), float("inf"), device=dev, dtype=torch.float64)
    best_ep = torch.zeros(M, dtype=torch.long, device=dev)
    wait = torch.zeros(M, dtype=torch.long, device=dev)
    plat_best = torch.full((M,), float("inf"), device=dev, dtype=torch.float64)
    plat_bad = torch.zeros(M, dtype=torch.long, device=dev)
    stopped = torch.zeros(M, dtype=torch.bool, device=dev)
    best_prob = torch.zeros((M, len(vy)), device=dev)
    best_prob_b = torch.zeros(len(check[2]), device=dev) if check is not None else None
    vy_t = torch.from_numpy(vy.astype(np.float64)).to(dev)
    hid = model.hidden
    torch.manual_seed(int(scfg["seed"]) + 1)  # 배치 순서·dropout 마스크: 모든 모델·모든 라운드에 같다
    t0 = time.time()
    for epoch in range(1, max_ep + 1):
        act = torch.nonzero(~stopped).flatten()
        model.train()
        perm = torch.randperm(len(tn_t), device=dev)
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            z, xc, yb = model.ple(tn_t[idx]), tc_t[idx], ty_t[idx]
            drop = [(torch.rand((len(idx), h), device=dev) > model.p).float() / (1 - model.p) for h in hid]
            for c in range(0, len(act), chunk):
                mi = act[c:c + chunk]
                out = model(z, xc, mi, drop)
                torch.nn.functional.binary_cross_entropy_with_logits(
                    out, yb[None].expand_as(out), reduction="none").mean(1).sum().backward()
            opt.step()
            opt.zero_grad()
        model.eval()
        prob = torch.zeros((len(act), len(vy)), device=dev)
        with torch.no_grad():
            for r in range(0, len(vy), 16384):
                z, xc = model.ple(vn_t[r:r + 16384]), vc_t[r:r + 16384]
                for c in range(0, len(act), chunk):
                    prob[c:c + chunk, r:r + 16384] = torch.sigmoid(model(z, xc, act[c:c + chunk]))
            pp = prob.double().clamp(1e-15, 1 - 1e-15)
            ll = -(vy_t * pp.log() + (1 - vy_t) * (1 - pp).log()).mean(1)
            # ReduceLROnPlateau(mode min, factor 0.5, patience 2, threshold 1e-4 rel) — nn.py와 같다
            pb = ll < plat_best[act] * (1 - 1e-4)
            plat_best[act[pb]] = ll[pb]
            plat_bad[act[pb]] = 0
            plat_bad[act[~pb]] += 1
            cut = act[plat_bad[act] > 2]
            lr[cut] *= 0.5
            plat_bad[cut] = 0
            imp = ll < best[act]  # early stopping: nn.py와 같이 엄격한 부등호, 인내 es
            best[act[imp]], best_ep[act[imp]], wait[act[imp]] = ll[imp], epoch, 0
            best_prob[act[imp]] = prob[imp]
            if check is not None and int(act[0]) == 0 and bool(imp[0]):  # 기준 모델이 A에서 나아진 epoch의 B 예측만 남긴다
                bn_t, bc_t, _ = check
                for r in range(0, len(bn_t), 16384):
                    best_prob_b[r:r + 16384] = torch.sigmoid(model(model.ple(bn_t[r:r + 16384]), bc_t[r:r + 16384], act[:1]))[0]
            wait[act[~imp]] += 1
            stopped |= wait >= es
            lr[stopped] = 0.0
        log(f"    epoch {epoch}: 학습 중 {len(act)}개 · 기준 holdout logloss {best[0].item():.6f} (epoch {best_ep[0].item()}) · "
            f"{time.time() - t0:.0f}s")
        if bool(stopped.all()):
            break
    bp = best_prob.cpu().numpy()
    auc = [competition_metric(vy, bp[m]) for m in range(M)]
    if check is None:
        return best.cpu().numpy(), best_ep.cpu().numpy(), np.array(auc)
    pb_, by = best_prob_b.double().cpu().numpy(), check[2]
    pc = np.clip(pb_, 1e-15, 1 - 1e-15)
    b_ll = float(-(by * np.log(pc) + (1 - by) * np.log(1 - pc)).mean())
    return best.cpu().numpy(), best_ep.cpu().numpy(), np.array(auc), (b_ll, float(competition_metric(by, pb_)))


def clusters(tn, names_num, cat_names, rho, seed):
    """수치 열의 순위 상관 군집 번호(평균 연결, |ρ| > rho이면 같은 군집). 범주 열은 각자 군집 하나."""
    rng = np.random.default_rng(seed)
    S = pd.DataFrame(tn[rng.choice(len(tn), min(200_000, len(tn)), replace=False)], columns=names_num)
    R = np.nan_to_num(S.rank().corr().to_numpy(), nan=0.0)
    D = 1 - np.abs(R)
    np.fill_diagonal(D, 0)
    lab = fcluster(linkage(squareform(D, checks=False), "average"), 1 - rho, "distance")
    out = {c: int(v) for c, v in zip(names_num, lab)}
    out.update({c: int(lab.max()) + 1 + i for i, c in enumerate(cat_names)})
    return out


def select_part(part, X_tr, y_tr, cat_cols, mcfg, scfg, dev, log, rounds_f):
    seed = int(scfg["seed"])
    p = mcfg["params"]
    hold = float(scfg.get("holdout", 0.1))
    # holdout: train.py와 같은 방식(바깥 fold k는 seed*100+k, 전체 train은 full_fit과 같은 seed*100+99)으로 사기 비율을 맞춰 뗀다.
    # 그래서 seed 42의 멤버 학습이 멈춤 시점을 고를 holdout과 같은 행이다
    rng = np.random.default_rng(seed * 100 + (99 if part == "full" else int(part)))
    h = np.zeros(len(y_tr), bool)
    for c in (0, 1):
        idx_c = np.flatnonzero(y_tr == c)
        h[rng.choice(idx_c, int(round(hold * len(idx_c))), replace=False)] = True
    b = check_mask(y_tr, h, seed, part, float(scfg["check_holdout"])) if scfg.get("check_holdout") else np.zeros(len(y_tr), bool)
    X_fit, X_hold = X_tr.iloc[np.flatnonzero(~h & ~b)], X_tr.iloc[np.flatnonzero(h)]
    y_fit, y_hold = y_tr[~h & ~b], y_tr[h]
    X_chk, y_chk = (X_tr.iloc[np.flatnonzero(b)], y_tr[b]) if b.any() else (X_hold.iloc[:2], None)
    max_u = p.get("onehot_max_unique", 30)
    (tn, tc), (vn, vc), (bn, bc), n_num, cards = _prep(X_fit, X_hold, X_chk, cat_cols, max_u, seed)
    num = [c for c in X_fit.columns if c not in cat_cols]
    wide = [c for c in num if X_fit[c].nunique() > max_u]
    names_num = wide + [c for c in num if c not in wide]  # _prep의 열 순서
    del X_fit, X_hold, X_chk
    if y_chk is not None:
        log(f"  {part}: 학습 {int((~h & ~b).sum()):,}행 · 고르는 holdout A {int(h.sum()):,}행 · 확인 holdout B {int(b.sum()):,}행 "
            f"(사기 {int(y_chk.sum())}) · 확인 지표 B {scfg.get('check_metric', 'auc')}")
    cl = clusters(tn, names_num, list(cat_cols), float(scfg.get("cluster_rho", 0.9)), seed)
    torch.manual_seed(seed)  # fit_predict_nn과 같은 순서로 초기값을 만든다 (seed 42 멤버의 첫 초기값과 같다)
    np.random.seed(seed)
    ref = build_model(p, n_num, cards, tn, seed)
    to = lambda a: torch.from_numpy(a).to(dev)  # noqa: E731
    data = (to(tn), to(tc), to(y_fit.astype(np.float32)), to(vn), to(vc), y_hold)
    check = (to(bn), to(bc), y_chk.astype(np.float64)) if y_chk is not None else None
    use_auc = scfg.get("check_metric", "auc") == "auc"
    names = names_num + list(cat_cols)
    active = list(names)
    n_pl = int(scfg.get("placebo", 4))
    hist = []
    prev = None  # (직전 라운드 기준 logloss, 직전 라운드의 열 목록, 직전 라운드에 뺀 열, 직전 라운드 B (logloss, AUC))
    max_r = int(scfg.get("max_rounds", 8))
    for r in range(1, max_r + (2 if check is not None else 1)):
        t0 = time.time()
        verify_only = r > max_r  # max_rounds 라운드에서 뺀 열을 확인만 한다 (기준 모델 하나)
        if verify_only and prev is None:
            break
        n_pl_r = 0 if verify_only else n_pl
        M = 1 if verify_only else 1 + n_pl + len(active)
        keep = np.array([c in active for c in names], np.float32)
        masks = np.tile(keep, (M, 1))
        if not verify_only:
            for j, c in enumerate(active):
                masks[1 + n_pl + j, names.index(c)] = 0.0
        mt = torch.from_numpy(masks)
        log(f"  {part} 라운드 {r}: 열 {len(active)}개 · 모델 {M}개" + (" (마지막 라운드에 뺀 열 확인만)" if verify_only else ""))
        res = train_round(ref, data, mt[:, :n_num], mt[:, n_num:], mcfg, scfg, n_pl_r, dev, log, check=check)
        ll, ep, auc = res[:3]
        bchk = res[3] if check is not None else None
        if check is not None and prev is not None:
            worse = bchk[1] < prev[3][1] if use_auc else bchk[0] > prev[3][0]
        else:
            worse = prev is not None and ll[0] > prev[0]
        if scfg.get("revert_if_worse") and prev is not None and worse:
            # 사용자 결정(2026-11-29 "조금이라도 나빠지면 빼지 마"): 한 번에 뺀 뒤 기준이 조금이라도 나빠지면 그 라운드에 뺀 열을 되돌리고 멈춘다.
            # check_holdout이 있으면 고르는 데 쓰지 않은 B로 판단한다 (2026-11-30)
            rec = dict(part=str(part), round=r, n_active=len(active), base_logloss=float(ll[0]), base_auc=float(auc[0]),
                       base_epoch=int(ep[0]), reverted=prev[2], prev_base_logloss=prev[0], dropped=[],
                       minutes=round((time.time() - t0) / 60, 2))
            if bchk is not None:
                rec.update(check_logloss=bchk[0], check_auc=bchk[1], prev_check_logloss=prev[3][0], prev_check_auc=prev[3][1])
            hist.append(rec)
            with open(rounds_f, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            what = (f"B AUC {bchk[1]:.5f} < 직전 {prev[3][1]:.5f}" if use_auc else f"B logloss {bchk[0]:.6f} > 직전 {prev[3][0]:.6f}") \
                if bchk is not None else f"기준 logloss {ll[0]:.6f} > 직전 {prev[0]:.6f}"
            log(f"  {part} 라운드 {r}: {what} → 직전에 뺀 {len(prev[2])}열을 되돌리고 멈춘다 · {rec['minutes']}분")
            active = prev[1]
            break
        if verify_only:
            rec = dict(part=str(part), round=r, n_active=len(active), base_logloss=float(ll[0]), base_auc=float(auc[0]),
                       base_epoch=int(ep[0]), verify_only=True, check_logloss=bchk[0], check_auc=bchk[1],
                       prev_check_logloss=prev[3][0], prev_check_auc=prev[3][1], dropped=[], minutes=round((time.time() - t0) / 60, 2))
            hist.append(rec)
            with open(rounds_f, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log(f"  {part} 라운드 {r}: B AUC {bchk[1]:.5f} (직전 {prev[3][1]:.5f}) → 마지막에 뺀 {len(prev[2])}열을 남긴다 · {rec['minutes']}분")
            break
        d_pl = ll[1:1 + n_pl] - ll[0]
        thr = float(np.max(np.abs(d_pl)))
        d = {c: float(ll[1 + n_pl + j] - ll[0]) for j, c in enumerate(active)}
        cand = sorted((c for c in active if d[c] < -thr), key=lambda c: d[c])
        drop, used = [], set()
        for c in cand:
            if cl[c] in used:
                continue
            drop.append(c)
            used.add(cl[c])
            if len(drop) >= int(scfg.get("max_drop_per_round", 10)):
                break
        rec = dict(part=str(part), round=r, n_active=len(active), base_logloss=float(ll[0]), base_auc=float(auc[0]),
                   base_epoch=int(ep[0]), placebo_delta=[float(v) for v in d_pl], threshold=thr,
                   n_below_zero=int(sum(v < 0 for v in d.values())), n_below_threshold=len(cand), dropped=drop,
                   delta={c: round(v, 7) for c, v in sorted(d.items(), key=lambda t: t[1])},
                   auc_delta={c: round(float(auc[1 + n_pl + j] - auc[0]), 6) for j, c in enumerate(active)},
                   epoch={c: int(ep[1 + n_pl + j]) for j, c in enumerate(active)},
                   cluster={c: cl[c] for c in active}, minutes=round((time.time() - t0) / 60, 2))
        if bchk is not None:
            rec.update(check_logloss=bchk[0], check_auc=bchk[1])
        hist.append(rec)
        with open(rounds_f, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log(f"  {part} 라운드 {r}: 기준 logloss {ll[0]:.6f}" + (f" · B AUC {bchk[1]:.5f}" if bchk is not None else "")
            + f" · placebo 폭 {thr:.2e} · Δ<0 {rec['n_below_zero']}개 · 폭 밖 {len(cand)}개 · 뺌 {drop} · {rec['minutes']}분")
        if not drop:
            break
        prev = (float(ll[0]), list(active), list(drop), bchk)
        active = [c for c in active if c not in drop]
    return active, hist


def member_data(mcfg_all):
    """멤버 config대로 train.py main과 같은 순서로 피처를 만든다 (target encoding 표 → 파생 열 → feature_keep).
    → (X, y, fold, cat_cols, te, keep). target encoding 열은 part_data가 바깥 fold마다 붙인다."""
    X, y, fold, X_te, cat_cols = load_features(mcfg_all.get("data", "train"))
    te = None
    if "target_enc" in mcfg_all:
        from target_enc import NestedTE

        both = pd.concat([X, X_te], ignore_index=True)
        te = NestedTE(both, y, fold, mcfg_all["target_enc"].get("smooth", 30.0),
                      ids=np.r_[load_folds()["id"].to_numpy(), load_test_ids()])
        del both
    X, X_te, cat_cols, _ = add_features(X, X_te, cat_cols, mcfg_all.get("features", "raw"), return_groups=True)
    del X_te
    keep = None
    if "feature_keep" in mcfg_all:
        keep = set(select_features(pd.read_csv(ROOT / mcfg_all["feature_keep"]["from"]), mcfg_all["feature_keep"]))
        X = X[[c for c in X.columns if c in keep]]
        cat_cols = [c for c in cat_cols if c in keep]
    return X, y, fold, cat_cols, te, keep


def part_data(part, X, y, fold, te, keep):
    """바깥 fold part(0~4)의 학습 행, 또는 part == 'full'이면 train 전체 — target encoding 열을 붙인 (X_tr, y_tr)."""
    if part == "full":
        T_tr = te.full_features(keep)[0] if te is not None else None
        X_tr, y_tr = X.reset_index(drop=True), y
    else:
        tr_idx = np.flatnonzero(fold != int(part))
        T_tr = te.fold_features(int(part), keep)[0] if te is not None else None
        X_tr, y_tr = X.iloc[tr_idx].reset_index(drop=True), y[tr_idx]
    if T_tr is not None:
        X_tr = pd.concat([X_tr, T_tr], axis=1)
    return X_tr, y_tr


def check_mask(y_tr, h, seed, part, frac):
    """확인용 holdout B: 고르는 holdout h와 겹치지 않게, 학습 행 전체의 frac 비율을 사기 비율을 맞춰 뗀다 (seed는 h와 다른 흐름)."""
    rng = np.random.default_rng(seed * 100 + (99 if part == "full" else int(part)) + 50_000)
    b = np.zeros(len(y_tr), bool)
    for c in (0, 1):
        idx_c = np.flatnonzero((y_tr == c) & ~h)
        b[rng.choice(idx_c, int(round(frac * int((y_tr == c).sum()))), replace=False)] = True
    return b


def holdout_mask(y_tr, seed, part, hold):
    """train.py와 같은 방식(바깥 fold k는 seed*100+k, 전체 train은 full_fit과 같은 seed*100+99)으로 사기 비율을 맞춰 뗀 holdout 행."""
    rng = np.random.default_rng(seed * 100 + (99 if part == "full" else int(part)))
    h = np.zeros(len(y_tr), bool)
    for c in (0, 1):
        idx_c = np.flatnonzero(y_tr == c)
        h[rng.choice(idx_c, int(round(hold * len(idx_c))), replace=False)] = True
    return h


def majority_full(exp_dir, X_cols, log):
    """test refit용 열: 바깥 fold 다섯 선택 중 3개 이상에서 남은 열 (모두 train 라벨만 쓴다)."""
    lists = [set(c.strip() for c in (exp_dir / f"cols_fold{k}.txt").read_text(encoding="utf-8").splitlines() if c.strip())
             for k in range(5)]
    allc = list(dict.fromkeys(list(X_cols) + [c for s in lists for c in sorted(s)]))
    cols = [c for c in allc if sum(c in s for s in lists) >= 3]
    (exp_dir / "cols_full.txt").write_text("\n".join(cols) + "\n", encoding="utf-8")
    log(f"full: 다섯 fold 중 3개 이상에서 남은 열 {len(cols)}개")
    return dict(rule="majority 3/5", n_kept=len(cols),
                votes={c: sum(c in s for s in lists) for c in allc if sum(c in s for s in lists) < 5})


def main(config_path):
    config_path = Path(config_path).resolve()
    exp_dir = config_path.parent
    scfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    mcfg_all = yaml.safe_load((ROOT / scfg["member"]).read_text(encoding="utf-8"))
    mcfg = mcfg_all["model"]
    assert mcfg["type"] == "nn" and mcfg["params"].get("arch", "mlp") == "mlp" and mcfg["params"].get("num_embedding") == "ple"
    torch.backends.cuda.matmul.allow_tf32 = bool(scfg.get("tf32", True))  # 고르는 데만 쓴다. 멤버 학습은 nn.py 그대로(fp32)
    torch.use_deterministic_algorithms(bool(scfg.get("deterministic", True)), warn_only=True)
    dev = torch.device("cuda")
    logf = open(exp_dir / "select.log", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    # 피처는 train.py main과 같은 순서로 만든다 (target encoding 표 → 파생 열 → feature_keep)
    X, y, fold, X_te, cat_cols = load_features(mcfg_all.get("data", "train"))
    te = None
    if "target_enc" in mcfg_all:
        from target_enc import NestedTE

        both = pd.concat([X, X_te], ignore_index=True)
        te = NestedTE(both, y, fold, mcfg_all["target_enc"].get("smooth", 30.0),
                      ids=np.r_[load_folds()["id"].to_numpy(), load_test_ids()])
        del both
    X, X_te, cat_cols, col_group = add_features(X, X_te, cat_cols, mcfg_all.get("features", "raw"), return_groups=True)
    del X_te
    keep = None
    if "feature_keep" in mcfg_all:
        keep = set(select_features(pd.read_csv(ROOT / mcfg_all["feature_keep"]["from"]), mcfg_all["feature_keep"]))
        X = X[[c for c in X.columns if c in keep]]
        cat_cols = [c for c in cat_cols if c in keep]
    rounds_f = exp_dir / "rounds.jsonl"
    summary = {}
    for part in scfg.get("parts", [0, 1, 2, 3, 4, "full"]):
        out_f = exp_dir / f"cols_{'full' if part == 'full' else f'fold{part}'}.txt"
        if out_f.exists():
            log(f"{part}: {out_f.name}가 있어 건너뛴다")
            continue
        if part == "full" and scfg.get("full_rule") == "majority":
            # test refit용 열: train 전체로 다시 고르지 않고, 바깥 fold 다섯 선택 중 과반에서 남은 열 (모두 train 라벨만 쓴다)
            lists = [set(c.strip() for c in (exp_dir / f"cols_fold{k}.txt").read_text(encoding="utf-8").splitlines() if c.strip())
                     for k in range(5)]
            order = [c.strip() for c in (exp_dir / "cols_fold0.txt").read_text(encoding="utf-8").splitlines() if c.strip()]
            order += [c for s in lists for c in sorted(s) if c not in order]
            allc = list(dict.fromkeys(list(X.columns) + [c for c in order if c not in X.columns]))
            cols = [c for c in allc if sum(c in s for s in lists) >= 3]
            out_f.write_text("\n".join(cols) + "\n", encoding="utf-8")
            summary["full"] = dict(rule="majority 3/5", n_kept=len(cols),
                                   votes={c: sum(c in s for s in lists) for c in allc if sum(c in s for s in lists) < 5})
            log(f"full: 다섯 fold 중 3개 이상에서 남은 열 {len(cols)}개")
            prev = json.loads((exp_dir / "metrics.json").read_text(encoding="utf-8")) if (exp_dir / "metrics.json").exists() else {}
            prev.update(summary)
            (exp_dir / "metrics.json").write_text(json.dumps(prev, ensure_ascii=False, indent=1), encoding="utf-8")
            continue
        t0 = time.time()
        if part == "full":
            T_tr, _ = te.full_features(keep) if te is not None else (None, None)
            X_tr, y_tr = X.reset_index(drop=True), y
        else:
            tr_idx = np.flatnonzero(fold != int(part))
            T_tr = te.fold_features(int(part), keep)[0] if te is not None else None
            X_tr, y_tr = X.iloc[tr_idx].reset_index(drop=True), y[tr_idx]
        if T_tr is not None:
            X_tr = pd.concat([X_tr, T_tr], axis=1)
        del T_tr
        log(f"{part}: 학습 행 {len(X_tr):,} · 열 {X_tr.shape[1]}")
        active, hist = select_part(part, X_tr, y_tr, cat_cols, mcfg, scfg, dev, log, rounds_f)
        cols = [c for c in X_tr.columns if c in set(active)]  # 원래 열 순서
        removed = [c for c in X_tr.columns if c not in set(active)]
        del X_tr
        out_f.write_text("\n".join(cols) + "\n", encoding="utf-8")
        summary[str(part)] = dict(n_start=len(cols) + len(removed), n_kept=len(cols), removed=removed,
                                  rounds=len(hist), minutes=round((time.time() - t0) / 60, 1))
        log(f"{part}: {len(cols) + len(removed)}열 → {len(cols)}열 · 뺀 열 {removed} · {summary[str(part)]['minutes']}분")
        prev = json.loads((exp_dir / "metrics.json").read_text(encoding="utf-8")) if (exp_dir / "metrics.json").exists() else {}
        prev.update(summary)
        (exp_dir / "metrics.json").write_text(json.dumps(prev, ensure_ascii=False, indent=1), encoding="utf-8")
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1])
