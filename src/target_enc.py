"""fold 안에서 다시 fold를 나누는(nested) target encoding.

키(범주·자릿수·구간 조합)의 수준마다 사기율을 구해 피처로 쓴다. 타깃을 쓰므로 계산에 들어가는 행을 엄격히 가른다.
바깥 fold k의 모델을 학습할 때:

- 검증 행(fold k)과 test 행: fold k를 뺀 나머지 4개 fold의 사기율
- 학습 행(fold j ≠ k): fold k와 자기 fold j를 모두 뺀 3개 fold의 사기율

학습 행에 자기 자신의 타깃이 들어간 사기율을 주면, 모델은 그 열을 '정답이 섞인 열'로 배우고 검증에서는 그렇지 않아 무너진다.
학습 행은 3개 fold, 검증 행은 4개 fold로 계산해 표본 수가 다르다는 차이는 남는다 (평활이 조금 덜 걸린다).

계산은 fold별 합·개수 표를 한 번 만들어 두고 빼는 방식이라 키 하나에 수십 ms다.
"""
import numpy as np
import pandas as pd

from features import TE_2D, TE_SUMS, te_keys


def _logit(a):
    a = np.clip(a, 1e-6, 1 - 1e-6)
    return np.log(a / (1 - a))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# ---------------------------------------------------------------- GLMM (무작위 절편 로지스틱)

def shrink_variance(u, v):
    """키 하나의 수준 간 분산 τ²를 다시 추정한다. u: 관측된 수준들의 효과(로짓), v: 그 효과의 사후 분산.

    τ²가 평활 강도를 정한다 — 사기율 p 근처에서 평활 상수 m ≈ 1 / (τ² · p(1−p))이다 (p = 0.0167이면 τ = 1.4 → m 30, τ = 0.3 → m 680).
    기본은 Laplace 근사 EM의 갱신식 mean(u² + v)다. 수준마다 같은 비중이라 행이 몇 개뿐인 수준이 많은 키(값 그대로 키)에서는
    v가 τ² 근처에 머물러 수렴이 느리다. 하한 1e-4(τ = 0.01)는 열이 상수로 무너지는 것만 막는다.
    """
    return float(np.clip(np.mean(u * u + v), 1e-4, 25.0))


def glmm_encode(S, N, n_iter=25):
    """수준별 (사기 수 S, 행 수 N)에서 logit P(y=1) = b0 + u_수준, u ~ N(0, τ²)를 맞추고 수준별 사기 확률을 돌려준다.

    m-추정(평활 상수 고정)과 달리 τ²를 이 키의 데이터에서 추정한다. 수준 간 차이가 표본 잡음 정도인 키는 τ²가 작아져
    전부 사전 확률 쪽으로 당겨지고, 차이가 분명한 키는 덜 당겨진다. 행이 없는 수준(N = 0)은 u = 0이라 sigmoid(b0)다.
    """
    S, N = np.asarray(S, np.float64), np.asarray(N, np.float64)
    seen = N > 0
    b0, tau2, u = _logit(S.sum() / N.sum()), 1.0, np.zeros(len(S))
    for _ in range(n_iter):
        for _ in range(3):                       # 수준별 효과: 벌점 붙은 가능도의 Newton 갱신
            p = _sigmoid(b0 + u)
            # 한 걸음은 ±1로 제한한다. 사기율이 사전 확률의 수십 배인 수준(cvv 2회 등)에서 제한 없는 Newton은 양 끝을 오가며 발산한다
            u += np.clip((S - N * p - u / tau2) / (N * p * (1 - p) + 1 / tau2), -1, 1)
        p = _sigmoid(b0 + u)
        w = N * p * (1 - p)
        b0 += np.clip((S - N * p).sum() / w.sum(), -1, 1)   # 절편
        tau2 = shrink_variance(u[seen], 1 / (w[seen] + 1 / tau2))
    return _sigmoid(b0 + u).astype(np.float32), tau2


class JointGLMM:
    """키 여러 개를 한 모형에 넣은 가산 혼합 모형: logit P = b0 + Σ_k u_k[수준], u_k ~ N(0, τ_k²).

    키별 target encoding은 각 키의 주변 사기율이라, 서로 묶인 키(업종과 가맹점 위험 점수 등)의 효과를 합하면 같은 것을 두 번 센다
    (`te_nb_main`이 그런 합이다). 여기서는 다른 키를 통제한 뒤의 몫(부분 효과)을 키마다 구한다.
    한 번에 한 키씩 나머지를 고정하고 Newton 갱신하는 backfitting이고, 분산은 키마다 shrink_variance로 추정한다.
    """

    def __init__(self, codes, n_levels, sweeps=8):
        self.codes, self.L, self.sweeps = codes, n_levels, sweeps

    def fit(self, rows, y):
        codes = [c[rows].astype(np.int64) for c in self.codes]
        y = y[rows]
        b0 = _logit(y.mean())
        u = [np.zeros(l) for l in self.L]
        tau2 = np.ones(len(codes))
        eta = np.full(len(y), b0)
        for _ in range(self.sweeps):
            for k, c in enumerate(codes):
                p = _sigmoid(eta)
                h = np.bincount(c, weights=p * (1 - p), minlength=self.L[k])
                seen = h > 0
                d = np.clip((np.bincount(c, weights=y - p, minlength=self.L[k]) - u[k] / tau2[k]) / (h + 1 / tau2[k]),
                            -1, 1)               # glmm_encode와 같은 걸음 제한
                u[k] += d
                eta += d[c]
                tau2[k] = shrink_variance(u[k][seen], 1 / (h[seen] + 1 / tau2[k]))
            p = _sigmoid(eta)
            d0 = (y - p).sum() / (p * (1 - p)).sum()
            b0, eta = b0 + d0, eta + d0
        return b0, u, tau2

    def transform(self, model, rows):
        """(행, 키 수 + 1): 키별 부분 효과와 그 합(절편 포함)."""
        b0, u, _ = model
        out = np.empty((len(rows), len(u) + 1), np.float32)
        for k, c in enumerate(self.codes):
            out[:, k] = u[k][c[rows]]
        out[:, -1] = b0 + out[:, :-1].sum(1)
        return out


class NestedTE:
    def __init__(self, both, y, fold, smooth=30.0, screen=None, exp_dir=None, ids=None, method="mest", joint=None):
        """both: train 행 뒤에 test 행을 붙인 원본 피처. y, fold: train 행의 타깃과 fold 번호(0~K-1).

        screen: {base, top, ...}가 있으면 후보 키를 fold마다 골라(src/key_screen.py) 그 키의 인코딩 열 ts_*를 더 붙인다.
        고른 키가 fold마다 다르므로 fold_features가 돌려주는 열도 fold마다 다르다. ids는 train+test 행의 id.
        method: 수준별 사기율의 추정량. mest(기본)는 평활 상수 smooth를 모든 키에 쓰는 m-추정, glmm은 키마다 분산을 추정하는
        무작위 절편 로지스틱(glmm_encode). 열 이름과 fold 규칙은 같다.
        joint: {sweeps: 8}이 있으면 주효과 키 49개를 한 모형에 넣은 가산 혼합 모형의 부분 효과 열 gj_*를 더 붙인다(JointGLMM).
        """
        if (fold < 0).any():
            raise ValueError("target encoding은 대회 train 행만 받는다 (data: train).")
        if method not in ("mest", "glmm"):
            raise ValueError(f"target_enc.method는 mest, glmm 중 하나: {method}")
        self.method, self._glmm_cache, self.tau = method, {}, {}
        self.n, self.K, self.smooth = len(y), int(fold.max()) + 1, float(smooth)
        self.rows = [np.where(fold == j)[0] for j in range(self.K)]
        y = np.asarray(y, dtype=np.float64)
        self.ysum = np.array([y[r].sum() for r in self.rows])
        self.ycnt = np.array([len(r) for r in self.rows], dtype=np.float64)
        self.names, self.codes, self.S, self.N = [], [], [], []
        for name, code in te_keys(both):
            _, inv = np.unique(code, return_inverse=True)
            L = int(inv.max()) + 1
            inv = inv.astype(np.uint16 if L <= 65535 else np.int32)
            self.names.append(name)
            self.codes.append(inv)
            self.S.append(np.stack([np.bincount(inv[r], weights=y[r], minlength=L) for r in self.rows]))
            self.N.append(np.stack([np.bincount(inv[r], minlength=L) for r in self.rows]).astype(np.float64))
        self.columns = [f"te_{n}" for n in self.names] + list(TE_SUMS) + ["te_2d_max", "te_2d_mean"]
        self.y, self.fold64 = y, fold.astype(np.int64)
        self.scr, self.screen_columns = None, []
        if screen:
            from key_screen import KeyScreen

            self.scr = KeyScreen(both, ids, y, fold, screen, exp_dir)
            self.screen_columns = self.scr.columns
            print(f"  키 선별: 후보 {int((self.scr.table['n_parts'] > 0).sum())}개 · fold별 고른 키 "
                  f"{[len(s) for s in self.scr.selected]} · 합집합 {len(self.screen_columns)}", flush=True)
        self.jm, self.joint_columns, self._joint_cache = None, [], {}
        if joint:
            idx = {n: i for i, n in enumerate(self.names)}
            keys = TE_SUMS["te_nb_main"] + TE_SUMS["te_nb_digits"] + ["boolpat"]
            self.jm = JointGLMM([self.codes[idx[n]] for n in keys], [self.S[idx[n]].shape[1] for n in keys],
                                joint.get("sweeps", 8))
            self.joint_columns = [f"gj_{n}" for n in keys] + ["gj_eta"]

    def _joint(self, k, tr_rows, pos):
        """바깥 fold k용 가산 혼합 모형 열. 학습 행(fold j)은 k와 j를 뺀 3개 fold로 맞춘 모형, 검증·test 행은 k를 뺀 4개 fold 모형."""
        def model(excl):
            if excl not in self._joint_cache:
                rows = np.sort(np.concatenate([self.rows[j] for j in range(self.K) if j not in excl]))
                self._joint_cache[excl] = self.jm.fit(rows, self.y)
            return self._joint_cache[excl]

        out = [np.empty((len(tr_rows), len(self.joint_columns)), np.float32),
               self.jm.transform(model(frozenset([k])), self.rows[k]),
               self.jm.transform(model(frozenset([k])), np.arange(self.n, len(self.codes[0])))]
        for j in range(self.K):
            if j != k:
                out[0][pos[self.rows[j]]] = self.jm.transform(model(frozenset([k, j])), self.rows[j])
        return [pd.DataFrame(a, columns=self.joint_columns) for a in out]

    def _level_enc(self, m, excl):
        """키 m의 수준별 인코딩. excl: 계산에서 뺄 fold 번호들. (k, j)와 (j, k)는 같은 3개 fold라 glmm은 한 번만 맞춘다."""
        S, N = self.S[m], self.N[m]
        drop = list(excl)
        Sx, Nx = S.sum(0) - S[drop].sum(0), N.sum(0) - N[drop].sum(0)
        if self.method == "mest":
            return self._enc(Sx, Nx, self.ysum.sum() - self.ysum[drop].sum(), self.ycnt.sum() - self.ycnt[drop].sum())
        key = (m, frozenset(excl))
        if key not in self._glmm_cache:
            self._glmm_cache[key], tau2 = glmm_encode(Sx, Nx)
            self.tau.setdefault(self.names[m], []).append(float(np.sqrt(tau2)))
        return self._glmm_cache[key]

    def _screened(self, k, tr_rows, pos):
        """바깥 fold k에서 고른 키들의 인코딩. 기본 키와 같은 규칙(학습 행 3개 fold, 검증·test 행 4개 fold)이다."""
        keys = self.scr.selected[k]
        out = [np.empty((len(tr_rows), len(keys)), np.float32), np.empty((len(self.rows[k]), len(keys)), np.float32),
               np.empty((len(self.codes[0]) - self.n, len(keys)), np.float32)]
        ys, yc = self.ysum.sum() - self.ysum[k], self.ycnt.sum() - self.ycnt[k]
        for m, key in enumerate(keys):
            c = self.scr.code(key)
            L = int(np.prod([self.scr.n_levels[nm] for nm in key]))
            idx = c[:self.n] * self.K + self.fold64
            S = np.bincount(idx, weights=self.y, minlength=L * self.K).reshape(L, self.K).T
            N = np.bincount(idx, minlength=L * self.K).reshape(L, self.K).T.astype(np.float64)
            Sk, Nk = S.sum(0) - S[k], N.sum(0) - N[k]
            enc = self._enc(Sk, Nk, ys, yc)
            out[1][:, m] = enc[c[self.rows[k]]]
            out[2][:, m] = enc[c[self.n:]]
            for j in range(self.K):
                if j != k:
                    r = self.rows[j]
                    out[0][pos[r], m] = self._enc(Sk - S[j], Nk - N[j], ys - self.ysum[j], yc - self.ycnt[j])[c[r]]
        cols = ["ts_" + "__".join(key) for key in keys]
        return [pd.DataFrame(a, columns=cols) for a in out]

    def _enc(self, S, N, ysum, ycnt):
        prior = ysum / ycnt
        return ((S + prior * self.smooth) / (N + self.smooth)).astype(np.float32)

    def fold_features(self, k, keep=None):
        """바깥 fold k용 (학습 행, 검증 행, test 행) DataFrame. 학습 행 순서는 np.where(fold != k)와 같다.

        keep: 남길 열 이름 집합. None이면 전부.
        """
        tr_rows = np.sort(np.concatenate([self.rows[j] for j in range(self.K) if j != k]))
        pos = np.empty(self.n, dtype=np.int64)
        pos[tr_rows] = np.arange(len(tr_rows))
        M = len(self.names)
        out = [np.empty((len(tr_rows), M), np.float32), np.empty((len(self.rows[k]), M), np.float32),
               np.empty((len(self.codes[0]) - self.n, M), np.float32)]
        for m in range(M):
            c = self.codes[m]
            enc = self._level_enc(m, (k,))
            out[1][:, m] = enc[c[self.rows[k]]]
            out[2][:, m] = enc[c[self.n:]]
            for j in range(self.K):
                if j != k:
                    r = self.rows[j]
                    out[0][pos[r], m] = self._level_enc(m, (k, j))[c[r]]
        idx = {n: i for i, n in enumerate(self.names)}
        frames = []
        for a in out:
            lg = _logit(a.astype(np.float64))
            extra = [lg[:, [idx[n] for n in names]].sum(1) for names in TE_SUMS.values()]
            two = a[:, [idx[n] for n in TE_2D]]
            extra += [two.max(1), two.mean(1)]
            f = pd.DataFrame(np.column_stack([a] + extra).astype(np.float32), columns=self.columns)
            frames.append(f if keep is None else f[[c for c in self.columns if c in keep]])
        if self.scr is not None:
            frames = [pd.concat([f, s], axis=1) for f, s in zip(frames, self._screened(k, tr_rows, pos))]
        if self.jm is not None:
            joint = self._joint(k, tr_rows, pos)
            if keep is not None:
                joint = [g[[c for c in self.joint_columns if c in keep]] for g in joint]
            frames = [pd.concat([f, g], axis=1) for f, g in zip(frames, joint)]
        return frames
