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


class NestedTE:
    def __init__(self, both, y, fold, smooth=30.0, screen=None, exp_dir=None, ids=None):
        """both: train 행 뒤에 test 행을 붙인 원본 피처. y, fold: train 행의 타깃과 fold 번호(0~K-1).

        screen: {base, top, ...}가 있으면 후보 키를 fold마다 골라(src/key_screen.py) 그 키의 인코딩 열 ts_*를 더 붙인다.
        고른 키가 fold마다 다르므로 fold_features가 돌려주는 열도 fold마다 다르다. ids는 train+test 행의 id.
        """
        if (fold < 0).any():
            raise ValueError("target encoding은 대회 train 행만 받는다 (data: train).")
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
            c, S, N = self.codes[m], self.S[m], self.N[m]
            Sk, Nk = S.sum(0) - S[k], N.sum(0) - N[k]
            ys, yc = self.ysum.sum() - self.ysum[k], self.ycnt.sum() - self.ycnt[k]
            enc = self._enc(Sk, Nk, ys, yc)
            out[1][:, m] = enc[c[self.rows[k]]]
            out[2][:, m] = enc[c[self.n:]]
            for j in range(self.K):
                if j != k:
                    r = self.rows[j]
                    out[0][pos[r], m] = self._enc(Sk - S[j], Nk - N[j], ys - self.ysum[j], yc - self.ycnt[j])[c[r]]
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
        return frames
