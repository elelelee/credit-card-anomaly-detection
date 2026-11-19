"""공개 예측 묶음(우리와 같은 folds.csv로 만든 OOF·test)을 멤버 디렉토리로 가져온다. 재학습은 없다.

실행: python src/import_public.py exp/<exp_id>/config.yaml
config 키: exp_id, sources(멤버마다 name, dir(data/raw/public 아래 디렉토리), oof, test, oof_kind, test_kind, fold_check, license)
  *_kind: logodds(sigmoid로 확률) | prob(그대로) | rank(순위 비율. OOF 값 분포의 같은 분위수로 옮긴 뒤 OOF와 같은 변환)
  fold_check: 그 묶음이 함께 낸 fold 파일(`id,fold` csv 또는 train 순서 정수 .npy). 우리 folds.csv와 다르면 멈춘다
  파일 형식: .npy(1차원, 또는 2차원이면 oof_col/test_col로 열 번호), .npz(oof_key/test_key로 배열 이름. 2차원 (fold 수, 행)
  배열은 fold 평균, train_id·test_id 배열이 있으면 그 순서를 우리 순서로 맞춘다),
  .csv(oof_col/test_col로 열 이름. id 열이 있으면 train.csv·sample_submission 순서로 맞추고, 없으면 그 순서라고 본다)
점검(metrics.json `checks`): fold AUC 최댓값(0.96을 넘으면 target encoding 누출로 보고 멈춘다), OOF와 test의 분포
  차이(확률을 logit으로 바꾼 뒤 분위수 1·10·50·90·99%의 차와 KS 통계). 공개 쪽 교훈: 같은 fold, 같은 fold별 점수,
  OOF와 test의 같은 분포를 확인하지 않은 공개 예측으로는 스택의 CV가 아무 뜻이 없다(mathsonchain)
산출물: exp/<exp_id>/<name>/{oof.npy, pred.npy, metrics.json}, exp/<exp_id>/metrics.json
blend.py·ladder.py는 exp/<exp_id>/<name>을 멤버 id로 그대로 읽는다.

원본 파일은 data/raw/public/<저자>__<데이터셋>/에 받은 그대로 두고(수정 금지), SHA-256을 metrics.json에 남긴다.
blend.py의 logit 입력은 확률을 [1e-6, 1 − 1e-6]으로 자르므로, 그 자르기 뒤의 AUC도 함께 적는다.
"""
import functools
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import RAW, ROOT, load_target  # noqa: E402
from metric import competition_metric  # noqa: E402

PUBLIC = RAW / "public"
CLIP = 1e-6  # blend.py member_inputs의 logit 자르기


@functools.lru_cache(maxsize=None)
def _sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha256(p):  # 여러 멤버가 한 파일(2차원 배열·npz·csv)을 나눠 쓰므로 파일마다 한 번만 센다
    return _sha256(str(p))


def to_prob(v, kind, ref=None):
    """kind에 따라 확률로. rank는 ref(같은 멤버의 OOF 원값) 분포의 분위수로 옮긴 뒤 ref와 같은 kind로 바꾼다."""
    v = v.astype(np.float64)
    if kind == "logodds":
        return 1.0 / (1.0 + np.exp(-v))
    if kind == "prob":
        return v
    if kind == "rank":
        ref_vals, ref_kind = ref
        return to_prob(np.quantile(ref_vals, np.clip(v, 0.0, 1.0)), ref_kind)
    raise ValueError(f"kind는 logodds, prob, rank 중 하나: {kind}")


LEAK_FOLD_AUC = 0.96  # 대회 최고 단일 모델이 0.952 안팎이다. fold 하나라도 이보다 높으면 라벨이 섞인 예측으로 본다


@functools.lru_cache(maxsize=4)  # 멤버 여러 개가 한 파일을 나눠 쓰고, config에서 같은 파일의 멤버는 이어 적는다
def _read(path):
    p = Path(path)
    if p.suffix == ".npy":
        return np.load(p, allow_pickle=False)
    if p.suffix == ".npz":
        with np.load(p, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    return pd.read_csv(p)


def load_vec(d, name, key=None, col=None, part="oof"):
    """공개 파일에서 멤버 하나의 벡터를 train.csv(oof) 또는 sample_submission(test) 행 순서로 읽는다."""
    p = d / name
    if p.suffix == ".npy":
        a = _read(str(p))
        return a[:, int(col)] if a.ndim == 2 else a
    if p.suffix == ".npz":
        z = _read(str(p))
        a = z[key]
        if a.ndim == 2 and a.shape[0] < 20 and col is None:  # fold 모델별 test 예측 (fold 수, 행) → fold 평균
            a = a.mean(axis=0)
        elif a.ndim == 2:
            a = a[:, int(col)]
        id_key = "train_id" if part == "oof" else "test_id"
        if id_key in z:  # 행 id가 함께 있으면 train.csv·sample_submission 순서로 맞춘다
            ref = (pd.read_csv(RAW / "train.csv", usecols=["id"])["id"] if part == "oof"
                   else pd.read_csv(RAW / "sample_submission.csv", usecols=["id"])["id"]).to_numpy()
            a = pd.Series(a, index=z[id_key]).loc[ref].to_numpy()
        return a
    if p.suffix == ".csv":
        df = _read(str(p))
        if "id" in df.columns:
            ref = (pd.read_csv(RAW / "train.csv", usecols=["id"])["id"] if part == "oof"
                   else pd.read_csv(RAW / "sample_submission.csv", usecols=["id"])["id"])
            df = df.set_index("id").loc[ref.to_numpy()]
        return df[col].to_numpy()
    raise ValueError(f"읽을 수 없는 형식: {p}")


def dist_check(oof, pred):
    """OOF와 test 확률의 분포 차이. logit 분위수 차와 2표본 KS 통계(표본 20만)."""
    from scipy.stats import ks_2samp

    lo = np.log(np.clip(oof, CLIP, 1 - CLIP) / (1 - np.clip(oof, CLIP, 1 - CLIP)))
    lt = np.log(np.clip(pred, CLIP, 1 - CLIP) / (1 - np.clip(pred, CLIP, 1 - CLIP)))
    qs = [1, 10, 50, 90, 99]
    rng = np.random.default_rng(0)
    ks = ks_2samp(rng.choice(lo, 200_000, replace=False), rng.choice(lt, 200_000, replace=False)).statistic
    return {"logit_q_diff": dict(zip([f"q{q}" for q in qs], np.round(np.percentile(lt, qs) - np.percentile(lo, qs), 3).tolist())),
            "ks": round(float(ks), 4)}


def check_folds(path, fold):
    a = (pd.read_csv(path)["fold"].to_numpy() if path.suffix == ".csv"
         else np.load(path, allow_pickle=False))
    if path.suffix == ".csv":  # id 순서를 train.csv에 맞춘다
        ids = pd.read_csv(RAW / "train.csv", usecols=["id"])["id"].to_numpy()
        a = pd.read_csv(path).set_index("id").loc[ids, "fold"].to_numpy()
    if not np.array_equal(a.astype(np.int64), fold.astype(np.int64)):
        raise ValueError(f"fold가 우리 folds.csv와 다르다: {path}")


def main(config_path):
    config_path = Path(config_path).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    exp_dir, exp_id = config_path.parent, cfg["exp_id"]
    assert exp_dir.name == exp_id
    y, fold = load_target()
    n_test = len(pd.read_csv(RAW / "sample_submission.csv", usecols=["id"]))

    out = []
    for s in cfg["sources"]:
        d = PUBLIC / s["dir"]
        if s.get("fold_check"):
            check_folds(d / s["fold_check"], fold)
        o_raw = load_vec(d, s["oof"], s.get("oof_key"), s.get("oof_col"), "oof").astype(np.float64)
        t_raw = load_vec(d, s["test"], s.get("test_key"), s.get("test_col"), "test").astype(np.float64)
        assert o_raw.shape == (len(y),) and t_raw.shape == (n_test,), (s["name"], o_raw.shape, t_raw.shape)
        assert np.isfinite(o_raw).all() and np.isfinite(t_raw).all(), s["name"]
        oof = to_prob(o_raw, s["oof_kind"])
        pred = to_prob(t_raw, s["test_kind"], ref=(o_raw.astype(np.float64), s["oof_kind"]))
        o32, p32 = oof.astype(np.float32), pred.astype(np.float32)

        fa = [competition_metric(y[fold == k], o32[fold == k]) for k in range(int(fold.max()) + 1)]
        if max(fa) > LEAK_FOLD_AUC:
            raise ValueError(f"{s['name']}: fold AUC {max(fa):.4f} > {LEAK_FOLD_AUC} — 라벨이 섞인 OOF로 본다")
        where = {k: s[k] for k in ("oof_key", "oof_col", "test_key", "test_col") if k in s}
        m = dict(
            exp_id=f"{exp_id}/{s['name']}",
            source=f"{s['dir']}/{s['oof']} · {s['test']}" + (f" {where}" if where else ""),
            license=s.get("license"),
            note=s.get("note"),
            checks=dist_check(o32.astype(np.float64), p32.astype(np.float64)),
            sha256={s["oof"]: sha256(d / s["oof"]), s["test"]: sha256(d / s["test"])},
            conversion={"oof": s["oof_kind"], "test": s["test_kind"]},
            oof_auc=round(competition_metric(y, o32), 5),
            fold_auc=[round(a, 5) for a in fa],
            fold_std=round(float(np.std(fa)), 5),
            oof_auc_raw=round(competition_metric(y, o_raw), 6),
            oof_auc_clipped=round(competition_metric(y, np.clip(o32, CLIP, 1 - CLIP)), 6),
            rows_below_clip={"oof": int((o32 < CLIP).sum()), "test": int((p32 < CLIP).sum())},
        )
        md = exp_dir / s["name"]
        md.mkdir(exist_ok=True)
        np.save(md / "oof.npy", o32)
        np.save(md / "pred.npy", p32)
        (md / "metrics.json").write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{s['name']}: OOF AUC {m['oof_auc']:.5f} (원값 {m['oof_auc_raw']:.6f}, 자르기 뒤 {m['oof_auc_clipped']:.6f}) "
              f"folds {m['fold_auc']} · 1e-6 아래 OOF {m['rows_below_clip']['oof']}행, test {m['rows_below_clip']['test']}행")
        out.append(m)
    (exp_dir / "metrics.json").write_text(json.dumps({"exp_id": exp_id, "members": out}, indent=2, ensure_ascii=False),
                                          encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
