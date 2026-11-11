"""여러 실험의 oof.npy/pred.npy를 결합한다. 재학습은 하지 않는다.

실행: uv run python src/blend.py exp/<exp_id>/config.yaml
config 키: exp_id, pipeline, members(결합할 exp_id 목록)
산출물: exp/<exp_id>/{oof.npy, pred.npy, metrics.json}, sub/<exp_id>.csv

모든 멤버가 같은 folds.csv로 학습됐다는 전제다. 그래서 oof.npy의 행 i는 모든 멤버에서 같은 거래다.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import ROOT, load_target, load_test_ids  # noqa: E402
from metric import competition_metric  # noqa: E402


def combine(oofs, preds, y):
    """멤버 예측을 하나로 합친다.

    oofs:  (n_members, n_train) 각 멤버의 OOF 예측 확률 (folds.csv id 순서)
    preds: (n_members, n_test)  각 멤버의 test 예측 확률 (fold 모델 평균)
    y:     (n_train,) 정답. 가중치를 OOF에서 정할 때만 쓴다

    반환: (blend_oof (n_train,), blend_pred (n_test,), info dict)
    info에는 쓴 방법과 가중치를 남긴다. metrics.json에 그대로 기록된다.
    """
    # 동일 가중 rank 평균. 멤버마다 확률 범위(보정 상태)가 달라도 순서만 같은 비중으로 섞인다.
    # 순위를 길이로 나눠 0~1로 맞추고, test는 test 안에서 따로 순위를 매긴다 (AUC는 순서만 본다).
    # y는 쓰지 않는다 — 가중치를 OOF에서 고르지 않으므로 OOF AUC가 부풀려지지 않는다.
    def to_rank(a):
        return np.stack([rankdata(row) / len(row) for row in a])

    weights = np.full(len(oofs), 1.0 / len(oofs))
    blend_oof = weights @ to_rank(oofs)
    blend_pred = weights @ to_rank(preds)
    return blend_oof, blend_pred, {"method": "rank_mean", "weights": weights.round(4).tolist()}


def main(config_path):
    config_path = Path(config_path).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    exp_dir, exp_id, members = config_path.parent, cfg["exp_id"], cfg["members"]
    assert exp_dir.name == exp_id

    y, fold = load_target()
    oofs = np.stack([np.load(ROOT / "exp" / m / "oof.npy").astype(np.float64) for m in members])
    preds = np.stack([np.load(ROOT / "exp" / m / "pred.npy").astype(np.float64) for m in members])

    print("멤버별 OOF AUC")
    for m, o in zip(members, oofs):
        print(f"  {m}: {competition_metric(y, o):.5f}")
    print("OOF 예측 Spearman 상관 (1에 가까우면 사실상 같은 모델)")
    corr = spearmanr(oofs, axis=1).statistic
    corr = np.atleast_2d(corr)
    print(pd.DataFrame(corr, index=members, columns=members).round(4).to_string())

    blend_oof, blend_pred, info = combine(oofs, preds, y)
    n_folds = int(fold.max()) + 1
    fold_auc = [competition_metric(y[fold == k], blend_oof[fold == k]) for k in range(n_folds)]
    metrics = dict(
        exp_id=exp_id,
        members=members,
        oof_auc=round(competition_metric(y, blend_oof), 5),
        fold_auc=[round(a, 5) for a in fold_auc],
        fold_std=round(float(np.std(fold_auc)), 5),
        member_oof_auc={m: round(competition_metric(y, o), 5) for m, o in zip(members, oofs)},
        spearman=np.round(corr, 4).tolist(),
        combine=info,
    )
    np.save(exp_dir / "oof.npy", blend_oof.astype(np.float32))
    np.save(exp_dir / "pred.npy", blend_pred.astype(np.float32))
    (ROOT / "sub").mkdir(exist_ok=True)
    pd.DataFrame({"id": load_test_ids(), "is_fraud": blend_pred}).to_csv(ROOT / "sub" / f"{exp_id}.csv", index=False)
    (exp_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1])
