from __future__ import annotations

import numpy as np
import pandas as pd

import config as C

LOAD_W, LOAD_HL = 3, 1.0
PV_W, PV_HL = 5, 3.0
WARMUP = 35


def _ew(idx, hl):
    w = np.exp(-np.arange(len(idx)) / hl)
    return w / w.sum()


def predict_load(load: np.ndarray, k: int, dow: np.ndarray,
                 W: int = LOAD_W, hl: float = LOAD_HL) -> np.ndarray:
    idx = [j for j in range(k - 1, -1, -1) if dow[j] == dow[k]][:W]
    if not idx:
        return load[:k].mean(0) if k else np.zeros(C.T)
    return (load[idx] * _ew(idx, hl)[:, None]).sum(0)


def predict_pv(pv: np.ndarray, k: int,
               W: int = PV_W, hl: float = PV_HL) -> np.ndarray:
    idx = np.arange(max(0, k - W), k)[::-1]
    if len(idx) == 0:
        return np.zeros(C.T)
    return (pv[idx] * _ew(idx, hl)[:, None]).sum(0)


def residual_pool(load, pv, dow, k, pool=40, same_dow_for_load=True):
    RL, RP = [], []
    js = range(max(WARMUP, k - pool), k)
    for j in js:
        RL.append(load[j] - predict_load(load, j, dow))
        RP.append(pv[j] - predict_pv(pv, j))
    if not RL:
        return np.zeros((1, C.T)), np.zeros((1, C.T))
    RL, RP = np.array(RL), np.array(RP)
    if same_dow_for_load:
        m = np.array([dow[j] == dow[k] for j in js])
        if m.sum() >= 3:
            RL = RL[m]
    return RL, RP


def make_scenarios(load, pv, dow, k, n_scen=20, rng=None, pool=40):
    rng = rng or np.random.default_rng(12345 + k)
    ml, mp = predict_load(load, k, dow), predict_pv(pv, k)
    RL, RP = residual_pool(load, pv, dow, k, pool=pool)

    ls = np.empty((n_scen, C.T)); ps = np.empty((n_scen, C.T))
    ls[0], ps[0] = ml, mp
    for n in range(1, n_scen):
        ls[n] = ml + RL[rng.integers(len(RL))]
        ps[n] = mp + RP[rng.integers(len(RP))]
    np.maximum(ls, 0.0, out=ls)
    np.maximum(ps, 0.0, out=ps)
    return ls, ps


def official_forecast(fc, k, issue_hour, pv_hist=None, day_idx=None):
    import data_io as io
    h = C.FORECAST_HOURS.index(issue_hour)
    slots = io.forecast_to_slots(fc[k, h], issue_hour)
    return slots * C.DT


def validate_predictors(load, pv, dow, split=200):
    out = {}
    for name, arr, cand, fn in (
        ("load", load, [(W, hl) for W in (3, 4, 6, 8, 12) for hl in (1.0, 2.0, 3.0, 1e9)], predict_load),
        ("pv", pv, [(W, hl) for W in (3, 5, 7, 10, 14) for hl in (1.0, 2.0, 3.0, 1e9)], predict_pv),
    ):
        best, bp = None, None
        for (W, hl) in cand:
            e = [arr[k] - (fn(arr, k, dow, W, hl) if name == "load" else fn(arr, k, W, hl))
                 for k in range(WARMUP, split)]
            m = np.abs(np.array(e).sum(1)).mean()
            if best is None or m < best:
                best, bp = m, (W, hl)
        e = [arr[k] - (fn(arr, k, dow, *bp) if name == "load" else fn(arr, k, *bp))
             for k in range(split, 365)]
        e = np.array(e)
        out[name] = dict(param=bp, train_MAE=best,
                         test_MAE=float(np.abs(e.sum(1)).mean()),
                         test_slotMAE=float(np.abs(e).mean()))
    return out


if __name__ == "__main__":
    import data_io as io
    d = io.load_all()
    load = d["load"] * C.DT; pv = d["pv"] * C.DT
    dow = pd.DatetimeIndex(d["dates"]).dayofweek.to_numpy()

    print("=== 预测器分割验证 (训练 35-199, 测试 200-364) ===")
    for k, v in validate_predictors(load, pv, dow).items():
        print(f"  {k:5s} 选参 W={v['param'][0]} hl={v['param'][1]}"
              f"  训练日MAE {v['train_MAE']:.0f}  测试日MAE {v['test_MAE']:.0f}"
              f"  测试时段MAE {v['test_slotMAE']:.1f}")

    print("\n=== 情景生成示例 (第 200 天) ===")
    ls, ps = make_scenarios(load, pv, dow, 200, n_scen=20)
    net = ls - ps
    print(f"  情景日净负载 (kWh): min {net.sum(1).min():.0f}  中位 {np.median(net.sum(1)):.0f}"
          f"  max {net.sum(1).max():.0f}")
    print(f"  实际日净负载       {(load[200]-pv[200]).sum():.0f}")
    print(f"  点预测日净负载     {net.sum(1)[0]:.0f}")
