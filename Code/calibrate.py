from __future__ import annotations

import json

import numpy as np
import pandas as pd

import config as C
import data_io as io
import forecast as F
import p3


def calibrate():
    d = io.load_all()
    load = d["load"] * C.DT; pv = d["pv"] * C.DT; fc = d["fc"]
    dow = pd.DatetimeIndex(d["dates"]).dayofweek.to_numpy()
    days = range(F.WARMUP, 365)
    ws = np.round(np.arange(0, 1.0001, 0.1), 1)

    alpha = {}
    for hi, (h, t0) in enumerate(p3.EPOCHS):
        O, G, A = [], [], []
        for k in days:
            o = io.forecast_to_slots(fc[k, hi], h) * C.DT
            g = F.predict_pv(pv, k)
            m = ~np.isnan(o); m[:t0] = False
            O.append(o[m]); G.append(g[m]); A.append(pv[k][m])
        O, G, A = map(np.concatenate, (O, G, A))
        mae = np.array([np.abs(w * O + (1 - w) * G - A).mean() for w in ws])
        alpha[h] = dict(w=float(ws[mae.argmin()]), mae=float(mae.min()),
                        mae_official=float(mae[-1]), mae_hist=float(mae[0]))

    beta = {}
    for h, t0 in p3.EPOCHS[1:]:
        X, Y = [], []
        for k in days:
            base = F.predict_load(load, k, dow)
            X.append((load[k][:t0] - base[:t0]).sum()); Y.append((load[k][t0:] - base[t0:]).sum())
        X, Y = np.array(X), np.array(Y)
        b = float(X @ Y / (X @ X))
        beta[h] = dict(beta=b, r2=float(1 - ((Y - b * X) ** 2).sum() / ((Y - Y.mean()) ** 2).sum()),
                       mae_before=float(np.abs(Y).mean()), mae_after=float(np.abs(Y - b * X).mean()))
    return alpha, beta


def main():
    alpha, beta = calibrate()
    print("光伏融合权重 alpha（第 35–364 天，按 MAE 最小选取）")
    for h, a in alpha.items():
        print(f"  {h:>2}:00  alpha={a['w']:.1f}  融合 MAE {a['mae']:6.2f}  | 官方 {a['mae_official']:6.2f}  外推 {a['mae_hist']:6.2f}")
    print("日内负载更新系数 beta（无截距回归）")
    for h, b in beta.items():
        print(f"  {h:>2}:00  beta={b['beta']:.3f}  R^2={b['r2']:.3f}  剩余偏差 MAE {b['mae_before']:.0f} -> {b['mae_after']:.0f} kWh")
    bad = [h for h in alpha if alpha[h]["w"] != p3.BLEND[h]] + \
          [h for h in beta if round(beta[h]["beta"], 3) != p3.BETA[h]]
    assert not bad, f"标定结果与 p3.py 常数不一致：{bad}"
    with open(C.CACHE / "calibration.json", "w", encoding="utf-8") as f:
        json.dump({"alpha": alpha, "beta": beta}, f, ensure_ascii=False, indent=2)
    print("与 p3.py 中的 BLEND、BETA 完全一致；已写出 data_cache/calibration.json")


if __name__ == "__main__":
    main()
