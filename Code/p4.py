from __future__ import annotations

import json
import numpy as np
import pandas as pd

import config as C
import data_io as io
import optlib as O
import forecast as F
import p2, p3

LAMREF = 0.55


def tune_lambda(price_mat, load, pv, dow, lams, win):
    out = []
    for lam in lams:
        r = p2.run_year(price_mat, load, pv, dow, mode="stochastic", lam=lam)
        s = p2.summarize(r, price_mat, f"lam={lam}", win=win)
        out.append(s)
        print(f"    lam={lam:5.2f}  折算后 {s['adj']:12.0f}  原始 {s['total']:12.0f}"
              f"  紧急 {s['emg_kwh']:9.0f} kWh  末SOC {s['S_end']:7.0f}")
    return out


def main():
    d = io.load_all()
    load = d["load"] * C.DT; pv = d["pv"] * C.DT; fc = d["fc"]
    dates = pd.DatetimeIndex(d["dates"]); dow = dates.dayofweek.to_numpy()
    pv_mat = d["price_v"]
    fix_mat = np.tile(d["price1"], (365, 1))
    win = dates >= C.REPORT_START

    print("=" * 88)
    print("问题4  波动电价")
    print("=" * 88)
    print(f"  固定电价 (附件1)  {fix_mat.min():.4f} ~ {fix_mat.max():.4f}  峰谷比 {fix_mat.max()/fix_mat.min():6.1f}")
    print(f"  波动电价 (附件4)  {pv_mat.min():.4f} ~ {pv_mat.max():.4f}  峰谷比 {pv_mat.max()/pv_mat.min():6.1f}")
    print(f"  日内峰谷比 中位数 {np.median(pv_mat.max(1)/np.maximum(pv_mat.min(1),1e-6)):.1f}")

    print("\n[1] 波动电价下 lambda 重标定 (问题2 口径)")
    grid = tune_lambda(pv_mat, load, pv, dow, [0.20, 0.35, 0.50, 0.65], win)
    lam4 = float(min(grid, key=lambda s: s["adj"])["tag"].split("=")[1])
    print(f"    -> 选定 lambda = {lam4}")

    print("\n[2] 问题2 口径（两阶段随机规划）")
    rows2 = []
    for mode, nm in (("naive", "朴素"), ("point", "点预测+确定性"),
                     ("stochastic", "两阶段随机规划")):
        r = p2.run_year(pv_mat, load, pv, dow, mode=mode, lam=lam4)
        s = p2.summarize(r, pv_mat, nm, win=win); rows2.append(s)
        if mode == "stochastic":
            keep2 = r
        print(f"    {nm:<16} 总费用 {s['total']:12.0f}  紧急费 {s['emg_fee']:10.0f}"
              f"  紧急 {s['emg_kwh']:8.0f} kWh /{s['emg_days']:4d} 天")

    s = p2.lower_bound(pv_mat, load, pv, win); rows2.append(s)
    print(f"    {s['tag']:<16} 总费用 {s['total']:12.0f}")

    print("\n[3] 问题3 口径（滚动调整）")
    RL, RP = p3.build_residuals(load, pv, fc, dow)
    rows3 = []
    for eu, nm in (((), "仅 0:00 计划"), ((6,), "仅 6:00 调整"),
                   ((6, 12), "6:00+12:00"), ((6, 12, 18), "全部调整")):
        r = p3.run_year(pv_mat, load, pv, fc, dow, RL, RP, epochs_used=eu, lam=lam4)
        s = p3.summarize(r, pv_mat, nm, win=win); rows3.append(s)
        if eu == (6, 12, 18):
            keep3 = r
        print(f"    {nm:<16} 总费用 {s['total']:12.0f}  违约 {s['default_fee']:9.0f}"
              f"  超额 {s['excess_fee']:9.0f}  紧急 {s['emg_fee']:9.0f}")
    b = rows3[0]["total"]
    print(f"\n    引入调整的总收益 {b-rows3[-1]['total']:10.0f} 元 ({(b-rows3[-1]['total'])/b*100:.2f}%)")

    print("\n[4] 固定电价与波动电价的费用差异分解（比较期）")
    net = (load - pv)[win]
    decomp = {}
    for key, P in (("fixed", fix_mat), ("volatile", pv_mat)):
        Pw = P[win]
        decomp[key] = dict(base=float((Pw * np.maximum(net, 0.0)).sum()),
                           lb=p2.lower_bound(P, load, pv, win)["total"],
                           corr=float(np.corrcoef(Pw.ravel(), net.ravel())[0, 1]),
                           spread=float((Pw.max(1) - Pw.min(1)).mean()),
                           mean=float(Pw.mean()), std=float(Pw.std()))
        print(f"    {key:<9} 无储能基准 {decomp[key]['base']:12.0f}  下界 {decomp[key]['lb']:12.0f}"
              f"  corr(p,净负载) {decomp[key]['corr']:.3f}  日内峰谷差均值 {decomp[key]['spread']:.3f}")
    db = decomp["volatile"]["base"] - decomp["fixed"]["base"]
    dl = decomp["volatile"]["lb"] - decomp["fixed"]["lb"]
    decomp["diff"] = dict(base=db, lb=dl, storage=dl - db)
    print(f"    基准差 {db:+.0f}   下界差 {dl:+.0f}   储能多回收 {dl - db:+.0f}")

    m = dates >= C.REPORT_START; idx = np.flatnonzero(m)
    p_a = io.write_result_multi("result4-2.xlsx", dates[m], keep2["plan"][idx],
                                keep2["ch"][idx], keep2["dis"][idx], keep2["soc0"][idx],
                                keep2["soc24"][idx], keep2["emg"][idx], pv_mat[idx])
    p_b = io.write_result_multi("result4-3.xlsx", dates[m], keep3["plan"][idx],
                                keep3["ch"][idx], keep3["dis"][idx], keep3["soc0"][idx],
                                keep3["soc24"][idx], keep3["emg"][idx], pv_mat[idx],
                                adjust=keep3["adj"][idx])
    print(f"\n已写出 {p_a}\n已写出 {p_b}")

    np.savez(C.CACHE / "p4.npz", lam=lam4,
             **{f"q2_{k}": keep2[k] for k in ("plan", "ch", "dis", "emg", "soc0", "soc24", "cost")},
             **{f"q3_{k}": keep3[k] for k in ("plan", "adj", "ch", "dis", "emg", "soc0", "soc24", "cost")})
    with open(C.CACHE / "p4_summary.json", "w", encoding="utf-8") as f:
        json.dump({"lam": lam4, "lambda_grid": grid, "q2": rows2, "q3": rows3, "decomp": decomp},
                  f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
