from __future__ import annotations

import json
import numpy as np
import pandas as pd

import config as C
import data_io as io
import optlib as O

EPS = 1e-3


def shape_stats(price1: np.ndarray, price_v: np.ndarray, win: np.ndarray) -> dict:
    alpha = price_v.sum(1) / price1.sum()
    resid = price_v - alpha[:, None] * price1[None, :]
    corr = np.array([np.corrcoef(price_v[k], price1)[0, 1] for k in range(len(price_v))])
    ss_res = (resid ** 2).sum(1)
    ss_tot = ((price_v - price_v.mean(1, keepdims=True)) ** 2).sum(1)
    r2 = 1.0 - ss_res / ss_tot
    assert np.abs(resid.mean(1)).max() < 1e-9, "均值缩放的残差逐日均值应恒为零"

    def q(a):
        return dict(min=float(a.min()), p10=float(np.percentile(a, 10)),
                    med=float(np.median(a)), p90=float(np.percentile(a, 90)),
                    max=float(a.max()))
    return dict(alpha=q(alpha[win]), corr=q(corr[win]), r2=q(r2[win]),
                n_days=int(win.sum()))


def saturation(price_mat, load, pv, win, ref=None) -> dict:
    r = O.solve_clairvoyant(price_mat[win], load[win], pv[win])
    if ref is not None:
        assert abs(r["cost"] - ref) < 1e-4, f"下界 {r['cost']} != 缓存值 {ref}"
    S = r["S"][1:]
    c, d = r["c"].ravel(), r["d"].ravel()
    n = c.size
    hi = int((S > C.E_HI - EPS).sum()); lo = int((S < C.E_LO + EPS).sum())
    pc = int((c > C.E_STEP_MAX - EPS).sum()); pd_ = int((d > C.E_STEP_MAX - EPS).sum())
    return dict(cost=r["cost"], n_slot=n,
                soc_hi=hi, soc_lo=lo, soc_bind=(hi + lo) / n,
                pwr_bind=(pc + pd_) / n, charge=float(c.sum()), discharge=float(d.sum()),
                spread=float((price_mat[win].max(1) - price_mat[win].min(1)).mean()))


def relaxation(price_f, price_v, load, pv, win) -> dict:
    net = (load - pv)[win]
    base = {k: float((P[win] * np.maximum(net, 0.0)).sum())
            for k, P in (("fixed", price_f), ("volatile", price_v))}
    cap, em = C.E_HI - C.E_LO, C.E_STEP_MAX
    configs = {}
    for name, hi, step in (("基准", C.E_HI, em), ("容量×0.5", C.E_LO + cap / 2, em),
                           ("容量×2", C.E_LO + 2 * cap, em), ("功率×2", C.E_HI, 2 * em),
                           ("容量与功率×2", C.E_LO + 2 * cap, 2 * em)):
        r = {k: O.solve_clairvoyant(P[win], load[win], pv[win], e_hi=hi, e_step=step)
             for k, P in (("fixed", price_f), ("volatile", price_v))}
        sav = {k: base[k] - r[k]["cost"] for k in r}
        configs[name] = dict(saving_fixed=sav["fixed"], saving_volatile=sav["volatile"],
                             extra=sav["volatile"] - sav["fixed"],
                             throughput_growth=float(r["volatile"]["d"].sum() / r["fixed"]["d"].sum() - 1))
    return dict(configs=configs, base_gap=base["volatile"] - base["fixed"])


def main():
    d = io.load_all()
    load = d["load"] * C.DT; pv = d["pv"] * C.DT
    dates = pd.DatetimeIndex(d["dates"]); win = np.asarray(dates >= C.REPORT_START)
    price1, price_v = d["price1"], d["price_v"]
    fix_mat = np.tile(price1, (365, 1))

    print("=" * 88); print("问题四  派生统计"); print("=" * 88)

    print("\n[1] 波动电价的日内形态（比较期）")
    sh = shape_stats(price1, price_v, win)
    for k, name in (("alpha", "日水平 alpha"), ("corr", "日内相关系数"), ("r2", "缩放模型 R^2")):
        v = sh[k]
        print(f"    {name:<14} 中位 {v['med']:.4f}   10% {v['p10']:.4f}   最小 {v['min']:.4f}")

    print("\n[2] 完全信息下界中的储能约束触界统计（比较期）")
    ref = {"fixed": 12226042.070520323, "volatile": 12779221.237107879}
    sat = {}
    for key, P in (("fixed", fix_mat), ("volatile", price_v)):
        sat[key] = saturation(P, load, pv, win, ref[key])
        s = sat[key]
        print(f"    {key:<9} 下界 {s['cost']:12.2f}  SOC 触界 {s['soc_bind']*100:5.1f}%"
              f"  功率触界 {s['pwr_bind']*100:5.1f}%  放电量 {s['discharge']:10.0f} kWh"
              f"  峰谷差 {s['spread']:.4f}")
    f, v = sat["fixed"], sat["volatile"]
    dsp = v["spread"] / f["spread"] - 1
    dth = v["discharge"] / f["discharge"] - 1
    print(f"\n    峰谷差 {dsp*100:+.2f}%  但放电吞吐量仅 {dth*100:+.2f}%（传导率 {dth/dsp*100:.0f}%）")

    print("\n[3] 放宽储能参数后，波动电价相对固定电价多回收的部分（完全信息下界，比较期）")
    rel = relaxation(fix_mat, price_v, load, pv, win)
    for name, c in rel["configs"].items():
        print(f"    {name:<10} 多回收 {c['extra']:10.0f} 元   吞吐量增幅 {c['throughput_growth']*100:6.2f}%")
    print(f"    无储能基准费用增量 {rel['base_gap']:.0f} 元")
    assert abs(rel["configs"]["基准"]["extra"]
               - (sat["fixed"]["cost"] - sat["volatile"]["cost"] + rel["base_gap"])) < 1e-3
    assert max(c["extra"] for c in rel["configs"].values()) < rel["base_gap"]

    out = dict(shape=sh, saturation=sat,
               spread_growth=dsp, throughput_growth=dth, passthrough=dth / dsp,
               relaxation=rel)
    (C.CACHE / "p4_stats.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n  -> {C.CACHE / 'p4_stats.json'}")


if __name__ == "__main__":
    main()
