from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import config as C
import data_io as io
import p2

BASE = dict(lam=p2.LAM, margin=p2.MARGIN, kappa=p2.KAPPA, n_scen=p2.NSCEN)
GRID = {
    "lam":    [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65],
    "margin": [200.0, 400.0, 600.0, 800.0, 1000.0],
    "kappa":  [5.0, 7.5, 10.0, 12.5, 15.0],
    "n_scen": [10, 15, 20, 25, 30],
}
NAME = {"lam": "期末储电价值 lambda", "margin": "SOC 缓冲 b (kWh)", "kappa": "紧急惩罚倍率 kappa",
        "n_scen": "情景数 N"}


def run_one(params, ndays=None):
    d = io.load_all()
    load = d["load"] * C.DT; pv = d["pv"] * C.DT
    dates = pd.DatetimeIndex(d["dates"]); dow = dates.dayofweek.to_numpy()
    price = np.tile(d["price1"], (365, 1))
    if ndays:
        load, pv, dow, price, dates = load[:ndays], pv[:ndays], dow[:ndays], price[:ndays], dates[:ndays]
    win = dates >= C.REPORT_START
    r = p2.run_year(price, load, pv, dow, mode="stochastic", **params)
    s = p2.summarize(r, price, win=win)
    return dict(params=params, total=s["total"], adj=s["adj"], emg_kwh=s["emg_kwh"],
                emg_days=s["emg_days"], S_start=s["S_start"], S_end=s["S_end"])


def configs():
    seen, out = set(), []
    for key, vals in GRID.items():
        for v in vals:
            cfg = dict(BASE); cfg[key] = v
            t = tuple(sorted(cfg.items()))
            if t not in seen:
                seen.add(t); out.append(cfg)
    return out


def main():
    if "--smoke" in sys.argv:
        t = time.time(); r = run_one(BASE, ndays=40)
        print(f"冒烟测试通过：前 40 天、基准参数，比较期费用 {r['total']:.0f} 元（{time.time()-t:.1f}s）")
        return

    cfgs = configs()
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=7) as ex:
        res = list(ex.map(run_one, cfgs))
    elapsed = time.time() - t0

    base = next(r for r in res if r["params"] == BASE)
    ref = json.load(open(C.CACHE / "p2_summary.json", encoding="utf-8"))["compare"]
    ref_total = [x for x in ref if x["tag"].startswith("两阶段")][0]["total"]
    assert abs(base["total"] - ref_total) < 1e-6, f"基准未复现表 8：{base['total']} vs {ref_total}"

    print("=" * 84)
    print(f"问题二参数灵敏度（比较期，{len(cfgs)} 组，7 进程，用时 {elapsed/60:.1f} 分钟）")
    print(f"基准 {BASE}：比较期费用 {base['total']:.0f} 元（= 表 8），折算后 {base['adj']:.0f} 元")
    print("=" * 84)
    table = {}
    for key, vals in GRID.items():
        rows = []
        print(f"\n{NAME[key]}")
        print(f"  {'取值':>8} {'折算后费用':>14} {'相对基准':>9} {'原始费用':>14} {'紧急电量kWh':>12} {'紧急天数':>8}")
        for v in vals:
            cfg = dict(BASE); cfg[key] = v
            r = next(x for x in res if x["params"] == cfg)
            dp = (r["adj"] - base["adj"]) / base["adj"] * 100
            rows.append(dict(value=v, adj=r["adj"], total=r["total"], d_pct=dp,
                             emg_kwh=r["emg_kwh"], emg_days=r["emg_days"]))
            mark = "  <- 基准" if v == BASE[key] else ""
            print(f"  {v:>8} {r['adj']:>14,.0f} {dp:>+8.3f}% {r['total']:>14,.0f} "
                  f"{r['emg_kwh']:>12,.0f} {r['emg_days']:>8}{mark}")
        table[key] = rows

    out = dict(base=BASE, base_total=base["total"], base_adj=base["adj"], grid=GRID,
               table=table, runs=res, elapsed_s=elapsed)
    with open(C.CACHE / "sensitivity.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n已写出 {C.CACHE / 'sensitivity.json'}")


if __name__ == "__main__":
    main()
