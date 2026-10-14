from __future__ import annotations

import json
import numpy as np
import pandas as pd

import config as C
import data_io as io
import forecast as F
import p2

REF_WHOLEDAY = 14158952.349429635


def make_scenarios_slotwise(load, pv, dow, k, n_scen=20, rng=None, pool=40):
    rng = rng or np.random.default_rng(12345 + k)
    ml, mp = F.predict_load(load, k, dow), F.predict_pv(pv, k)
    RL, RP = F.residual_pool(load, pv, dow, k, pool=pool)
    ls = np.empty((n_scen, C.T)); ps = np.empty((n_scen, C.T))
    ls[0], ps[0] = ml, mp
    for n in range(1, n_scen):
        jl = rng.integers(len(RL), size=C.T)
        jp = rng.integers(len(RP), size=C.T)
        ls[n] = ml + RL[jl, np.arange(C.T)]
        ps[n] = mp + RP[jp, np.arange(C.T)]
    np.maximum(ls, 0.0, out=ls)
    np.maximum(ps, 0.0, out=ps)
    return ls, ps


def main():
    d = io.load_all()
    load = d["load"] * C.DT; pv = d["pv"] * C.DT
    dates = pd.DatetimeIndex(d["dates"]); dow = dates.dayofweek.to_numpy()
    price = np.tile(d["price1"], (365, 1))
    win = np.asarray(dates >= C.REPORT_START)

    out = {}
    orig = F.make_scenarios
    for tag, gen in (("整日残差重采样", orig), ("逐时段独立抽样", make_scenarios_slotwise)):
        F.make_scenarios = gen
        p2.F.make_scenarios = gen
        r = p2.run_year(price, load, pv, dow, mode="stochastic")
        s = p2.summarize(r, price, tag, win=win)
        out[tag] = s
        print(f"  {tag:>8}  总费用 {s['total']:12.2f}  紧急 {s['emg_kwh']:9.0f} kWh"
              f"  紧急天数 {s['emg_days']:3d}")
    F.make_scenarios = orig; p2.F.make_scenarios = orig

    a = out["整日残差重采样"]["total"]; b = out["逐时段独立抽样"]["total"]
    assert abs(a - REF_WHOLEDAY) < 1e-4, f"整日口径未复现缓存值：{a} vs {REF_WHOLEDAY}"
    print(f"\n  差额 {b - a:+.2f} 元（{(b - a) / a * 100:+.3f}%），"
          f"{'整日重采样更优' if b > a else '逐时段独立抽样更优'}")
    out["diff"] = b - a
    out["rel"] = (b - a) / a
    (C.CACHE / "scen_ablation.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
