from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import config as C
import data_io as io
import p3

VARIANTS = [
    ("A 不调整", dict(epochs_used=())),
    ("B 仅重优化", dict(use_pv_update=False, use_load_update=False)),
    ("C 重优化+官方光伏预报", dict(use_pv_update=True, use_load_update=False)),
    ("D 重优化+负荷观测更新", dict(use_pv_update=False, use_load_update=True)),
    ("E 全部（本文策略）", dict()),
]


def run_one(spec):
    tag, kw = spec
    d = io.load_all()
    load = d["load"] * C.DT; pv = d["pv"] * C.DT; fc = d["fc"]
    dates = pd.DatetimeIndex(d["dates"]); dow = dates.dayofweek.to_numpy()
    price = np.tile(d["price1"], (365, 1))
    win = dates >= C.REPORT_START
    RL, RP = p3.build_residuals(load, pv, fc, dow)
    r = p3.run_year(price, load, pv, fc, dow, RL, RP, **kw)
    s = p3.summarize(r, price, tag, win=win)
    s["daily_cost"] = r["cost"][win].tolist()
    s["daily_emg"] = r["emg"][win].sum(1).tolist()
    return s


def main():
    with ProcessPoolExecutor(max_workers=5) as ex:
        rows = list(ex.map(run_one, VARIANTS))
    base = rows[0]["total"]
    ref = json.load(open(C.CACHE / "p3_summary.json", encoding="utf-8"))["variants"]
    assert abs(rows[0]["total"] - ref[0]["total"]) < 1e-6, "A 未复现『不调整』"
    assert abs(rows[-1]["total"] - ref[-1]["total"]) < 1e-6, "E 未复现『全部调整』"

    print("=" * 86)
    print(f"问题三 信息源消融（比较期，基准 A = {base:,.0f} 元）")
    print("=" * 86)
    print(f"  {'方案':<24}{'总费用':>14}{'较 A 节省':>14}{'占比':>8}{'胜出天数':>9}")
    dA = np.array(rows[0]["daily_cost"])
    for r in rows:
        sav = base - r["total"]; d = np.array(r["daily_cost"])
        win_days = int((d < dA - 1e-6).sum())
        print(f"  {r['tag']:<24}{r['total']:>14,.0f}{sav:>14,.0f}{sav/base*100:>7.2f}%{win_days:>9}")
    A, B, Cc, D, E = [r["total"] for r in rows]
    print("\n  归因（相对基准 A 的节省差）")
    print(f"    重优化本身      B-A = {A-B:>10,.0f} 元 ({(A-B)/base*100:.2f}%)")
    print(f"    官方光伏预报    C-B = {B-Cc:>10,.0f} 元 ({(B-Cc)/base*100:.2f}%)")
    print(f"    负荷观测更新    D-B = {B-D:>10,.0f} 元 ({(B-D)/base*100:.2f}%)")
    print(f"    两者交互      E-C-D+B = {B - Cc - D + E if False else (E - Cc) - (D - B):>10,.0f} 元")
    print(f"    合计          A-E = {A-E:>10,.0f} 元 ({(A-E)/base*100:.2f}%)")

    out = {r["tag"]: {k: v for k, v in r.items() if k not in ("daily_cost", "daily_emg")} for r in rows}
    np.savez(C.CACHE / "ablation.npz",
             **{f"cost_{i}": np.array(r["daily_cost"]) for i, r in enumerate(rows)},
             **{f"emg_{i}": np.array(r["daily_emg"]) for i, r in enumerate(rows)},
             tags=np.array([r["tag"] for r in rows]))
    with open(C.CACHE / "ablation.json", "w", encoding="utf-8") as f:
        json.dump({"variants": out, "order": [r["tag"] for r in rows]}, f, ensure_ascii=False, indent=2)
    print(f"\n已写出 {C.CACHE / 'ablation.json'} 与 ablation.npz（含逐日费用）")


if __name__ == "__main__":
    main()
