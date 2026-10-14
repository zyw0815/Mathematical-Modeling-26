from __future__ import annotations

import json
import numpy as np

import config as C
import data_io as io
import optlib as O


def solve_variant(s_init=None):
    d = io.load_all()
    price = d["price1"]
    load = d["load1"] * C.DT
    pv = d["pv1"] * C.DT
    sol = O.solve_day(price, load, pv, s_init=s_init,
                      terminal="cyclic", allow_emergency=False)
    sol["price"], sol["load"], sol["pv"] = price, load, pv
    sol["baseline"] = float(price @ np.maximum(load - pv, 0.0))
    res = sol["res"]
    sol["nu"] = -res.eqlin.marginals[:C.T]
    sol["mu"] = -res.ineqlin.marginals
    return sol


def tables(sol):
    price, x = sol["price"], sol["x"]
    t1 = {s: float(x[C.slot_of_label(s)]) for s in C.TABLE1_SLOTS}
    t1["全天购电量"] = float(x.sum())
    t1["全天购电费"] = float(price @ x)
    t2 = [{"时间段": f"{a}:00-{b}:00",
           "充电量": float(sol["c"][a * C.SLOTS_PER_HOUR:b * C.SLOTS_PER_HOUR].sum()),
           "放电量": float(sol["d"][a * C.SLOTS_PER_HOUR:b * C.SLOTS_PER_HOUR].sum())}
          for a, b in C.TABLE2_BLOCKS]
    return t1, t2, {"0:00": float(sol["S"][0]), "24:00": float(sol["S"][-1])}


def verify(sol):
    price, load, pv = sol["price"], sol["load"], sol["pv"]
    x, c, d, S = sol["x"], sol["c"], sol["d"], sol["S"]
    mu, nu = sol["mu"], sol["nu"]
    chg, dis = c > 1e-6, d > 1e-6
    idle = ~chg & ~dis
    return {
        "平衡最小裕量": float(np.min(x + pv + d - c - load)),
        "SOC递推最大误差": float(np.max(np.abs(S[1:] - S[:-1] - C.ETA_C * c + d / C.ETA_D))),
        "首尾差": float(S[0] - S[-1]),
        "SOC越界": int(np.sum((S < C.E_LO - 1e-6) | (S > C.E_HI + 1e-6))),
        "功率越限": int(np.sum((c > C.E_STEP_MAX + 1e-6) | (d > C.E_STEP_MAX + 1e-6))),
        "同时充放电时段": int(np.sum(chg & dis)),
        "充电违反阈值": int(np.sum(chg & (mu > C.ETA_C * nu + 1e-6))),
        "放电违反阈值": int(np.sum(dis & (mu < nu / C.ETA_D - 1e-6))),
        "空闲落带外": int(np.sum(idle & ((mu < C.ETA_C * nu - 1e-6) | (mu > nu / C.ETA_D + 1e-6)))),
        "免费吸纳光伏时段": int(np.sum(mu < price - 1e-6)),
    }


def sensitivity(extra=(), lo=1200, hi=10800, step=300):
    pts = sorted(set(float(v) for v in range(lo, hi + 1, step)) | {float(v) for v in extra})
    out = []
    for s0 in pts:
        try:
            out.append({"S0": s0, "cost": solve_variant(s0)["cost"]})
        except Exception:
            out.append({"S0": s0, "cost": None})
    return out


def _show(tag, sol, t1, t2, soc):
    print(f"\n{'-'*66}\n{tag}\n{'-'*66}")
    print(f"  购电费用 {sol['cost']:10.2f} 元   "
          f"较无储能基准({sol['baseline']:.2f})节省 {sol['baseline']-sol['cost']:.2f} 元 "
          f"({(sol['baseline']-sol['cost'])/sol['baseline']*100:.2f}%)")
    print(f"  首尾储电量 {soc['0:00']:.2f} = {soc['24:00']:.2f} kWh")
    print("  表1 指定时段购电量 (kWh): " +
          "  ".join(f"{s}={t1[s]:.2f}" for s in C.TABLE1_SLOTS))
    print(f"       全天购电量 {t1['全天购电量']:.2f} kWh   全天购电费 {t1['全天购电费']:.2f} 元")
    print("  表2 分块充放电量 (kWh):")
    for r in t2:
        print(f"       {r['时间段']:<12} 充 {r['充电量']:9.2f}   放 {r['放电量']:9.2f}")


def main():
    print("=" * 66)
    print("问题1  确定性日前调度（正解：首尾 6000；另给首尾自由的解）")
    print("=" * 66)

    P = solve_variant(C.E_INIT)
    R = solve_variant(None)
    tP, tR = tables(P), tables(R)
    vP, vR = verify(P), verify(R)

    _show("正解  首尾储电量取附录 1 的 6000 kWh", P, *tP)
    _show("首尾自由的解  不强加 2025-01-01 初值，仅要求首尾相等", R, *tR)

    diff = P["cost"] - R["cost"]
    print(f"\n{'-'*66}\n两解对比\n{'-'*66}")
    print(f"  正解较首尾自由的解多 {diff:.2f} 元，占正解 {diff/P['cost']*100:.3f}%")
    print(f"  对偶量  nu 中位数 正={np.median(P['nu']):.4f} 放={np.median(R['nu']):.4f}"
          f"   nu 最大 正={P['nu'].max():.4f} 放={R['nu'].max():.4f}")

    print("\n模型自检（除『免费吸纳光伏时段』外均须为零）")
    for k in vP:
        print(f"  {k:<18} 正解={vP[k]}   首尾自由的解={vR[k]}")

    sens = sensitivity(extra=(R["S"][0],))
    best = min(r["cost"] for r in sens if r["cost"] is not None)
    print(f"\n费用对强制首尾水平的敏感性（曲线最低 {best:.2f} 元）")
    for r in sens:
        if r["cost"] is None:
            continue
        if r["S0"] % 1200 == 0 or abs(r["S0"] - R["S"][0]) < 1e-6:
            mk = ("  <- 正解（附录1 的 6000）" if r["S0"] == C.E_INIT else
                  "  <- 首尾自由的解最优" if abs(r["S0"] - R["S"][0]) < 1e-6 else "")
            print(f"  S0={r['S0']:>8.1f}  {r['cost']:9.2f}  (+{r['cost']-best:5.2f}){mk}")

    path = io.write_result1(P["x"], P["c"], P["d"], P["S"][0], P["S"][-1])
    print(f"\nresult1.xlsx 提交正解（首尾 6000） -> {path}")

    keys = ("x", "c", "d", "e", "S", "price", "load", "pv", "mu", "nu")
    np.savez(C.CACHE / "p1.npz", **{k: P[k] for k in keys},
             cost=P["cost"], baseline=P["baseline"])
    np.savez(C.CACHE / "p1_alt.npz", **{k: R[k] for k in keys},
             cost=R["cost"], baseline=R["baseline"])
    with open(C.CACHE / "p1_tables.json", "w", encoding="utf-8") as f:
        json.dump({"primary": {"t1": tP[0], "t2": tP[1], "soc": tP[2],
                               "cost": P["cost"], "verify": vP},
                   "relaxed": {"t1": tR[0], "t2": tR[1], "soc": tR[2],
                               "cost": R["cost"], "verify": vR},
                   "baseline": P["baseline"], "diff": diff, "sensitivity": sens,
                   "t1": tP[0], "t2": tP[1], "soc": tP[2], "cost": P["cost"]},
                  f, ensure_ascii=False, indent=2)
    return P, R


if __name__ == "__main__":
    main()
