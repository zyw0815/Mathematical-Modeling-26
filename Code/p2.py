from __future__ import annotations

import json
import numpy as np
import pandas as pd

import config as C
import data_io as io
import optlib as O
import forecast as F

LAM, KAPPA, MARGIN, NSCEN = 0.50, 10, 600.0, 20
LAMREF = 0.55


def run_year(price_mat, load, pv, dow, *, mode="stochastic", n_scen=NSCEN,
             lam=LAM, kappa=KAPPA, margin=MARGIN, s0=None):
    S = C.E_INIT if s0 is None else s0
    n = load.shape[0]
    plan = np.zeros((n, C.T)); ch = np.zeros((n, C.T))
    dis = np.zeros((n, C.T)); emg = np.zeros((n, C.T))
    soc0 = np.zeros(n); soc24 = np.zeros(n); cost = np.zeros(n)

    for k in range(n):
        p = price_mat[k]
        if mode == "stochastic":
            ls, ps = F.make_scenarios(load, pv, dow, k, n_scen=n_scen)
            x = O.solve_two_stage(p, ls, ps, s_init=S, terminal="free", lam=lam,
                                  emergency_mult=kappa, soc_margin=margin)["x"]
        elif mode == "point":
            ml, mp = F.predict_load(load, k, dow), F.predict_pv(pv, k)
            x = O.solve_day(p, ml, mp, s_init=S, terminal="free", lam=lam,
                            emergency_mult=kappa, soc_margin=margin)["x"]
        elif mode == "naive":
            ml, mp = F.predict_load(load, k, dow), F.predict_pv(pv, k)
            x = np.maximum(ml - mp, 0.0)
        else:
            raise ValueError(mode)

        sim = O.simulate_causal(x, load[k], pv[k], S)
        plan[k], ch[k], dis[k], emg[k] = x, sim["c"], sim["d"], sim["e"]
        soc0[k], soc24[k] = S, sim["S"][-1]
        cost[k] = O.day_cost(p, x, sim["e"])
        S = sim["S"][-1]

    return dict(plan=plan, ch=ch, dis=dis, emg=emg, soc0=soc0, soc24=soc24,
                cost=cost, S_end=S)


def summarize(r, price_mat, tag="", *, win):
    cost, e, x = r["cost"][win], r["emg"][win], r["plan"][win]
    tot = float(cost.sum())
    efee = C.K_EMERGENCY * float((e * price_mat[win]).sum())
    s_start = float(r["soc0"][win][0])
    return dict(tag=tag, total=tot, adj=tot - LAMREF * (r["S_end"] - s_start),
                plan_fee=tot - efee, emg_fee=efee,
                emg_kwh=float(e.sum()), emg_days=int(np.sum(e.sum(1) > 1e-6)),
                buy_kwh=float(x.sum()), S_start=s_start, S_end=float(r["S_end"]))


def recourse_gap(r, price_mat, load, pv, win, lam=LAM):
    g = c = 0.0; worse = 0; mx = 0.0
    for k in np.flatnonzero(win):
        cg = C.K_EMERGENCY * float(price_mat[k] @ r["emg"][k]) - lam * float(r["soc24"][k])
        z = O.clairvoyant_recourse(price_mat[k], r["plan"][k], load[k], pv[k],
                                   float(r["soc0"][k]), lam=lam)
        cc = C.K_EMERGENCY * float(price_mat[k] @ z["e"]) - lam * float(z["S"][-1])
        g += cg; c += cc; worse += int(cg - cc > 1e-6); mx = max(mx, cg - cc)
    return dict(greedy=g, clairvoyant=c, gap=g - c, worse_days=worse,
                days=int(win.sum()), max_day_gap=mx)


def lower_bound(price_mat, load, pv, win, tag="完全信息下界"):
    lb = O.solve_clairvoyant(price_mat[win], load[win], pv[win])
    s0, s1 = float(lb["S"][0]), float(lb["S"][-1])
    return dict(tag=tag, total=lb["cost"], adj=lb["cost"] - LAMREF * (s1 - s0),
                plan_fee=lb["cost"], emg_fee=0.0, emg_kwh=0.0, emg_days=0,
                buy_kwh=float(lb["x"].sum()), S_start=s0, S_end=s1)


def key_date_tables(r, price_mat, dates):
    out = {}
    for ds in C.KEY_DATES:
        i = int(np.flatnonzero(dates == pd.Timestamp(ds))[0])
        x, ch, dis, emg = r["plan"][i], r["ch"][i], r["dis"][i], r["emg"][i]
        t1 = {s: float(x[C.slot_of_label(s)]) for s in C.TABLE1_SLOTS}
        t1["全天购电量"] = float(x.sum())
        t1["全天购电费"] = float(price_mat[i] @ x)
        t2 = [{"时间段": f"{a}:00-{b}:00",
               "充电量": float(ch[a * 6:b * 6].sum()),
               "放电量": float(dis[a * 6:b * 6].sum())} for a, b in C.TABLE2_BLOCKS]
        pos = np.flatnonzero(emg > 1e-9)
        runs = []
        if len(pos):
            s = pos[0]
            for j in range(1, len(pos)):
                if pos[j] != pos[j - 1] + 1:
                    runs.append((s, pos[j - 1])); s = pos[j]
            runs.append((s, pos[-1]))
        t3 = [{"时间段": f"{C.slot_label(a).split('-')[0]}-{C.slot_label(b).split('-')[1]}",
               "购电量": float(emg[a:b + 1].sum())} for a, b in runs]
        out[ds] = {"t1": t1, "t2": t2,
                   "soc": {"0:00": float(r["soc0"][i]), "24:00": float(r["soc24"][i])},
                   "t3": t3, "emg_total": float(emg.sum())}
    return out


def main():
    d = io.load_all()
    load = d["load"] * C.DT; pv = d["pv"] * C.DT
    dates = pd.DatetimeIndex(d["dates"]); dow = dates.dayofweek.to_numpy()
    price_mat = np.tile(d["price1"], (365, 1))

    print("=" * 78)
    print(f"问题2  两阶段随机规划   (lam={LAM}, kappa={KAPPA}, margin={MARGIN}, N={NSCEN})"
          f"   比较期 {C.REPORT_START} 起")
    print("=" * 78)

    win = dates >= C.REPORT_START
    rows, keep = [], None
    for mode, nm in (("naive", "朴素：按点预测净负载购电"),
                     ("point", "点预测 + 确定性优化"),
                     ("stochastic", "两阶段随机规划")):
        r = run_year(price_mat, load, pv, dow, mode=mode)
        s = summarize(r, price_mat, nm, win=win); rows.append(s)
        if mode == "stochastic":
            keep = r
        print(f"  {nm:<22} 总费用 {s['total']:12.0f}  计划费 {s['plan_fee']:12.0f}"
              f"  紧急费 {s['emg_fee']:10.0f}  紧急 {s['emg_kwh']:8.0f} kWh /{s['emg_days']:4d} 天")

    s = lower_bound(price_mat, load, pv, win); rows.append(s)
    print(f"  {s['tag']:<22} 总费用 {s['total']:12.0f}  （比较期一次性完全信息 LP）")

    lb = [s for s in rows if s["tag"].startswith("完全信息")][0]["total"]
    st = [s for s in rows if s["tag"].startswith("两阶段")][0]
    nv = [s for s in rows if s["tag"].startswith("朴素")][0]
    print(f"\n  随机规划 vs 朴素      节省 {nv['total']-st['total']:12.0f} 元"
          f"  ({(nv['total']-st['total'])/nv['total']*100:.2f}%)")
    print(f"  随机规划 vs 完全信息  间隙 {st['total']-lb:12.0f} 元"
          f"  ({(st['total']-lb)/lb*100:.2f}%)")

    rg = recourse_gap(keep, price_mat, load, pv, win)
    tot = [x for x in rows if x["tag"].startswith("两阶段")][0]["total"]
    print(f"\n  贪心执行 vs 事后最优追索：高 {rg['gap']:,.0f} 元（占总费用 {rg['gap']/tot*100:.2f}%），"
          f"{rg['worse_days']}/{rg['days']} 天更差，单日最大 {rg['max_day_gap']:,.0f} 元")

    kd = key_date_tables(keep, price_mat, dates)
    print("\n  指定日期紧急购电:")
    for ds in C.KEY_DATES:
        print(f"    {ds}  {kd[ds]['emg_total']:9.1f} kWh   {len(kd[ds]['t3'])} 个时段"
              f"   全天购电费 {kd[ds]['t1']['全天购电费']:10.2f} 元")

    m = dates >= C.REPORT_START
    idx = np.flatnonzero(m)
    path = io.write_result_multi("result2.xlsx", dates[m], keep["plan"][idx],
                                 keep["ch"][idx], keep["dis"][idx],
                                 keep["soc0"][idx], keep["soc24"][idx],
                                 keep["emg"][idx], price_mat[idx])
    print(f"\n已写出 {path}")

    np.savez(C.CACHE / "p2.npz", **{k: keep[k] for k in
             ("plan", "ch", "dis", "emg", "soc0", "soc24", "cost")}, S_end=keep["S_end"])
    with open(C.CACHE / "p2_summary.json", "w", encoding="utf-8") as f:
        json.dump({"params": dict(lam=LAM, kappa=KAPPA, margin=MARGIN, n_scen=NSCEN),
                   "compare": rows, "recourse_gap": rg, "key_dates": kd}, f, ensure_ascii=False, indent=2)
    return keep


if __name__ == "__main__":
    main()
