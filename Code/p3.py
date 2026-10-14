from __future__ import annotations

import json
import numpy as np
import pandas as pd

import config as C
import data_io as io
import optlib as O
import forecast as F

EPOCHS = [(0, 0), (6, 35), (12, 71), (18, 107)]
BLEND = {0: 0.3, 6: 0.6, 12: 0.9, 18: 0.0}
BETA = {6: 2.901, 12: 1.083, 18: 0.395}
LAM, KAPPA, MARGIN = 0.50, 10, 600.0
NSCEN0, NSCEN_ADJ = 20, 12


def pv_predict(pv, fc, k, h, hi):
    hist = F.predict_pv(pv, k)
    off = io.forecast_to_slots(fc[k, hi], h) * C.DT
    a = BLEND[h]
    out = np.where(np.isnan(off), hist, a * np.nan_to_num(off) + (1 - a) * hist)
    return np.maximum(out, 0.0)


def load_predict(load, dow, k, t0, h):
    base = F.predict_load(load, k, dow)
    if t0 == 0:
        return base
    dev = (load[k][:t0] - base[:t0]).sum()
    rem = base[t0:]
    tot = rem.sum()
    if tot > 1e-9:
        rem = rem + BETA[h] * dev * rem / tot
    out = base.copy(); out[t0:] = np.maximum(rem, 0.0)
    return out


def build_residuals(load, pv, fc, dow):
    RP = {h: np.full((365, C.T), np.nan) for h, _ in EPOCHS}
    RL = {h: np.full((365, C.T), np.nan) for h, _ in EPOCHS}
    for hi, (h, t0) in enumerate(EPOCHS):
        for k in range(F.WARMUP, 365):
            RP[h][k] = pv[k] - pv_predict(pv, fc, k, h, hi)
            RL[h][k] = load[k] - load_predict(load, dow, k, t0, h)
    return RL, RP


def scenarios(mu_l, mu_p, RL, RP, h, k, t0, n, rng, h_l=None, h_p=None):
    hl = h if h_l is None else h_l
    hp = h if h_p is None else h_p
    pool = [j for j in range(max(F.WARMUP, k - 40), k)]
    ls = np.empty((n, C.T - t0)); ps = np.empty((n, C.T - t0))
    ls[0], ps[0] = mu_l[t0:], mu_p[t0:]
    for i in range(1, n):
        if not pool:
            ls[i], ps[i] = mu_l[t0:], mu_p[t0:]
            continue
        j = int(pool[rng.integers(len(pool))])
        assert j < k, "情景残差只能取自严格早于预测日的历史日"
        ls[i] = np.maximum(mu_l[t0:] + np.nan_to_num(RL[hl][j][t0:]), 0.0)
        ps[i] = np.maximum(mu_p[t0:] + np.nan_to_num(RP[hp][j][t0:]), 0.0)
    return ls, ps


def _sim_seg(a, load, pv, s, t_from, t_to, c, d, e, S):
    S[t_from] = s
    for t in range(t_from, t_to):
        r = load[t] - pv[t] - a[t]
        if r > 1e-12:
            dt = min(r, C.E_STEP_MAX, max(0.0, s - C.E_LO) * C.ETA_D)
            d[t] = dt; e[t] = max(0.0, r - dt); s -= dt / C.ETA_D
        elif r < -1e-12:
            ct = min(-r, C.E_STEP_MAX, max(0.0, C.E_HI - s) / C.ETA_C)
            c[t] = ct; s += ct * C.ETA_C
        S[t + 1] = s
    return s


def run_year(price_mat, load, pv, fc, dow, RL, RP, *, epochs_used=(6, 12, 18),
             lam=LAM, kappa=KAPPA, margin=MARGIN,
             use_pv_update=True, use_load_update=True):
    n = 365
    S = C.E_INIT
    plan = np.zeros((n, C.T)); adj = np.zeros((n, C.T))
    ch = np.zeros((n, C.T)); dis = np.zeros((n, C.T)); emg = np.zeros((n, C.T))
    soc0 = np.zeros(n); soc24 = np.zeros(n); cost = np.zeros(n)

    for k in range(n):
        p = price_mat[k]
        rng = np.random.default_rng(9000 + k)

        mu_p = pv_predict(pv, fc, k, 0, 0)
        mu_l = load_predict(load, dow, k, 0, 0)
        ls, ps = scenarios(mu_l, mu_p, RL, RP, 0, k, 0, NSCEN0, rng)
        q = O.solve_two_stage(p, ls, ps, s_init=S, terminal="free", lam=lam,
                              emergency_mult=kappa, soc_margin=margin)["x"]

        a = q.copy()
        c = np.zeros(C.T); d = np.zeros(C.T); e = np.zeros(C.T); Sarr = np.zeros(C.T + 1)
        s = S
        prev = 0
        for hi, (h, t0) in enumerate(EPOCHS[1:], start=1):
            s = _sim_seg(a, load[k], pv[k], s, prev, t0, c, d, e, Sarr)
            prev = t0
            if h not in epochs_used:
                continue
            mu_p = pv_predict(pv, fc, k, h, hi) if use_pv_update else pv_predict(pv, fc, k, 0, 0)
            mu_l = (load_predict(load, dow, k, t0, h) if use_load_update
                    else load_predict(load, dow, k, 0, 0))
            ls, ps = scenarios(mu_l, mu_p, RL, RP, h, k, t0, NSCEN_ADJ, rng,
                               h_l=h if use_load_update else 0,
                               h_p=h if use_pv_update else 0)
            a_new, ok = O.solve_adjust(p, q, t0, s, ls, ps, lam=lam,
                                       emergency_mult=kappa, soc_margin=margin)
            if ok:
                a[t0:] = a_new
        s = _sim_seg(a, load[k], pv[k], s, prev, C.T, c, d, e, Sarr)

        plan[k], adj[k] = q, a
        ch[k], dis[k], emg[k] = c, d, e
        soc0[k], soc24[k] = S, s
        cost[k] = O.adjust_cost(p, q, a, e)
        S = s

    return dict(plan=plan, adj=adj, ch=ch, dis=dis, emg=emg,
                soc0=soc0, soc24=soc24, cost=cost, S_end=S)


def summarize(r, price_mat, tag="", *, win):
    q, a, e = r["plan"][win], r["adj"][win], r["emg"][win]
    P = price_mat[win]
    under = np.maximum(q - a, 0.0); over = np.maximum(a - q, 0.0)
    tot = float(r["cost"][win].sum()); s_start = float(r["soc0"][win][0])
    return dict(tag=tag, total=tot,
                adj_fair=float(tot - 0.55 * (r["S_end"] - s_start)),
                base_fee=float((P * np.minimum(q, a)).sum()),
                default_fee=float(C.K_DEFAULT * (P * under).sum()),
                excess_fee=float(C.K_EXCESS * (P * over).sum()),
                emg_fee=float(C.K_EMERGENCY * (P * e).sum()),
                emg_kwh=float(e.sum()), emg_days=int(np.sum(e.sum(1) > 1e-6)),
                under_kwh=float(under.sum()), over_kwh=float(over.sum()),
                adj_days=int(np.sum(np.abs(a - q).sum(1) > 1e-6)),
                S_start=s_start, S_end=float(r["S_end"]))


def main():
    d = io.load_all()
    load = d["load"] * C.DT; pv = d["pv"] * C.DT; fc = d["fc"]
    dates = pd.DatetimeIndex(d["dates"]); dow = dates.dayofweek.to_numpy()
    price_mat = np.tile(d["price1"], (365, 1))

    print("=" * 88)
    print("问题3  日前计划 + 滚动调整")
    print("=" * 88)
    print("预计算预测残差 ...")
    RL, RP = build_residuals(load, pv, fc, dow)

    win = dates >= C.REPORT_START
    variants = [((), "仅 0:00 计划，不调整"),
                ((6,), "仅 6:00 调整"),
                ((6, 12), "6:00 + 12:00 调整"),
                ((6, 12, 18), "6:00 + 12:00 + 18:00 全部调整")]
    rows, keep = [], None
    for eu, nm in variants:
        r = run_year(price_mat, load, pv, fc, dow, RL, RP, epochs_used=eu)
        s = summarize(r, price_mat, nm, win=win); rows.append(s)
        if eu == (6, 12, 18):
            keep = r
        print(f"  {nm:<26} 总费用 {s['total']:12.0f}  违约 {s['default_fee']:9.0f}"
              f"  超额 {s['excess_fee']:9.0f}  紧急 {s['emg_fee']:9.0f}"
              f"  调整 {s['adj_days']:3d} 天")

    b = rows[0]["total"]
    print("\n  引入其他时刻预报的增量效益：")
    for s in rows[1:]:
        print(f"    {s['tag']:<26} 节省 {b-s['total']:10.0f} 元 ({(b-s['total'])/b*100:5.2f}%)")

    kd = {}
    for ds in C.KEY_DATES:
        i = int(np.flatnonzero(dates == pd.Timestamp(ds))[0])
        x, aa, chh, dd, ee = (keep["plan"][i], keep["adj"][i], keep["ch"][i],
                              keep["dis"][i], keep["emg"][i])
        t1 = {s: float(aa[C.slot_of_label(s)]) for s in C.TABLE1_SLOTS}
        t1["全天购电量"] = float(aa.sum()); t1["全天购电费"] = float(price_mat[i] @ aa)
        t2 = [{"时间段": f"{p_}:00-{q_}:00", "充电量": float(chh[p_*6:q_*6].sum()),
               "放电量": float(dd[p_*6:q_*6].sum())} for p_, q_ in C.TABLE2_BLOCKS]
        pos = np.flatnonzero(ee > 1e-9); runs = []
        if len(pos):
            st = pos[0]
            for j in range(1, len(pos)):
                if pos[j] != pos[j-1]+1: runs.append((st, pos[j-1])); st = pos[j]
            runs.append((st, pos[-1]))
        kd[ds] = {"t1": t1, "t2": t2,
                  "soc": {"0:00": float(keep["soc0"][i]), "24:00": float(keep["soc24"][i])},
                  "t3": [{"时间段": f"{C.slot_label(x_).split('-')[0]}-{C.slot_label(y_).split('-')[1]}",
                          "购电量": float(ee[x_:y_+1].sum())} for x_, y_ in runs],
                  "emg_total": float(ee.sum()),
                  "adj_abs": float(np.abs(aa - x).sum())}
        print(f"    {ds}  调整量 {kd[ds]['adj_abs']:8.1f} kWh  紧急 {kd[ds]['emg_total']:7.1f} kWh")

    m = dates >= C.REPORT_START; idx = np.flatnonzero(m)
    path = io.write_result_multi("result3.xlsx", dates[m], keep["plan"][idx],
                                 keep["ch"][idx], keep["dis"][idx], keep["soc0"][idx],
                                 keep["soc24"][idx], keep["emg"][idx], price_mat[idx],
                                 adjust=keep["adj"][idx])
    print(f"\n已写出 {path}")

    np.savez(C.CACHE / "p3.npz", **{k: keep[k] for k in
             ("plan", "adj", "ch", "dis", "emg", "soc0", "soc24", "cost")}, S_end=keep["S_end"])
    with open(C.CACHE / "p3_summary.json", "w", encoding="utf-8") as f:
        json.dump({"blend": BLEND, "beta": BETA, "variants": rows, "key_dates": kd},
                  f, ensure_ascii=False, indent=2)
    return keep


if __name__ == "__main__":
    main()
