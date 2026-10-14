from __future__ import annotations
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrow, Rectangle, Polygon

import config as C, data_io as io, forecast as F, figstyle as S

S.setup()
W = S.FIGW
D = io.load_all()
LOAD = D["load"] * C.DT; PV = D["pv"] * C.DT; FC = D["fc"]
DATES = pd.DatetimeIndex(D["dates"]); DOW = DATES.dayofweek.to_numpy()
PFIX = np.tile(D["price1"], (365, 1)); PVOL = D["price_v"]
OUT = C.FIGURES
BLEND = {0: 0.3, 6: 0.6, 12: 0.9, 18: 0.0}
EPSLOT = {0: 0, 6: 35, 12: 71, 18: 107}


def save(fig, name):
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    pad = 0.02
    x0, x1, y0, y1 = bb.x0 - pad, bb.x1 + pad, bb.y0 - pad, bb.y1 + pad
    if (x1 - x0) < W:
        e = (W - (x1 - x0)) / 2.0
        x0 -= e; x1 += e
    fig.savefig(OUT / name, format="pdf", bbox_inches=Bbox([[x0, y0], [x1, y1]]))
    plt.close(fig)
    print("  ", name)


def top_legend(ax, ncol, y=1.16, **kw):
    ax.legend(ncol=ncol, loc="lower left", bbox_to_anchor=(0, y, 1, 0.08),
              mode="expand", borderaxespad=0, **kw)


def fig01():
    fig = plt.figure(figsize=(W, 6.0))
    gs = fig.add_gridspec(3, 2, hspace=0.62, wspace=0.30,
                          height_ratios=[1.0, 1.0, 1.15])

    ax = fig.add_subplot(gs[0, 0])
    names = ["一", "二", "三", "四", "五", "六", "日"]
    bp = ax.boxplot([LOAD.sum(1)[DOW == g] / 1000 for g in range(7)],
                    patch_artist=True, widths=0.62,
                    medianprops=dict(color=S.INK, lw=1.0),
                    flierprops=dict(marker="o", ms=1.6, mfc=S.SUBINK, mec="none", alpha=.5))
    for i, b in enumerate(bp["boxes"]):
        b.set(facecolor=S.EMERG if i in (4, 5) else S.PLAN, alpha=.78, lw=0)
    for w in bp["whiskers"] + bp["caps"]:
        w.set(color=S.SUBINK, lw=.7)
    ax.set_xticklabels(names); ax.set_ylabel("日负载总量（MWh）")
    ax.set_ylim(62, 152)
    S.panel_title(ax, "(a) 负载呈确定性周周期")
    ax.annotate("周五、周六低约 37%", xy=(4.62, 96), xytext=(2.55, 103),
                fontsize=7.5, color=S.EMERG, ha="center", va="center",
                arrowprops=dict(arrowstyle="->", color=S.EMERG, lw=.7,
                                shrinkA=2, shrinkB=3,
                                connectionstyle="arc3,rad=-0.22"))
    S.despine(ax)

    ax = fig.add_subplot(gs[0, 1])
    mo = DATES.month
    ax.boxplot([PV.sum(1)[mo == m] / 1000 for m in range(1, 13)], patch_artist=True,
               widths=0.6, medianprops=dict(color=S.INK, lw=.9),
               boxprops=dict(facecolor=S.PV, alpha=.78, lw=0),
               whiskerprops=dict(color=S.SUBINK, lw=.7),
               capprops=dict(color=S.SUBINK, lw=.7),
               flierprops=dict(marker="o", ms=1.6, mfc=S.SUBINK, mec="none", alpha=.5))
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(range(1, 13), fontsize=6.8)
    ax.set_xlabel("月"); ax.set_ylabel("日光伏发电量（MWh）")
    S.panel_title(ax, "(b) 光伏无周效应、季节性明显")
    S.despine(ax)

    ax = fig.add_subplot(gs[1, 0])
    ax.plot(D["price1"], color=S.PRICE, lw=1.5)
    ax.fill_between(range(C.T), 0, D["price1"], color=S.PRICE, alpha=.14, lw=0)
    S.hour_axis(ax, step=36); ax.set_ylabel("电价（元/kWh）"); ax.set_ylim(0, 1.55)
    S.panel_title(ax, "(c) 固定电价日曲线（附件 1）")
    S.despine(ax)

    ax = fig.add_subplot(gs[1, 1])
    net = (LOAD - PV).sum(1) / 1000
    ax.hist(net, bins=32, color=S.PLAN, alpha=.82, lw=0)
    ax.axvline(net.mean(), color=S.EMERG, lw=1.1, ls="--")
    ax.set_ylim(0, 34)
    ax.annotate(f"均值 {net.mean():.1f}", xy=(net.mean(), 31), xytext=(5, 0),
                textcoords="offset points", color=S.EMERG, fontsize=7.5, va="center")
    ax.set_xlabel("日净负载（MWh）"); ax.set_ylabel("天数")
    S.panel_title(ax, "(e) 日净负载分布")
    S.despine(ax)

    ax = fig.add_subplot(gs[2, :])
    im = ax.imshow(PVOL.T, aspect="auto", origin="lower", cmap="YlGnBu",
                   extent=[0, 365, 0, 144], vmin=0, vmax=np.percentile(PVOL, 99))
    ax.set_yticks([23, 47, 71, 95, 119, 143])
    ax.set_yticklabels(["4:00", "8:00", "12:00", "16:00", "20:00", "24:00"])
    mstart = [int(np.flatnonzero(DATES.month == m)[0]) for m in range(1, 13)]
    ax.set_xticks(mstart)
    ax.set_xticklabels([f"{m}月" for m in range(1, 13)], fontsize=7)
    S.panel_title(ax, "(d) 波动电价全年热力图（附件 4）")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, pad=.010, fraction=.026)
    cb.ax.tick_params(labelsize=7)
    cb.ax.set_title("元/kWh", fontsize=7, pad=4, color=S.SUBINK)
    save(fig, "fig01_data_overview.pdf")


def fig02():
    z = np.load(C.CACHE / "p1.npz")
    x, c, d, Sv, p = z["x"], z["c"], z["d"], z["S"], z["price"]
    load, pv = z["load"], z["pv"]
    t = np.arange(C.T)

    fig, axes = plt.subplots(3, 1, figsize=(W, 6.6), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.0, 1.1, 1.0], hspace=.30))

    ax = axes[0]
    ax.plot(load, color=S.LOAD, lw=1.3, label="小区负载")
    ax.fill_between(t, 0, pv, color=S.PV, alpha=.45, lw=0, label="光伏发电")
    ax.plot(pv, color=S.PV, lw=1.0)
    ax.set_ylabel("电量（kWh/时段）"); ax.set_ylim(0, 1450)
    ax2 = ax.twinx(); ax2.plot(p, color=S.PRICE, lw=1.3, label="电价")
    ax2.set_ylabel("电价（元/kWh）", color=S.PRICE)
    ax2.tick_params(axis="y", colors=S.PRICE, labelsize=7.5); ax2.grid(False)
    for s in ("top", "left", "bottom"):
        ax2.spines[s].set_visible(False)
    ax2.spines["right"].set_color(S.PRICE)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, ncol=3, loc="lower left",
              bbox_to_anchor=(0, 1.02, 1, .08), mode="expand", borderaxespad=0)
    S.despine(ax)

    ax = axes[1]
    ax.bar(t, x, width=1.0, color=S.PLAN, alpha=.88, label="计划购电量", lw=0)
    ax.bar(t, -c, width=1.0, color=S.CHARGE, alpha=.92, label="充电量", lw=0)
    ax.bar(t, d, width=1.0, color=S.DISCH, alpha=.92, label="放电量", lw=0)
    ax.axhline(0, color=S.SUBINK, lw=.6)
    ax.set_ylabel("电量（kWh/时段）")
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.02, 1, .08),
              mode="expand", borderaxespad=0)
    S.despine(ax)

    ax = axes[2]
    ax.plot(np.arange(C.T + 1), Sv, color=S.SOC, lw=1.6)
    ax.fill_between(np.arange(C.T + 1), C.E_LO, Sv, color=S.SOC, alpha=.12, lw=0)
    ax.axhline(C.E_LO, color=S.EMERG, lw=.8, ls=":")
    ax.axhline(C.E_HI, color=S.EMERG, lw=.8, ls=":")
    ax.text(C.T - 2, C.E_LO - 900, "运行下限 1200", color=S.EMERG, fontsize=7, ha="right")
    ax.text(C.T - 2, C.E_HI + 350, "运行上限 10800", color=S.EMERG, fontsize=7, ha="right")
    ax.scatter([0, C.T], [Sv[0], Sv[-1]], s=18, color=S.SOC, zorder=5)
    ax.annotate(f"首尾相等 {Sv[0]:.0f} kWh", xy=(C.T, Sv[-1]), xytext=(C.T - 14, 8600),
                fontsize=7.5, color=S.SOC, ha="center",
                arrowprops=dict(arrowstyle="->", color=S.SOC, lw=.7,
                                connectionstyle="arc3,rad=0.25"))
    ax.set_ylabel("储电量（kWh）"); ax.set_ylim(-300, 12600)
    S.hour_axis(ax)
    S.despine(ax)
    save(fig, "fig02_p1_schedule.pdf")


def fig03():
    z = np.load(C.CACHE / "p1.npz")
    mu, nu, c, d, p = z["mu"], z["nu"], z["c"], z["d"], z["price"]
    lo, hi = C.ETA_C * nu, nu / C.ETA_D
    t = np.arange(C.T)
    chg, dis = c > 1e-6, d > 1e-6
    idle = ~chg & ~dis

    fig, axes = plt.subplots(2, 1, figsize=(W, 5.5),
                             gridspec_kw=dict(height_ratios=[1.55, 1], hspace=.42))
    ax = axes[0]
    ax.fill_between(t, lo, hi, color=S.BAND, lw=0,
                    label=r"不动作带 $[\eta_c\nu_t,\ \nu_t/\eta_d]$")
    ax.plot(t, lo, color=S.SUBINK, lw=.6, ls="--")
    ax.plot(t, hi, color=S.SUBINK, lw=.6, ls="--")
    ax.plot(t, p, color=S.PRICE, lw=.9, alpha=.6, label=r"电价 $p_t$")
    ax.plot(t, mu, color=S.INK, lw=1.3, label=r"母线边际电价 $\mu_t$")
    ax.scatter(t[chg], mu[chg], s=11, color=S.CHARGE, zorder=5, label="充电时段")
    ax.scatter(t[dis], mu[dis], s=11, color=S.DISCH, zorder=5, label="放电时段")
    ax.scatter(t[idle], mu[idle], s=5, color=S.SUBINK, alpha=.55, zorder=4, label="空闲时段")
    S.hour_axis(ax); ax.set_ylabel("元 / kWh"); ax.set_ylim(0.32, 1.52)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.02, 1, .12),
              mode="expand", borderaxespad=0)
    S.panel_title(ax, "")
    ax.set_title("(a) $\\mu_t$ 相对不动作带的位置完全决定动作", loc="left", pad=30)
    S.despine(ax)

    ax = axes[1]
    ax.axhspan(-0.016, 0, color=S.CHARGE, alpha=.08, lw=0)
    ax.axhline(0, color=S.SUBINK, lw=.7)
    ax.scatter(np.where(chg)[0], (mu - lo)[chg], s=12, color=S.CHARGE,
               label=r"充电：$\mu_t-\eta_c\nu_t$")
    ax.scatter(np.where(dis)[0], (mu - hi)[dis], s=12, color=S.DISCH,
               label=r"放电：$\mu_t-\nu_t/\eta_d$")
    ax.scatter(np.where(idle)[0], np.zeros(idle.sum()), s=4, color=S.SUBINK, alpha=.5)
    S.hour_axis(ax); ax.set_ylabel("判据余量（元/kWh）")
    ax.set_ylim(-0.016, 0.007)
    ax.text(C.T - 2, 0.0042, "越过 0 即违反判据", ha="right", fontsize=7, color=S.SUBINK)
    ax.legend(loc="lower left", ncol=2, fontsize=7.5)
    S.panel_title(ax, f"(b) 判据余量 $\\leq 0$ 即满足；违反数 = 0 / {C.T}")
    S.despine(ax)
    save(fig, "fig03_p1_threshold.pdf")


def fig04():
    fig = plt.figure(figsize=(W, 4.55))
    gs = fig.add_gridspec(2, 2, hspace=0.72, wspace=0.32, height_ratios=[1, 0.52])

    ax = fig.add_subplot(gs[0, 0])
    def ev(f, arr, start=35):
        E = np.array([arr[k] - f(arr, k) for k in range(start, 365)])
        return np.abs(E.sum(1)).mean()
    methods = [("最近\n一日", lambda a, k: a[k-1]),
               ("7 日\n均值", lambda a, k: a[k-7:k].mean(0)),
               ("28 日\n均值", lambda a, k: a[k-28:k].mean(0)),
               ("同星期几\n指数加权", lambda a, k: F.predict_load(a, k, DOW))]
    vals = [ev(f, LOAD) for _, f in methods]
    cols = [S.SUBINK, S.SUBINK, S.SUBINK, S.PLAN]
    ax.bar(range(4), vals, color=cols, alpha=.88, width=.6, lw=0)
    for i, v in enumerate(vals):
        ax.text(i, v + 500, f"{v:,.0f}", ha="center", fontsize=7.5,
                color=S.PLAN if i == 3 else S.SUBINK)
    ax.set_xticks(range(4)); ax.set_xticklabels([m[0] for m in methods], fontsize=7)
    ax.set_ylabel("日电量绝对误差（kWh）"); ax.set_ylim(0, max(vals) * 1.25)
    S.panel_title(ax, "(a) 负载预测器对比")
    S.despine(ax)

    ax = fig.add_subplot(gs[0, 1])
    hrs = C.FORECAST_HOURS
    off, his, bl = [], [], []
    for hi, h in enumerate(hrs):
        o, g, a = [], [], []
        for k in range(35, 365):
            s = io.forecast_to_slots(FC[k, hi], h) * C.DT
            hp = F.predict_pv(PV, k)
            m = ~np.isnan(s); m[:EPSLOT[h]] = False
            o.append(s[m]); g.append(hp[m]); a.append(PV[k][m])
        o, g, a = np.concatenate(o), np.concatenate(g), np.concatenate(a)
        w = BLEND[h]
        off.append(np.abs(o - a).mean()); his.append(np.abs(g - a).mean())
        bl.append(np.abs(w * o + (1 - w) * g - a).mean())
    xx = np.arange(4); wd = .26
    ax.bar(xx - wd, off, wd, label="官方预报", color=S.PRICE, alpha=.88, lw=0)
    ax.bar(xx, his, wd, label="历史外推", color=S.SUBINK, alpha=.75, lw=0)
    ax.bar(xx + wd, bl, wd, label="融合", color=S.CHARGE, alpha=.9, lw=0)
    ax.set_xticks(xx); ax.set_xticklabels([f"{h}:00" for h in hrs], fontsize=7.5)
    ax.set_xlabel("预报发布时刻"); ax.set_ylabel("时段 MAE（kWh）")
    ax.set_ylim(0, max(off + his) * 1.30)
    ax.legend(ncol=3, loc="upper center", fontsize=7)
    S.panel_title(ax, "(b) 光伏预报精度与融合")
    S.despine(ax)

    ax = fig.add_subplot(gs[1, :])
    ws = [BLEND[h] for h in hrs]
    ax.plot(xx, ws, "o-", color=S.PLAN, lw=1.6, ms=5)
    for i, v in enumerate(ws):
        ax.annotate(f"{v:.1f}", (xx[i], v), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=7.5, color=S.PLAN)
    ax.set_xticks(xx); ax.set_xticklabels([f"{h}:00" for h in hrs], fontsize=7.5)
    ax.set_ylim(-.20, 1.30); ax.set_xlim(-.28, 3.28)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel("预报发布时刻"); ax.set_ylabel("官方预报最优权重 $\\alpha$")
    S.panel_title(ax, "(c) 提前期越短，官方预报越可信")
    S.despine(ax)
    save(fig, "fig04_forecast.pdf")


def fig05():
    js = json.load(open(C.CACHE / "p2_summary.json", encoding="utf-8"))
    rows = js["compare"]
    names = ["朴素\n购电", "点预测+\n确定性优化", "两阶段\n随机规划", "完全信息\n（下界）"]
    plan = np.array([r["plan_fee"] for r in rows]) / 1e6
    emg = np.array([r["emg_fee"] for r in rows]) / 1e6

    fig, axes = plt.subplots(1, 2, figsize=(W, 3.3),
                             gridspec_kw=dict(width_ratios=[1.12, 1], wspace=.32))
    ax = axes[0]
    xx = np.arange(4)
    ax.bar(xx, plan, .56, label="计划购电费", color=S.PLAN, alpha=.9, lw=0)
    ax.bar(xx, emg, .56, bottom=plan, label="紧急购电费", color=S.EMERG, alpha=.92, lw=0)
    for i in range(4):
        ax.text(i, plan[i] + emg[i] + .35, f"{plan[i]+emg[i]:.2f}", ha="center",
                fontsize=7.5, color=S.INK)
    ax.set_xticks(xx); ax.set_xticklabels(names, fontsize=7)
    ax.set_ylabel("费用（百万元）"); ax.set_ylim(0, max(plan + emg) * 1.22)
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1.02, 1, .08),
              mode="expand", borderaxespad=0)
    S.panel_title(ax, "")
    ax.set_title("(a) 各方案费用分解", loc="left", pad=22)
    S.despine(ax)

    ax = axes[1]
    z = np.load(C.CACHE / "p2.npz")
    mo = DATES.month
    months = range(2, 13)
    md = [z["cost"][mo == m].sum() / 1e6 for m in months]
    em = [(z["emg"][mo == m] * PFIX[mo == m]).sum() * C.K_EMERGENCY / 1e6 for m in months]
    ax.bar(months, md, .64, color=S.PLAN, alpha=.88, lw=0, label="月度总费用")
    ax.bar(months, em, .64, color=S.EMERG, alpha=.92, lw=0, label="其中紧急购电费")
    ax.set_xticks(list(months)); ax.set_xticklabels(list(months), fontsize=7)
    ax.set_xlabel("月"); ax.set_ylabel("费用（百万元）")
    ax.set_ylim(0, max(md) * 1.30)
    ax.legend(ncol=1, loc="upper right", fontsize=7)
    S.panel_title(ax, "(b) 本文策略 2–12 月费用构成")
    S.despine(ax)
    save(fig, "fig05_p2_compare.pdf")


def fig06():
    js = json.load(open(C.CACHE / "p3_summary.json", encoding="utf-8"))
    rows = js["variants"]
    lab = ["不调整", "+6:00", "+12:00", "+18:00"]
    base = np.array([r["base_fee"] for r in rows]) / 1e6
    dfl = np.array([r["default_fee"] for r in rows]) / 1e6
    exc = np.array([r["excess_fee"] for r in rows]) / 1e6
    emg = np.array([r["emg_fee"] for r in rows]) / 1e6
    tot = np.array([r["total"] for r in rows]) / 1e6

    fig, axes = plt.subplots(1, 2, figsize=(W, 3.5), gridspec_kw=dict(wspace=.34))
    ax = axes[0]
    xx = np.arange(4); bot = np.zeros(4)
    for v, c_, n in ((base, S.PLAN, "基准购电费"), (dfl, S.SUBINK, "违约费（0.5×）"),
                     (exc, S.ADJ, "超额费（1.5×）"), (emg, S.EMERG, "紧急购电费（5×）")):
        ax.bar(xx, v, .58, bottom=bot, label=n, color=c_, alpha=.9,
               lw=.4, edgecolor="white")
        bot += v
    for i in range(4):
        ax.text(i, tot[i] + .55, f"{tot[i]:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(xx); ax.set_xticklabels(lab, fontsize=7.5)
    ax.set_ylabel("费用（百万元）"); ax.set_ylim(0, tot.max() * 1.30)
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1.02, 1, .14),
              mode="expand", borderaxespad=0, fontsize=7)
    ax.set_title("(a) 逐步引入调整时刻的费用分解", loc="left", pad=30)
    S.despine(ax)

    ax = axes[1]
    inc = (tot[0] - tot) * 1e6 / 1e4
    step = np.diff(np.r_[0, inc])
    ax.bar(xx, step, .42, color=S.CHARGE, alpha=.26, lw=0, label="单步增量")
    ax.plot(xx, inc, "o-", color=S.CHARGE, lw=1.7, ms=5, label="累计节省")
    for i in range(4):
        ax.annotate(f"{inc[i]:.1f}", (xx[i], inc[i]), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=7.5, color=S.CHARGE)
    ax.set_xticks(xx); ax.set_xticklabels(lab, fontsize=7.5)
    ax.set_ylabel("相对不调整的节省（万元）")
    ax.set_ylim(0, inc.max() * 1.32)
    ax.legend(ncol=2, loc="upper left", fontsize=7)
    ax.set_title("(b) 收益集中在 6:00", loc="left", pad=30)
    S.despine(ax)
    save(fig, "fig06_p3_adjust.pdf")


def fig07():
    j2 = json.load(open(C.CACHE / "p2_summary.json", encoding="utf-8"))
    j3 = json.load(open(C.CACHE / "p3_summary.json", encoding="utf-8"))
    j4 = json.load(open(C.CACHE / "p4_summary.json", encoding="utf-8"))

    fig = plt.figure(figsize=(W, 5.3))
    gs = fig.add_gridspec(2, 2, hspace=0.66, wspace=0.32, height_ratios=[1, 0.92])

    ax = fig.add_subplot(gs[0, 0])
    ax.plot(D["price1"], color=S.PRICE, lw=1.5, label="固定电价")
    q1, q5, q9 = (np.percentile(PVOL, 10, axis=0), np.percentile(PVOL, 50, axis=0),
                  np.percentile(PVOL, 90, axis=0))
    ax.plot(q5, color=S.PLAN, lw=1.4, label="波动电价中位数")
    ax.fill_between(range(C.T), q1, q9, color=S.PLAN, alpha=.16, lw=0, label="10–90 分位")
    S.hour_axis(ax, step=36); ax.set_ylabel("元/kWh"); ax.set_ylim(0, 1.75)
    ax.legend(ncol=1, loc="upper left", fontsize=7)
    S.panel_title(ax, "(a) 两种电价的日内形态")
    S.despine(ax)

    ax = fig.add_subplot(gs[0, 1])
    q2f = [r for r in j2["compare"] if r["tag"].startswith("两阶段")][0]["total"] / 1e6
    q2v = [r for r in j4["q2"] if r["tag"].startswith("两阶段")][0]["total"] / 1e6
    q3f = [r for r in j3["variants"] if "全部" in r["tag"]][0]["total"] / 1e6
    q3v = [r for r in j4["q3"] if "全部" in r["tag"]][0]["total"] / 1e6
    xx = np.arange(2); wd = .30
    ax.bar(xx - wd/2, [q2f, q3f], wd, label="固定电价", color=S.PRICE, alpha=.88, lw=0)
    ax.bar(xx + wd/2, [q2v, q3v], wd, label="波动电价", color=S.PLAN, alpha=.88, lw=0)
    for i, (a_, b_) in enumerate([(q2f, q2v), (q3f, q3v)]):
        ax.text(i - wd/2, a_ + .35, f"{a_:.2f}", ha="center", fontsize=7)
        ax.text(i + wd/2, b_ + .35, f"{b_:.2f}", ha="center", fontsize=7)
    ax.set_xticks(xx)
    ax.set_xticklabels(["问题2 口径\n两阶段随机规划", "问题3 口径\n滚动调整"], fontsize=7)
    ax.set_ylabel("费用（百万元）"); ax.set_ylim(0, max(q2f, q2v) * 1.26)
    ax.legend(ncol=2, loc="upper center", fontsize=7)
    S.panel_title(ax, "(b) 波动电价下的费用")
    S.despine(ax)

    ax = fig.add_subplot(gs[1, :])
    lab = ["不调整", "+6:00", "+12:00", "+18:00"]
    tv = np.array([r["total"] for r in j4["q3"]]) / 1e6
    tf = np.array([r["total"] for r in j3["variants"]]) / 1e6
    ax.plot(range(4), (tv[0] - tv) * 100, "o-", color=S.DISCH, lw=1.7, ms=5,
            label="波动电价")
    ax.plot(range(4), (tf[0] - tf) * 100, "s--", color=S.CHARGE, lw=1.5, ms=4.5,
            label="固定电价")
    for i in range(4):
        ax.annotate(f"{(tv[0]-tv)[i]*100:.1f}", (i, (tv[0]-tv)[i]*100),
                    textcoords="offset points", xytext=(0, 8), ha="center",
                    fontsize=7, color=S.DISCH)
    ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=7.5)
    ax.set_xlim(-.3, 3.3)
    ax.set_ylabel("调整带来的累计节省（万元）")
    ax.set_ylim(0, max((tv[0]-tv)*100) * 1.32)
    ax.legend(ncol=2, loc="upper left", fontsize=7)
    S.panel_title(ax, "(c) 波动电价放大了调整的价值")
    S.despine(ax)
    save(fig, "fig07_p4_price.pdf")


def fig08():
    z2 = np.load(C.CACHE / "p2.npz"); z3 = np.load(C.CACHE / "p3.npz")
    w0 = int(np.flatnonzero(DATES >= pd.Timestamp(C.REPORT_START))[0])
    mstart = [int(np.flatnonzero(DATES.month == m)[0]) for m in range(2, 13)]

    def month_axis(ax):
        ax.set_xticks(mstart)
        ax.set_xticklabels([f"{m}月" for m in range(2, 13)], fontsize=7)
        ax.set_xlim(w0, 365)

    fig = plt.figure(figsize=(W, 5.0))
    gs = fig.add_gridspec(2, 2, hspace=.45, wspace=.03,
                          height_ratios=[1.15, 1], width_ratios=[1, .022])
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])]
    cax = fig.add_subplot(gs[0, 1])

    ax = axes[0]
    soc = np.zeros((365, C.T)); S0 = C.E_INIT
    for k in range(365):
        s = S0
        for t in range(C.T):
            s = s + C.ETA_C * z3["ch"][k, t] - z3["dis"][k, t] / C.ETA_D
            soc[k, t] = s
        S0 = s
    im = ax.imshow(soc[w0:].T, aspect="auto", origin="lower", cmap="viridis",
                   extent=[w0, 365, 0, 144], vmin=C.E_LO, vmax=C.E_HI)
    ax.set_yticks([23, 47, 71, 95, 119, 143])
    ax.set_yticklabels(["4:00", "8:00", "12:00", "16:00", "20:00", "24:00"])
    month_axis(ax)
    S.panel_title(ax, "(a) 问题三 储电量运行轨迹")
    ax.grid(False)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("kWh", fontsize=7); cb.ax.tick_params(labelsize=7)

    ax = axes[1]
    x = np.arange(w0, 365)
    e2 = z2["emg"].sum(1)[w0:]; e3 = z3["emg"].sum(1)[w0:]
    ax.fill_between(x, 0, e2 / 1000, color=S.EMERG, alpha=.35, lw=0, label="问题二")
    ax.plot(x, e3 / 1000, color=S.PLAN, lw=.9, label="问题三（滚动调整）")
    month_axis(ax)
    ax.set_ylabel("日紧急购电量（MWh）")
    ax.legend(ncol=2, loc="upper right", fontsize=7)
    S.panel_title(ax, f"(b) 紧急购电：问题二 {int((e2 > 1e-6).sum())} 天 / "
                      f"问题三 {int((e3 > 1e-6).sum())} 天")
    S.despine(ax)
    save(fig, "fig08_year_operation.pdf")


def fig09():
    zP = np.load(C.CACHE / "p1.npz")
    zR = np.load(C.CACHE / "p1_alt.npz")
    js = json.load(open(C.CACHE / "p1_tables.json", encoding="utf-8"))
    sens = [r for r in js["sensitivity"] if r["cost"] is not None]
    s0 = np.array([r["S0"] for r in sens]); cc = np.array([r["cost"] for r in sens])
    cP, cR = js["primary"]["cost"], js["relaxed"]["cost"]
    sP, sR = float(zP["S"][0]), float(zR["S"][0])

    fig, axes = plt.subplots(1, 2, figsize=(W, 3.1),
                             gridspec_kw=dict(width_ratios=[1.15, 1], wspace=.30))

    ax = axes[0]
    t = np.arange(C.T + 1)
    ax.plot(t, zP["S"], color=S.PLAN, lw=1.6, label=f"正解（{sP:.0f}）")
    ax.plot(t, zR["S"], color=S.PRICE, lw=1.3, ls="--", label=f"首尾自由的解（{sR:.0f}）")
    ax.axhline(C.E_LO, color=S.EMERG, lw=.7, ls=":")
    ax.axhline(C.E_HI, color=S.EMERG, lw=.7, ls=":")
    ax.scatter([0, C.T], [sP, zP["S"][-1]], s=14, color=S.PLAN, zorder=5)
    ax.scatter([0, C.T], [sR, zR["S"][-1]], s=14, color=S.PRICE, zorder=5)
    S.hour_axis(ax); ax.set_ylabel("储电量（kWh）"); ax.set_ylim(-200, 12400)
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1.02), borderaxespad=0, fontsize=7,
              columnspacing=0.8, handlelength=1.4)
    ax.set_title("(a) 两解的储电量轨迹", loc="left", pad=20)
    S.despine(ax)

    ax = axes[1]
    ylo = cc.min() - 12
    ax.plot(s0, cc, color=S.SUBINK, lw=1.3)
    ax.fill_between(s0, cR, cc, color=S.PRICE, alpha=.10, lw=0)
    ax.plot([sR, sR], [ylo, cR], color=S.PRICE, lw=.9, ls="--")
    ax.scatter([sP], [cP], s=30, color=S.PLAN, zorder=6, marker="s",
               label=f"正解 $S_0$=6000   {cP:,.2f} 元")
    ax.scatter([sR], [cR], s=34, color=S.PRICE, zorder=6,
               label=f"最低点 $S_0$={sR:.0f}   {cR:,.2f} 元")
    ax.annotate(f"高 {cP-cR:.2f} 元\n（{(cP-cR)/cP*100:.3f}%）", xy=(sP, cP),
                xytext=(6400, cP + 36), fontsize=7, color=S.INK, ha="left",
                arrowprops=dict(arrowstyle="->", color=S.SUBINK, lw=.7))
    ax.set_xlabel("强制的首尾储电量 $S_0=S_T$（kWh）")
    ax.set_ylabel("全天购电费（元）")
    ticks = [1200, 3600, 6000, sR, 10800]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{v:.0f}" for v in ticks], fontsize=7)
    ax.get_xticklabels()[3].set_color(S.PRICE)
    ax.legend(loc="upper center", fontsize=7)
    ax.set_ylim(ylo, cc.max() + 30); ax.set_xlim(1000, 11000)
    ax.set_title(f"(b) 首尾自由的解：最低点在 {sR:.0f} kWh", loc="left", pad=20)
    S.despine(ax)
    save(fig, "fig09_p1_ambiguity.pdf")


# ============================================================ 示意图公用
TB, IB, MB, OB = "#E7E0F2", "#DAE8F2", "#F7E7CE", "#E0EEDB"
TE, IE, ME, OE = S.DISCH, S.PLAN, S.PRICE, S.CHARGE


def _canvas(figh):
    fig = plt.figure(figsize=(W, figh))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, figh); ax.axis("off")
    return fig, ax


def _box(ax, x, y, w, h, txt, fc, ec, fs=7.0, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.05",
                                fc=fc, ec=ec, lw=0.85))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs,
            color=S.INK, fontweight="bold" if bold else "normal", linespacing=1.55)


def _arrow(ax, x0, y0, x1, y1, lw=0.9):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=S.SUBINK, lw=lw, mutation_scale=8))


def _diamond(ax, cx, cy, w, h, txt, fs=6.6):
    ax.add_patch(Polygon([(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)],
                         closed=True, fc="#FBEFD8", ec=S.PRICE, lw=0.85))
    ax.text(cx, cy, txt, ha="center", va="center", fontsize=fs, color=S.INK, linespacing=1.5)


def fig00():
    """总体求解框架：问题一在上，问题二/三并列，二者共同汇入问题四。"""
    PANEL = [
        dict(x=1.46, w=3.30, title="问题一｜确定性基准", info="信息：当日源荷与电价已知",
             rows=["附件 1 典型日的电价、负载与光伏", "确定性线性规划与对偶分析",
                   "阈值型策略与不动作带"]),
        dict(x=0.04, w=2.66, title="问题二｜两阶段随机规划", info="信息：仅 $k$ 日之前的历史",
             rows=["历史负载与光伏的周周期、季节性", "情景生成与两阶段随机规划",
                   "日前承诺购电量与因果贪心追索"]),
        dict(x=3.52, w=2.66, title="问题三｜滚动调整", info="信息：增加预报与日内实测",
             rows=["附件 3 光伏预报与日内观测偏差", "预报融合与不调整带判定",
                   "6/12/18:00 调整量与预报价值"]),
        dict(x=1.46, w=3.30, title="问题四｜波动电价重估", info="信息：价格改为逐时段波动",
             rows=["附件 4 全年逐时段波动电价", "价格形态分解与问题二、三复算",
                   "费用上升归因与储能容量饱和"]),
    ]
    BH, BG, TH, PAD, GAP = 0.36, 0.115, 0.36, 0.10, 0.44
    PANH = TH + 3 * BH + 3 * BG + 2 * PAD        # 标题下方也有一个 BG，共 3 个间隙
    assert abs(PANH - (2 * PAD + TH + 3 * (BG + BH))) < 1e-12
    figh = 3 * PANH + 2 * GAP + 0.06
    fig, ax = _canvas(figh)
    ytier = [figh - 0.03 - PANH, figh - 0.03 - 2 * PANH - GAP, figh - 0.03 - 3 * PANH - 2 * GAP]
    tier = [0, 1, 1, 2]
    for k, pn in enumerate(PANEL):
        y = ytier[tier[k]]
        ax.add_patch(Rectangle((pn["x"], y), pn["w"], PANH, fill=False, ec=S.SUBINK,
                               lw=0.85, ls=(0, (4.5, 2.8))))
        cx = pn["x"] + pn["w"] / 2
        ax.add_patch(FancyBboxPatch((pn["x"] + PAD, y + PANH - PAD - TH), pn["w"] - 2 * PAD, TH,
                                    boxstyle="round,pad=0.008,rounding_size=0.05",
                                    fc=TB, ec=TE, lw=0.9))
        ax.text(cx, y + PANH - PAD - TH / 2, pn["title"], ha="center", va="center",
                fontsize=9.0, fontweight="bold", color=S.INK)
        yy = y + PANH - PAD - TH - BG
        for t, fc, ec in zip(pn["rows"], (IB, MB, OB), (IE, ME, OE)):
            _box(ax, pn["x"] + PAD + 0.06, yy - BH, pn["w"] - 2 * PAD - 0.12, BH, t, fc, ec, fs=7.4)
            if t != pn["rows"][-1]:
                _arrow(ax, cx, yy - BH - 0.006, cx, yy - BH - BG + 0.006)
            yy -= BH + BG

    def big(x0, y0, dx, dy, lab, lx, ly, ha="left"):
        ax.add_patch(FancyArrow(x0, y0, dx, dy, width=0.115, head_width=0.28,
                                head_length=0.13, fc="#CBE0C2", ec="none",
                                length_includes_head=True))
        ax.text(lx, ly, lab, ha=ha, va="center", fontsize=6.7, color=S.SUBINK)

    t1, t2, t3 = ytier
    big(3.11, t1 - 0.02, -1.62, -(GAP - 0.14), "引入不确定性", 3.22, t1 - GAP / 2, "left")
    ax.add_patch(FancyArrow(2.78, t2 + PANH / 2 - 0.12, 0.66, 0, width=0.115, head_width=0.28,
                            head_length=0.14, fc="#CBE0C2", ec="none", length_includes_head=True))
    ax.text(3.11, t2 + PANH / 2 + 0.16, "引入日内预报", ha="center", va="center",
            fontsize=6.8, color=S.SUBINK)
    big(1.40, t2 - 0.02, 0.94, -(GAP - 0.14), "波动电价重算", 1.26, t2 - GAP / 2, "right")
    big(4.86, t2 - 0.02, -0.94, -(GAP - 0.14), "波动电价重算", 5.00, t2 - GAP / 2, "left")
    fig.savefig(OUT / "fig00_framework.pdf", bbox_inches=None, pad_inches=0)
    plt.close(fig)


def fig10():
    """信息结构与决策时序。"""
    figh = 2.42
    fig, ax = _canvas(figh)
    L, R = 0.72, W - 0.30
    def X(h): return L + (R - L) * h / 24.0
    ybar, ytick = 1.44, 1.16
    for h in range(0, 25, 6):
        ax.plot([X(h), X(h)], [ytick, ybar + 0.62], color=S.GRID, lw=0.8, zorder=0)
        ax.text(X(h), ytick + 0.035, f"{h}:00", ha="center", va="bottom", fontsize=6.8, color=S.SUBINK)
    ax.plot([L, R], [ytick, ytick], color=S.SUBINK, lw=1.0)
    plans = [(0, "0:00  制定计划 $q_t$", IB, IE), (6, "6:00  调整 $a_t$", OB, OE),
             (12, "12:00  调整", OB, OE), (18, "18:00  调整", OB, OE)]
    hbar = 0.13
    for i, (h, lab, fc, ec) in enumerate(plans):
        y = ybar + 0.62 - (i + 1) * (hbar + 0.035)
        ax.add_patch(FancyBboxPatch((X(h), y), X(24) - X(h), hbar,
                                    boxstyle="round,pad=0.004,rounding_size=0.02",
                                    fc=fc, ec=ec, lw=0.8))
        ax.text(X(h) + 0.06, y + hbar / 2, lab, ha="left", va="center", fontsize=6.6, color=S.INK)
    ax.text(L - 0.06, ybar + 0.34, "决策\n覆盖窗口", ha="right", va="center",
            fontsize=6.6, color=S.SUBINK, linespacing=1.5)
    info = [(0, "仅 $k$ 日前历史\n+ 0:00 官方预报"), (6, "6:00 预报\n+ 0--6 时实测偏差"),
            (12, "12:00 预报\n+ 0--12 时实测偏差"), (18, "18:00 预报\n+ 0--18 时实测偏差")]
    for h, t in info:
        ax.annotate("", xy=(X(h), ytick), xytext=(X(h), 0.80),
                    arrowprops=dict(arrowstyle="-|>", color=S.PLAN, lw=0.9, mutation_scale=8))
        ax.text(X(h) + 0.05, 0.66, t, ha="left", va="center", fontsize=6.2,
                color=S.PLAN, linespacing=1.5)
    ax.add_patch(FancyBboxPatch((L, 0.14), R - L, 0.24,
                                boxstyle="round,pad=0.006,rounding_size=0.03",
                                fc="#F3F5F7", ec=S.SUBINK, lw=0.8, ls=(0, (3, 2))))
    ax.text((L + R) / 2, 0.26,
            "实时层（逐 10 分钟）：因果贪心追索——缺口先放电、不足者按 5 倍电价紧急购电；富余先充电、装不下则弃光",
            ha="center", va="center", fontsize=6.4, color=S.INK)
    ax.text(L - 0.06, 0.72, "信息到达", ha="right", va="center", fontsize=6.6, color=S.SUBINK)
    ax.text(L - 0.06, 0.26, "实时执行", ha="right", va="center", fontsize=6.6, color=S.SUBINK)
    fig.savefig(OUT / "fig10_infotime.pdf", bbox_inches=None, pad_inches=0)
    plt.close(fig)


def fig11():
    """求解流程：(a) 问题二两阶段；(b) 问题三滚动调整。"""
    figh = 3.62
    fig, ax = _canvas(figh)
    bw, bh, gap = 2.62, 0.34, 0.175
    for k, (x0, title) in enumerate([(0.22, "(a) 问题二：两阶段随机规划"),
                                     (W / 2 + 0.14, "(b) 问题三：滚动调整")]):
        ax.text(x0, figh - 0.14, title, ha="left", va="center", fontsize=7.6,
                fontweight="bold", color=S.INK)
    y = figh - 0.44
    left = [("$k$ 日之前的历史负载与光伏", IB, IE), ("同星期几 / 短窗指数加权点预测", MB, ME),
            ("整日残差重采样 $\\rightarrow$ $N{=}20$ 情景", MB, ME),
            ("一阶段线性规划：求承诺量 $x_t$", MB, ME),
            ("实时因果贪心追索（逐 10 分钟）", OB, OE), ("按 1 倍 / 5 倍电价结算", OB, OE)]
    yy = y
    for t, fc, ec in left:
        _box(ax, 0.22, yy - bh, bw, bh, t, fc, ec, fs=6.8)
        if t != left[-1][0]:
            _arrow(ax, 0.22 + bw / 2, yy - bh - 0.012, 0.22 + bw / 2, yy - bh - gap + 0.012)
        yy -= bh + gap
    x0 = W / 2 + 0.14
    yy = y
    _box(ax, x0, yy - bh, bw, bh, "0:00 计划 $q_t$（问题二模型）", IB, IE, fs=6.8); yy -= bh + gap
    _arrow(ax, x0 + bw / 2, yy + gap - 0.012, x0 + bw / 2, yy + 0.012)
    _box(ax, x0, yy - bh, bw, bh, "$h\\in\\{6,12,18\\}$：融合预报 + 日内实测", MB, ME, fs=6.8); yy -= bh + gap
    _arrow(ax, x0 + bw / 2, yy + gap - 0.012, x0 + bw / 2, yy + 0.012)
    _box(ax, x0, yy - bh, bw, bh, "对剩余时段求解调整线性规划", MB, ME, fs=6.8); yy -= bh + 0.10
    dy = 0.50
    _diamond(ax, x0 + bw / 2, yy - dy / 2, 2.30, dy,
             "能量边际价值 $\\nu$ 是否越出\n不调整带 $[0.5p_t,\\,1.5p_t]$ ?", fs=6.5)
    _arrow(ax, x0 + bw / 2, yy - 0.012, x0 + bw / 2, yy - 0.012)
    yy -= dy + 0.14
    _box(ax, x0, yy - bh, 1.20, bh, "是：更新 $a_t$", OB, OE, fs=6.8)
    _box(ax, x0 + 1.42, yy - bh, 1.20, bh, "否：保持 $q_t$", "#EFEFEF", S.SUBINK, fs=6.8)
    ax.annotate("", xy=(x0 + 0.60, yy), xytext=(x0 + bw / 2 - 0.55, yy + 0.13),
                arrowprops=dict(arrowstyle="-|>", color=S.SUBINK, lw=0.9, mutation_scale=8))
    ax.annotate("", xy=(x0 + 2.02, yy), xytext=(x0 + bw / 2 + 0.55, yy + 0.13),
                arrowprops=dict(arrowstyle="-|>", color=S.SUBINK, lw=0.9, mutation_scale=8))
    yy -= bh + gap
    _box(ax, x0, yy - bh, bw, bh, "按 0.5 / 1 / 1.5 / 5 倍电价结算", OB, OE, fs=6.8)
    ytop_h = y - bh - gap - bh / 2
    xr = x0 + bw + 0.13
    ax.plot([x0 + bw + 0.02, xr, xr, x0 + bw + 0.02],
            [yy + bh + gap + 0.17, yy + bh + gap + 0.17, ytop_h, ytop_h],
            color=S.SUBINK, lw=0.8, ls=(0, (3, 2)), clip_on=False)
    ax.annotate("", xy=(x0 + bw + 0.012, ytop_h), xytext=(x0 + bw + 0.10, ytop_h),
                arrowprops=dict(arrowstyle="-|>", color=S.SUBINK, lw=0.8, mutation_scale=7))
    ax.text(xr - 0.06, yy + bh + gap + 0.24, "下一时刻 $h$", ha="right", va="bottom",
            fontsize=6.0, color=S.SUBINK)
    _arrow(ax, x0 + 0.60, yy + gap - 0.012, x0 + 0.60, yy + 0.012)
    _arrow(ax, x0 + 2.02, yy + gap - 0.012, x0 + 2.02, yy + 0.012)
    fig.savefig(OUT / "fig11_algoflow.pdf", bbox_inches=None, pad_inches=0)
    plt.close(fig)


def fig12():
    """两条结构性质的示意：(a) 阈值型策略的不动作带；(b) 非对称结算的不调整带。"""
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.05), gridspec_kw=dict(wspace=.26))
    nu, ec, ed = 0.5317, C.ETA_C, C.ETA_D
    lo, hi = ec * nu, nu / ed
    ax = axes[0]
    ax.set_xlim(0.34, 0.76); ax.set_ylim(0, 1)
    ax.axhspan(0.34, 0.66, xmin=(lo - 0.34) / 0.42, xmax=(hi - 0.34) / 0.42,
               color=S.BAND, lw=0)
    ax.annotate("", xy=(0.755, 0.5), xytext=(0.345, 0.5),
                arrowprops=dict(arrowstyle="-|>", color=S.SUBINK, lw=1.0))
    for v, t, col in ((lo, r"$\eta_c\nu_t$", S.CHARGE), (hi, r"$\nu_t/\eta_d$", S.DISCH)):
        ax.plot([v, v], [0.30, 0.70], color=col, lw=1.4)
        ax.text(v, 0.24, t, ha="center", va="top", fontsize=8, color=col)
        ax.text(v, 0.735, f"{v:.3f}", ha="center", va="bottom", fontsize=6.6, color=col)
    ax.text((0.34 + lo) / 2, 0.5, "充电", ha="center", va="center", fontsize=8, color=S.CHARGE)
    ax.text((lo + hi) / 2, 0.5, "不动作", ha="center", va="center", fontsize=7.6, color=S.SUBINK)
    ax.text((hi + 0.76) / 2, 0.5, "放电", ha="center", va="center", fontsize=8, color=S.DISCH)
    ax.annotate("", xy=(hi, 0.86), xytext=(lo, 0.86),
                arrowprops=dict(arrowstyle="<|-|>", color=S.INK, lw=0.8, mutation_scale=7))
    ax.text((lo + hi) / 2, 0.90, r"带宽 $\nu_t(1/\eta_d-\eta_c)=0.2111\,\nu_t$",
            ha="center", va="bottom", fontsize=6.8, color=S.INK)
    ax.text(0.55, 0.045, r"母线边际电价 $\mu_t$（元/kWh）", ha="center", va="bottom",
            fontsize=7.6, color=S.INK, transform=ax.transData)
    ax.set_yticks([]); ax.set_xticks([])
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(False)
    S.panel_title(ax, "(a) 定理 1：充放电的不动作带")

    ax = axes[1]
    q, p = 1.0, 1.0
    a = np.linspace(0.15, 1.85, 400)
    Cc = np.where(a <= q, p * a + 0.5 * p * (q - a), p * q + 1.5 * p * (a - q))
    ax.plot(a, Cc, color=S.PLAN, lw=1.8)
    ax.plot([q], [p * q], "o", ms=4.5, color=S.EMERG, zorder=5)
    for k, x1, lab, col in ((0.5, 0.55, r"斜率 $0.5p_t$", S.CHARGE),
                            (1.5, 1.50, r"斜率 $1.5p_t$", S.EMERG)):
        ax.text(x1, 0.5 + 0.5 * x1 if k == 0.5 else 1.5 * x1 - 0.5, lab,
                fontsize=7, color=col,
                ha="right" if k == 0.5 else "left",
                va="bottom" if k == 0.5 else "top")
    for sl, xa, xb in ((0.5, 0.62, 0.92), (1.5, 1.08, 1.38)):
        y0 = (0.5 + 0.5 * xa) if sl == 0.5 else (1.5 * xa - 0.5)
        y1 = (0.5 + 0.5 * xb) if sl == 0.5 else (1.5 * xb - 0.5)
        ax.plot([xa, xb], [y0, y1], color=(S.CHARGE if sl == 0.5 else S.EMERG), lw=2.6, alpha=.35)
    ax.axvline(q, color=S.SUBINK, lw=0.7, ls=":")
    ax.text(q, 0.30, r"计划量 $q_t$", ha="center", va="bottom", fontsize=7, color=S.SUBINK)
    ax.annotate(r"次梯度区间 $[0.5p_t,\,1.5p_t]$" "\n" r"$\nu$ 落入其中则不调整",
                xy=(q, p * q), xytext=(0.30, 1.62), fontsize=6.8, color=S.INK,
                arrowprops=dict(arrowstyle="->", color=S.SUBINK, lw=.7), linespacing=1.5)
    ax.set_xlabel(r"实际提取量 $a_t$"); ax.set_ylabel(r"结算费用 $C(a_t)$")
    ax.set_xticks([q]); ax.set_xticklabels([r"$q_t$"]); ax.set_yticks([])
    ax.set_xlim(0.15, 1.85); ax.set_ylim(0.28, 2.1)
    S.despine(ax)
    S.panel_title(ax, "(b) 定理 2：调整量的不调整带")
    save(fig, "fig12_bands.pdf")


def fig13():
    """问题三信息源消融的 2x2 全因子。"""
    d = json.load(open(C.CACHE / "ablation.json", encoding="utf-8"))["variants"]
    g = {k: d[k]["total"] for k in d}
    B, Cv, D, E = (g["B 仅重优化"], g["C 重优化+官方光伏预报"],
                   g["D 重优化+负荷观测更新"], g["E 全部（本文策略）"])
    A = g["A 不调整"]
    figh = 2.62
    fig, ax = _canvas(figh)
    bw, bh = 1.72, 0.62
    x1, x2 = 1.62, 4.02
    y2, y1 = figh - 0.92, figh - 2.00
    cells = [(x1, y2, "B  仅重优化", B), (x2, y2, "C  + 官方预报", Cv),
             (x1, y1, "D  + 负荷观测", D), (x2, y1, "E  全部（本文）", E)]
    best = min(B, Cv, D, E)
    for x, y, lab, v in cells:
        fc = OB if v == best else "#F4F6F8"
        _box(ax, x, y, bw, bh, f"{lab}\n{v:,.0f} 元", fc, OE if v == best else S.SUBINK, fs=7.2)
    def dlt(v0, v1):
        d0 = v1 - v0
        return (f"{d0:+,.0f}", S.CHARGE if d0 < 0 else S.EMERG)
    for (xa, ya, xb, yb, v0, v1, horiz) in [
            (x1 + bw, y2 + bh / 2, x2, y2 + bh / 2, B, Cv, True),
            (x1 + bw, y1 + bh / 2, x2, y1 + bh / 2, D, E, True),
            (x1 + bw / 2, y2, x1 + bw / 2, y1 + bh, B, D, False),
            (x2 + bw / 2, y2, x2 + bw / 2, y1 + bh, Cv, E, False)]:
        _arrow(ax, xa + 0.012, ya, xb - 0.012 if horiz else xb, yb + 0.012)
        t, col = dlt(v0, v1)
        if horiz:
            ax.text((xa + xb) / 2, ya + 0.07, t, ha="center", va="bottom", fontsize=6.8, color=col)
        else:
            ax.text(xa + 0.05, (ya + yb) / 2, t, ha="left", va="center", fontsize=6.8, color=col)
    ax.text(x1 + bw / 2, y2 + bh + 0.14, "官方光伏预报：关", ha="center", va="bottom",
            fontsize=7.0, color=S.SUBINK)
    ax.text(x2 + bw / 2, y2 + bh + 0.14, "官方光伏预报：开", ha="center", va="bottom",
            fontsize=7.0, color=S.SUBINK)
    ax.text(x1 - 0.10, y2 + bh / 2, "负荷观测\n更新：关", ha="right", va="center",
            fontsize=7.0, color=S.SUBINK, linespacing=1.5)
    ax.text(x1 - 0.10, y1 + bh / 2, "负荷观测\n更新：开", ha="right", va="center",
            fontsize=7.0, color=S.SUBINK, linespacing=1.5)
    inter = (E - Cv) - (D - B)
    ax.text(W / 2, 0.30,
            f"交互项 $(E-C)-(D-B) = {inter:+,.0f}$ 元：负荷观测须与官方预报同时启用才产生收益",
            ha="center", va="center", fontsize=7.0, color=S.INK)
    ax.text(W / 2, 0.06, f"参照：A 完全不调整 {A:,.0f} 元", ha="center", va="center",
            fontsize=6.6, color=S.SUBINK)
    fig.savefig(OUT / "fig13_ablation.pdf", bbox_inches=None, pad_inches=0)
    plt.close(fig)


if __name__ == "__main__":
    print("生成插图 ->", OUT)
    for f in (fig00, fig10, fig11, fig12, fig13, fig01, fig02, fig03, fig04, fig05, fig06, fig07, fig08, fig09):
        f()
    print("完成")
