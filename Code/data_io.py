from __future__ import annotations

import numpy as np
import pandas as pd
import openpyxl

import config as C


def _to_date(v) -> pd.Timestamp:
    return pd.Timestamp(v).normalize()


def load_all(force: bool = False) -> dict:
    cache = C.CACHE / "data.npz"
    if cache.exists() and not force:
        z = np.load(cache, allow_pickle=True)
        d = {k: z[k] for k in z.files}
        d["dates"] = pd.to_datetime(d["dates"])
        return d

    a1 = pd.read_excel(C.ATTACH / "附件1.xlsx", sheet_name="Sheet1")
    assert len(a1) == C.T, f"附件1 行数 {len(a1)} != {C.T}"
    price1 = a1.iloc[:, 1].astype(float).to_numpy()
    load1 = a1.iloc[:, 2].astype(float).to_numpy()
    pv1 = a1.iloc[:, 3].astype(float).to_numpy()

    l2 = pd.read_excel(C.ATTACH / "附件2.xlsx", sheet_name="小区负载")
    p2 = pd.read_excel(C.ATTACH / "附件2.xlsx", sheet_name="光伏发电实际功率")
    dates = pd.to_datetime(l2.iloc[:, 0]).dt.normalize()
    load = l2.iloc[:, 1:].astype(float).to_numpy()
    pv = p2.iloc[:, 1:].astype(float).to_numpy()
    assert load.shape == (365, C.T), load.shape
    assert pv.shape == (365, C.T), pv.shape
    assert (pd.to_datetime(p2.iloc[:, 0]).dt.normalize() == dates).all()

    a4 = pd.read_excel(C.ATTACH / "附件4.xlsx", sheet_name="Sheet1")
    price_v = a4.iloc[:, 1:].astype(float).to_numpy()
    assert price_v.shape == (365, C.T), price_v.shape
    assert (pd.to_datetime(a4.iloc[:, 0]).dt.normalize() == dates).all()

    a3 = pd.read_excel(C.ATTACH / "附件3.xlsx", sheet_name="Sheet1")
    a3.iloc[:, 0] = a3.iloc[:, 0].replace("", np.nan).ffill()
    fdate = pd.to_datetime(a3.iloc[:, 0]).dt.normalize()
    fhour = a3.iloc[:, 1].astype(str).str.split(":").str[0].astype(int)
    fvals = a3.iloc[:, 2:].astype(float).to_numpy()
    assert fvals.shape[1] == 24, fvals.shape

    fc = np.full((365, 4, 24), np.nan)
    dpos = {d: i for i, d in enumerate(dates)}
    hpos = {h: i for i, h in enumerate(C.FORECAST_HOURS)}
    for r in range(len(a3)):
        fc[dpos[fdate.iloc[r]], hpos[int(fhour.iloc[r])], :] = fvals[r]
    assert not np.isnan(fc).any(), "附件3 存在缺失的 (日期,预报时刻) 组合"

    out = dict(
        dates=dates.to_numpy(), price1=price1, load1=load1, pv1=pv1,
        load=load, pv=pv, price_v=price_v, fc=fc,
    )
    np.savez_compressed(cache, **out)
    out["dates"] = pd.to_datetime(out["dates"])
    return out


def price_fixed_matrix(n_days: int = 365) -> np.ndarray:
    d = load_all()
    return np.tile(d["price1"], (n_days, 1))


def forecast_to_slots(fc_day_issue: np.ndarray, issue_hour: int) -> np.ndarray:
    anchors_t, anchors_v = [], []
    for k in range(1, 25):
        h = issue_hour + k
        if h > 24:
            break
        anchors_t.append(6 * h - 1)
        anchors_v.append(fc_day_issue[k - 1])
    if not anchors_t:
        return np.full(C.T, np.nan)
    at = np.array(anchors_t, dtype=float)
    av = np.array(anchors_v, dtype=float)

    out = np.full(C.T, np.nan)
    t = np.arange(C.T, dtype=float)
    m = (t >= at[0]) & (t <= at[-1])
    out[m] = np.interp(t[m], at, av)
    lead = int(6 * issue_hour)
    if at[0] > lead:
        out[lead:int(at[0])] = av[0]
    return np.maximum(out, 0.0)


def _clone_template(name: str):
    import shutil
    src = C.TPL / name
    dst = C.RESULTS / name
    shutil.copyfile(src, dst)
    return openpyxl.load_workbook(dst), dst


def _clear_below_header(ws, keep_col1: bool = False):
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            if keep_col1 and cell.column == 1:
                continue
            cell.value = None


def write_result1(x: np.ndarray, ch: np.ndarray, dis: np.ndarray,
                  soc0: float, soc24: float) -> str:
    wb, dst = _clone_template("result1.xlsx")

    ws = wb["计划购电量"]
    for t in range(C.T):
        ws.cell(row=t + 2, column=1, value=C.slot_label(t))
        ws.cell(row=t + 2, column=2, value=float(x[t]))

    ws = wb["充放电量"]
    for i, (a, b) in enumerate(C.TABLE2_BLOCKS):
        sl = slice(a * C.SLOTS_PER_HOUR, b * C.SLOTS_PER_HOUR)
        ws.cell(row=i + 2, column=1, value=f"{a}:00-{b}:00")
        ws.cell(row=i + 2, column=2, value=float(ch[sl].sum()))
        ws.cell(row=i + 2, column=3, value=float(dis[sl].sum()))
    ws.cell(row=2, column=4, value="0:00")
    ws.cell(row=2, column=5, value=float(soc0))
    ws.cell(row=3, column=4, value="24:00")
    ws.cell(row=3, column=5, value=float(soc24))

    wb.save(dst)
    return str(dst)


def _write_daily_grid(ws, dates, mat, with_summary=None):
    for j in range(C.T):
        ws.cell(row=1, column=2 + j, value=C.slot_label(j))
    if with_summary is not None:
        ws.cell(row=1, column=2 + C.T, value="全天购电量")
        ws.cell(row=1, column=3 + C.T, value="全天购电费")
    for i, d in enumerate(dates):
        r = i + 2
        ws.cell(row=r, column=1, value=pd.Timestamp(d).to_pydatetime())
        for j in range(C.T):
            ws.cell(row=r, column=2 + j, value=float(mat[i, j]))
        if with_summary is not None:
            tot, fee = with_summary
            ws.cell(row=r, column=2 + C.T, value=float(tot[i]))
            ws.cell(row=r, column=3 + C.T, value=float(fee[i]))


def _write_soc_block(ws, dates, ch, dis, soc0, soc24):
    r = 2
    for i, d in enumerate(dates):
        for k, (a, b) in enumerate(C.TABLE2_BLOCKS):
            sl = slice(a * C.SLOTS_PER_HOUR, b * C.SLOTS_PER_HOUR)
            if k == 0:
                ws.cell(row=r, column=1, value=pd.Timestamp(d).to_pydatetime())
            ws.cell(row=r, column=2, value=f"{a}:00-{b}:00")
            ws.cell(row=r, column=3, value=float(ch[i, sl].sum()))
            ws.cell(row=r, column=4, value=float(dis[i, sl].sum()))
            if k == 0:
                ws.cell(row=r, column=5, value="0:00")
                ws.cell(row=r, column=6, value=float(soc0[i]))
            elif k == 1:
                ws.cell(row=r, column=5, value="24:00")
                ws.cell(row=r, column=6, value=float(soc24[i]))
            r += 1


def _write_emergency(ws, dates, emg):
    r = 2
    for i, d in enumerate(dates):
        pos = np.flatnonzero(emg[i] > 1e-9)
        first = True
        if len(pos) == 0:
            ws.cell(row=r, column=1, value=pd.Timestamp(d).to_pydatetime())
            ws.cell(row=r, column=2, value="无")
            ws.cell(row=r, column=3, value=0.0)
            r += 1
            continue
        runs, s = [], pos[0]
        for k in range(1, len(pos)):
            if pos[k] != pos[k - 1] + 1:
                runs.append((s, pos[k - 1]))
                s = pos[k]
        runs.append((s, pos[-1]))
        for (a, b) in runs:
            if first:
                ws.cell(row=r, column=1, value=pd.Timestamp(d).to_pydatetime())
                first = False
            lo = C.slot_label(a).split("-")[0]
            hi = C.slot_label(b).split("-")[1]
            ws.cell(row=r, column=2, value=f"{lo}-{hi}")
            ws.cell(row=r, column=3, value=float(emg[i, a:b + 1].sum()))
            r += 1


def write_result_multi(name: str, dates, plan, ch, dis, soc0, soc24, emg,
                       price, adjust=None) -> str:
    wb, dst = _clone_template(name)

    ws = wb["计划购电量"]
    _clear_below_header(ws)
    tot = plan.sum(axis=1)
    fee = (plan * price).sum(axis=1)
    _write_daily_grid(ws, dates, plan, with_summary=(tot, fee))

    if adjust is not None:
        ws = wb["调整购电量"]
        _clear_below_header(ws)
        tot_a = adjust.sum(axis=1)
        fee_a = (adjust * price).sum(axis=1)
        _write_daily_grid(ws, dates, adjust, with_summary=(tot_a, fee_a))

    ws = wb["充放电量"]
    _clear_below_header(ws)
    _write_soc_block(ws, dates, ch, dis, soc0, soc24)

    ws = wb["紧急购电量"]
    _clear_below_header(ws)
    _write_emergency(ws, dates, emg)

    wb.save(dst)
    return str(dst)


if __name__ == "__main__":
    d = load_all(force=True)
    print("dates      ", d["dates"][0].date(), "→", d["dates"][-1].date(), len(d["dates"]))
    print("price1     ", d["price1"].shape, f"{d['price1'].min():.4f}~{d['price1'].max():.4f} 元/kWh")
    print("load1      ", d["load1"].shape, f"{d['load1'].min():.1f}~{d['load1'].max():.1f} kW")
    print("pv1        ", d["pv1"].shape, f"{d['pv1'].min():.1f}~{d['pv1'].max():.1f} kW")
    print("load       ", d["load"].shape, f"{d['load'].min():.1f}~{d['load'].max():.1f} kW")
    print("pv         ", d["pv"].shape, f"{d['pv'].min():.1f}~{d['pv'].max():.1f} kW")
    print("price_v    ", d["price_v"].shape, f"{d['price_v'].min():.4f}~{d['price_v'].max():.4f}")
    print("fc         ", d["fc"].shape, f"{d['fc'].min():.1f}~{d['fc'].max():.1f}")
    print("单时段上限  ", f"{C.E_STEP_MAX:.4f} kWh")
    print("表1 slot idx", {s: C.slot_of_label(s) for s in C.TABLE1_SLOTS})
    print("slot_label  ", C.slot_label(0), "|", C.slot_label(59), "|", C.slot_label(143))
