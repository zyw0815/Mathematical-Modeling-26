import numpy as np, pandas as pd, openpyxl
import config as C, data_io as io

d = io.load_all()
load_all_ = d["load"] * C.DT; pv_all = d["pv"] * C.DT
dates = pd.DatetimeIndex(d["dates"])
fix = np.tile(d["price1"], (365, 1)); vol = d["price_v"]
ok_all = True

def chk(cond, msg):
    global ok_all
    print(("  [OK]   " if cond else "  [FAIL] ") + msg)
    if not cond: ok_all = False

print("=" * 80); print("result1.xlsx"); print("=" * 80)
wb = openpyxl.load_workbook(C.RESULTS / "result1.xlsx")
chk(set(wb.sheetnames) >= {"计划购电量", "充放电量"}, f"工作表 {wb.sheetnames}")
ws = wb["计划购电量"]
x = np.array([ws.cell(r+2, 2).value for r in range(C.T)], float)
lab = [ws.cell(r+2, 1).value for r in range(C.T)]
chk(len(x) == 144 and not np.isnan(x).any(), "144 个时段、无缺失")
chk(lab[0] == "0:10-0:20" and lab[-1] == "0:00+1-0:10+1", f"时段标签 {lab[0]} ... {lab[-1]}")
chk((x >= -1e-9).all(), "购电量非负")
ws = wb["充放电量"]
ch = np.array([ws.cell(r+2, 2).value for r in range(6)], float)
di = np.array([ws.cell(r+2, 3).value for r in range(6)], float)
s0, s24 = ws.cell(2, 5).value, ws.cell(3, 5).value
chk(abs(s0 - s24) < 1e-6, f"0:00 与 24:00 储电量相同: {s0:.2f} = {s24:.2f}")
chk(C.E_LO - 1e-6 <= s0 <= C.E_HI + 1e-6, f"储电量在 [1200,10800]: {s0:.1f}")
z = np.load(C.CACHE / "p1.npz")
bal = z["x"] + z["pv"] + z["d"] - z["c"] - z["load"]
chk(bal.min() > -1e-6, f"逐时段供电 >= 负载 (最小裕量 {bal.min():.2e})")
chk(abs(ch.sum() - z["c"].sum()) < 1e-6 and abs(di.sum() - z["d"].sum()) < 1e-6, "分块充放电量与明细一致")
chk((z["c"] <= C.E_STEP_MAX + 1e-6).all() and (z["d"] <= C.E_STEP_MAX + 1e-6).all(),
    f"单时段充放电量 <= {C.E_STEP_MAX:.2f} kWh")
chk(int(np.sum((z["c"] > 1e-6) & (z["d"] > 1e-6))) == 0, "无同时充放电时段")

for name, npz, pmat, has_adj in (("result2.xlsx", "p2.npz", fix, False),
                                 ("result3.xlsx", "p3.npz", fix, True),
                                 ("result4-2.xlsx", "p4.npz", vol, False),
                                 ("result4-3.xlsx", "p4.npz", vol, True)):
    print("=" * 80); print(name); print("=" * 80)
    wb = openpyxl.load_workbook(C.RESULTS / name)
    need = {"计划购电量", "充放电量", "紧急购电量"} | ({"调整购电量"} if has_adj else set())
    chk(set(wb.sheetnames) >= need, f"工作表 {wb.sheetnames}")

    ws = wb["计划购电量"]
    rows = [r for r in ws.iter_rows(min_row=2, values_only=True) if r[0] is not None]
    chk(len(rows) == 334, f"日期行数 {len(rows)} (应为 334)")
    chk(str(rows[0][0])[:10] == "2025-02-01" and str(rows[-1][0])[:10] == "2025-12-31",
        f"日期范围 {str(rows[0][0])[:10]} ~ {str(rows[-1][0])[:10]}")
    grid = np.array([[v for v in r[1:1+C.T]] for r in rows], float)
    chk(not np.isnan(grid).any(), "计划购电量无缺失")
    chk((grid >= -1e-9).all(), "计划购电量非负")
    hdr = [ws.cell(1, 2+j).value for j in range(C.T)]
    chk(hdr[0] == "0:10-0:20", f"列标签起始 {hdr[0]}")
    chk(ws.cell(1, 2+C.T).value == "全天购电量" and ws.cell(1, 3+C.T).value == "全天购电费",
        "含全天购电量/购电费两列")
    tot = np.array([r[1+C.T] for r in rows], float)
    chk(np.abs(tot - grid.sum(1)).max() < 1e-6, "全天购电量与逐段之和一致")

    z = np.load(C.CACHE / npz)
    pre = "q3_" if (name == "result4-3.xlsx") else ("q2_" if name == "result4-2.xlsx" else "")
    plan, ch_, di_, emg = z[pre+"plan"], z[pre+"ch"], z[pre+"dis"], z[pre+"emg"]
    soc0, soc24 = z[pre+"soc0"], z[pre+"soc24"]
    adj = z[pre+"adj"] if has_adj else plan
    idx = np.flatnonzero(dates >= C.REPORT_START)
    chk(np.abs(grid - adj[idx] if False else grid - plan[idx]).max() < 1e-6, "计划购电量与求解结果一致")

    take = adj
    bal = take + pv_all + di_ - ch_ - load_all_ + emg
    chk(bal.min() > -1e-6, f"逐时段供电+紧急 >= 负载 (最小裕量 {bal.min():.2e})")
    chk((ch_ <= C.E_STEP_MAX + 1e-6).all() and (di_ <= C.E_STEP_MAX + 1e-6).all(),
        "单时段充放电量未越限")
    chk(int(np.sum((ch_ > 1e-6) & (di_ > 1e-6))) == 0, "无同时充放电时段")
    soc_ok = True; cont_ok = True
    S = C.E_INIT
    for k in range(365):
        if abs(S - soc0[k]) > 1e-6: cont_ok = False
        s = S
        for t in range(C.T):
            s = s + C.ETA_C*ch_[k, t] - di_[k, t]/C.ETA_D
            if s < C.E_LO - 1e-6 or s > C.E_HI + 1e-6: soc_ok = False
        if abs(s - soc24[k]) > 1e-6: cont_ok = False
        S = s
    chk(soc_ok, "全年 SOC 始终在 [1200, 10800]")
    chk(cont_ok, "跨日 SOC 连续（当日24:00 = 次日0:00）")
    chk(abs(soc0[0] - C.E_INIT) < 1e-6, f"2025-01-01 0:00 初值 = {soc0[0]:.0f} kWh")

    ws = wb["充放电量"]
    n_soc = sum(1 for r in ws.iter_rows(min_row=2, values_only=True) if r[1] is not None)
    chk(n_soc == 334*6, f"充放电量行数 {n_soc} (应为 334x6=2004)")
    ws = wb["紧急购电量"]
    n_emg = sum(1 for r in ws.iter_rows(min_row=2, values_only=True) if r[2] is not None)
    chk(n_emg >= 334, f"紧急购电量行数 {n_emg} (>=334, 每日至少一行)")
    if has_adj:
        ws = wb["调整购电量"]
        g2 = np.array([[v for v in r[1:1+C.T]] for r in ws.iter_rows(min_row=2, values_only=True)
                       if r[0] is not None], float)
        chk(g2.shape == (334, C.T) and not np.isnan(g2).any(), f"调整购电量 {g2.shape} 无缺失")
        chk((g2 >= -1e-9).all(), "调整购电量非负")

print("\n" + "=" * 80)
print("总体校验: " + ("全部通过" if ok_all else "存在失败项"))
print("=" * 80)
