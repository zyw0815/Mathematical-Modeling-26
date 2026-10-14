import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _first_existing(*cands):
    for c in cands:
        if c and Path(c).exists():
            return Path(c)
    return Path(cands[-1])


_OFFICIAL = ROOT / "CUMCM2026Problems" / "C题" / "附件"
ATTACH = _first_existing(os.environ.get("CUMCM_ATTACH"), ROOT / "C题" / "题目" / "附件", _OFFICIAL)

WORK = Path(__file__).resolve().parents[1]
TPL = _first_existing(ATTACH / "附件5", WORK / "附件5", _OFFICIAL / "附件5")
CODE = WORK / "code"
RESULTS = WORK / "results"
FIGURES = WORK / "figures"
CACHE = WORK / "data_cache"
PAPER = WORK / "paper"
for _p in (RESULTS, FIGURES, CACHE):
    _p.mkdir(parents=True, exist_ok=True)

T = 144
DT = 1.0 / 6.0
SLOTS_PER_HOUR = 6

E_CAP = 12000.0
E_LO = 1200.0
E_HI = 10800.0
E_INIT = 6000.0
P_MAX = 5000.0
E_STEP_MAX = P_MAX * DT

ETA_C = 0.90
ETA_D = 0.90

K_EMERGENCY = 5.0
K_DEFAULT = 0.5
K_EXCESS = 1.5

YEAR = 2025
DATE_START = "2025-01-01"
DATE_END = "2025-12-31"
REPORT_START = "2025-02-01"
KEY_DATES = ["2025-03-20", "2025-06-21", "2025-09-23", "2025-12-21"]

TABLE1_SLOTS = ["10:00", "12:00", "14:00", "16:00", "18:00", "20:00"]
TABLE2_BLOCKS = [(0, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 24)]

FORECAST_HOURS = [0, 6, 12, 18]


def slot_of_label(hhmm: str) -> int:
    h, m = map(int, hhmm.split(":"))
    total = h * 60 + m
    idx = total // 10 - 1
    if idx < 0:
        idx += T
    return idx


def slot_label(t: int) -> str:
    a = (t + 1) * 10
    b = a + 10
    def fmt(x):
        d, r = divmod(x, 1440)
        hh, mm = divmod(r, 60)
        return f"{hh}:{mm:02d}" + ("+1" if d else "")
    return f"{fmt(a)}-{fmt(b)}"
