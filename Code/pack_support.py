from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import config as C

ROOT = C.WORK
DEST = ROOT / "支撑材料"
PARTS = {"code": ROOT / "code", "results": ROOT / "results", "figures": ROOT / "figures",
         "data_cache": ROOT / "data_cache", "附件5": C.TPL}
KEEP = ["AI工具使用详情.pdf"]
LIMIT_MB = 20


def main():
    for k in KEEP:
        assert (DEST / k).exists(), f"缺少 {k}，请先放入 {DEST}"
    for part, src in PARTS.items():
        dst = DEST / part
        assert src.exists(), f"缺少源目录 {src}"
        assert src.resolve() != dst.resolve(), f"源与目标相同：{src}"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".*"))

    for junk in DEST.rglob(".*"):
        if junk.is_file():
            junk.unlink()

    zpath = ROOT / "支撑材料.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(DEST.rglob("*")):
            if f.is_file() and not f.name.startswith("."):
                z.write(f, f.relative_to(DEST.parent))
    mb = zpath.stat().st_size / 1024 ** 2
    n = sum(1 for f in DEST.rglob("*") if f.is_file() and not f.name.startswith("."))
    print(f"  {DEST} 共 {n} 个文件")
    for part in list(PARTS) + KEEP:
        p = DEST / part
        cnt = sum(1 for f in p.rglob("*") if f.is_file() and not f.name.startswith(".")) if p.is_dir() else 1
        print(f"    {part:16s} {cnt:3d} 个")
    print(f"  -> {zpath}  {mb:.1f} MB")
    assert mb <= LIMIT_MB, f"超出 {LIMIT_MB} MB 上限"


if __name__ == "__main__":
    main()
