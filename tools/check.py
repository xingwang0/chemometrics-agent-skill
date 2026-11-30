#!/usr/bin/env python
# Copyright 2026 The research-ml-modeling Authors
# SPDX-License-Identifier: Apache-2.0
"""自检的静音封装：全绿只打两行，省掉 63 项 × 2 行的上下文开销。

    python tools/check.py                 # 全绿 → 2 行；有失败 → 只列失败项
    python tools/check.py --full          # 原样透传 scripts/selfcheck.py 的输出
    python tools/check.py --only env,leakage
    python tools/check.py --json          # 机器读

不复制任何断言：唯一的真源仍是 ``scripts/selfcheck.py``（63 项）。本脚本只读它
``--json-out`` 写出的结果文件，因此不会与自检本身产生口径漂移。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SELFCHECK = ROOT / "scripts" / "selfcheck.py"
DETAIL_MAX = 200


def _setup_console() -> None:
    """cmd/PowerShell 下默认 cp936，输出版心符号会炸；统一按 utf-8 写。"""
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        reconf = getattr(stream, "reconfigure", None)
        if reconf is not None:
            try:
                reconf(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


def _versions() -> str:
    import importlib.metadata as md

    parts = [f"Python {sys.version.split()[0]}"]
    for pkg in ("scikit-learn", "pandas", "numpy"):
        try:
            parts.append(f"{pkg} {md.version(pkg)}")
        except md.PackageNotFoundError:
            parts.append(f"{pkg} 缺失")
    return " · ".join(parts)


def main() -> int:
    _setup_console()
    ap = argparse.ArgumentParser(description="自检静音封装（全绿两行）")
    ap.add_argument("--full", action="store_true", help="透传 selfcheck.py 的完整输出")
    ap.add_argument("--only", default=None, help="逗号分隔的分组，如 env,leakage")
    ap.add_argument("--json", action="store_true", help="打印机读结果")
    ap.add_argument("--timeout", type=float, default=1800.0, help="超时秒数")
    args = ap.parse_args()

    if not SELFCHECK.exists():
        print(f"找不到 {SELFCHECK}——技能根是不是这个目录？", file=sys.stderr)
        return 2

    cmd = [sys.executable, str(SELFCHECK)]
    if args.only:
        cmd += ["--only", args.only]
    cmd += ["--allow-fail"]

    tmp = Path(tempfile.mkdtemp(prefix="smlcheck_")) / "selfcheck.json"
    cmd += ["--json-out", str(tmp)]

    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
    elapsed = time.time() - t0

    if args.full:
        sys.stdout.write(proc.stdout)
        if proc.stderr:
            sys.stderr.write(proc.stderr)
        return proc.returncode

    if not tmp.exists():
        print("自检没有写出结果文件，视为失败。原始输出如下（末 20 行）：", file=sys.stderr)
        print("\n".join(proc.stdout.splitlines()[-20:]), file=sys.stderr)
        if proc.stderr:
            print(proc.stderr[-2000:], file=sys.stderr)
        return 2

    data = json.loads(tmp.read_text(encoding="utf-8"))
    total = int(data.get("n_total", 0))
    n_fail = int(data.get("n_fail", 0))
    failures = [r for r in data.get("results", []) if not r.get("ok")]

    if args.json:
        print(json.dumps({"n_total": total, "n_fail": n_fail, "version": _versions(),
                          "seconds": round(elapsed, 1), "failures": failures},
                         ensure_ascii=False, indent=2))
        return 0 if n_fail == 0 else 1

    if n_fail == 0:
        print(f"自检 {total}/{total} 通过（{_versions()}，{elapsed:.1f}s）")
        print("全部通过：下一步 tools/intake.py 摸底数据，再 --dry-run。")
        return 0

    print(f"自检 {total - n_fail}/{total} 通过，{n_fail} 项失败（{_versions()}，{elapsed:.1f}s）")
    for r in failures:
        detail = " ".join(str(r.get("detail", "")).split())
        if len(detail) > DETAIL_MAX:
            detail = detail[:DETAIL_MAX] + "…"
        print(f"  [{r.get('group')}] {r.get('name')} · {detail}")
    print(f"完整输出：{sys.executable} {SELFCHECK}{' --only ' + args.only if args.only else ''}")
    print("先修失败项再建模——自检失败不会报错，只会给你一份看起来正常的错数字。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
