#!/usr/bin/env python
# Copyright 2026 The research-ml-modeling Authors
# SPDX-License-Identifier: Apache-2.0
"""tools/ 的自测：证明四个工具「与报告同源、不自己编数字」。

    python tools/_selftest.py --run-dir <某个跑完的 run> [--data <真实数据表>]

断言：
1. check.py 的 n_total / n_fail 与 selfcheck.py 写出的 JSON 一致（只跑 env 组，几秒）。
2. docq.py 能定位 5 个错误码的抛错行；--figures 含 F9；--tables 含 T5。
3. intake.py 在真实数据上给出与手工核对一致的规模、光谱列数、有无重复测量。
4. brief.py 的每条「结论」都能在 report.md 里逐字找到（同源，不是重写）；
   模型表的 R²/AUC 与 metrics_summary.csv 经 present.fmt 格式化后一致。
5. predict_frame 在新样品含缺失/非数值特征时按训练中位数回填，不崩
   （pandas 3 的只读数组回归）。

任何一个断言失败就返回 1——工具只有在「不会自己编数」时才值得信。
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
PY = sys.executable
sys.path.insert(0, str(ROOT / "scripts"))

from sml.present import fmt  # noqa: E402

FAILS: list[str] = []
PASSES = 0


def ok(cond: bool, what: str, detail: str = "") -> None:
    global PASSES
    if cond:
        PASSES += 1
        print(f"[PASS] {what}")
    else:
        FAILS.append(what)
        print(f"[FAIL] {what}" + (f" · {detail}" if detail else ""))


def run(*args: str) -> str:
    proc = subprocess.run([PY, *args], capture_output=True, text=True)
    if proc.returncode != 0 and not proc.stdout:
        return proc.stderr
    return proc.stdout


def t_check() -> None:
    import tempfile

    tmp = Path(tempfile.mkdtemp(prefix="toolsel_")) / "sc.json"
    subprocess.run([PY, str(ROOT / "scripts" / "selfcheck.py"), "--only", "env",
                    "--allow-fail", "--json-out", str(tmp)], capture_output=True, text=True)
    truth = json.loads(tmp.read_text(encoding="utf-8"))
    out = run(str(TOOLS / "check.py"), "--only", "env", "--json")
    try:
        got = json.loads(out)
    except ValueError:
        ok(False, "check.py --json 可解析", out[:200])
        return
    ok(got["n_total"] == truth["n_total"] and got["n_fail"] == truth["n_fail"],
       "check.py 与 selfcheck.py 计数一致",
       f"{got['n_total']}/{got['n_fail']} vs {truth['n_total']}/{truth['n_fail']}")
    plain = run(str(TOOLS / "check.py"), "--only", "env")
    ok(len(plain.strip().splitlines()) <= 2, "check.py 全绿只输出 ≤2 行",
       f"实际 {len(plain.strip().splitlines())} 行")


def t_docq() -> None:
    for code, must in (("E-CFG-042", "config.py"), ("E-CFG-045", "config.py"),
                       ("E-CFG-046", "config.py"), ("E-MOD-002", "models.py"),
                       ("E-PRED-002", "final_model.py")):
        out = run(str(TOOLS / "docq.py"), "--error", code)
        ok(must in out and code in out, f"docq --error {code} 定位到抛错点", out[:120].replace("\n", " "))
    figs = run(str(TOOLS / "docq.py"), "--figures")
    ok("F9" in figs and "F1" in figs, "docq --figures 含 F1..F9")
    tabs = run(str(TOOLS / "docq.py"), "--tables")
    ok("T5_applicability_domain" in tabs, "docq --tables 含 T5")
    hits = run(str(TOOLS / "docq.py"), "分组", "泄漏")
    ok("references/" in hits and ":" in hits, "docq 关键词检索带 file:line", hits[:120])


def t_intake(data: Path) -> None:
    df = pd.read_csv(data)
    num = df.select_dtypes("number")
    spec = [c for c in num.columns if re.fullmatch(r"-?\d+(\.\d+)?", str(c).strip())]
    out = run(str(TOOLS / "intake.py"), "--data", str(data), "--target",
              "fat" if "fat" in df.columns else str(num.columns[-1]))
    ok(f"{len(df)} 行 × {df.shape[1]} 列" in out, "intake 规模与表一致")
    if spec:
        ok(f"{len(spec)} 个数值列名" in out, "intake 光谱列数一致", f"期望 {len(spec)}")
    ok("重复测量" in out and "目标" in out, "intake 回答了 5 问")
    js = run(str(TOOLS / "intake.py"), "--data", str(data), "--json")
    try:
        d = json.loads(js)
        ok(d["n_rows"] == len(df) and d["n_cols"] == df.shape[1], "intake --json 数字一致")
    except ValueError:
        ok(False, "intake --json 可解析", js[:200])


def t_predict_impute() -> None:
    """New-sample tables with missing/non-numeric features must be median-imputed, not crash."""
    import joblib
    from sklearn.linear_model import LinearRegression

    from sml.final_model import predict_frame

    tmp = Path(tempfile.mkdtemp(prefix="toolpred_")) / "run"
    (tmp / "model").mkdir(parents=True)
    X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    pipe = LinearRegression().fit(X, np.array([0.0, 1.0, 2.0, 3.0]))
    joblib.dump({"feature_names": ["a", "b"], "impute_median": [1.5, 2.0],
                 "pipeline": pipe, "task": "regression"}, tmp / "model" / "final_model.joblib")
    df = pd.DataFrame({"a": [np.nan, "not-a-number", 2.0], "b": [2.0, 2.0, 3.0]})
    try:
        out = predict_frame(tmp, df, use_ad=False)
    except Exception as exc:  # noqa: BLE001
        ok(False, "predict_frame 缺失/非数值回填中位数", f"{type(exc).__name__}: {exc}")
        return
    pred = out["prediction"].to_numpy(dtype=float)
    good = (len(out) == 3 and np.isfinite(pred).all()
            and abs(float(pred[0]) - float(pred[1])) <= 1e-9)
    ok(good, "predict_frame 缺失/非数值回填中位数（pandas 3 只读数组回归）",
       f"pred={pred.tolist()}")


def t_brief(run_dir: Path) -> None:
    subs = sorted((run_dir / "targets").glob("*")) if (run_dir / "targets").is_dir() else []
    sub = next((p for p in subs if (p / "report" / "report.md").exists()), None)
    if sub is None and (run_dir / "report" / "report.md").exists():
        sub = run_dir
    if sub is None:
        ok(False, "brief 找到一个含 report.md 的 run", str(run_dir))
        return

    md = (sub / "report" / "report.md").read_text(encoding="utf-8")
    md_lines = {ln.strip() for ln in md.splitlines() if ln.strip()}
    out = run(str(TOOLS / "brief.py"), "--run-dir", str(run_dir), "--target", sub.name.split("_", 1)[-1])
    concl = [ln.strip() for ln in out.splitlines()
             if ln.startswith("- ") and ln.strip() not in ("- ",)]
    concl = [ln for ln in concl if "条，全文见" not in ln]
    missing = [ln for ln in concl if ln not in md_lines]
    ok(not missing, "brief 的结论句逐字来自 report.md", "; ".join(m[:60] for m in missing[:2]))

    summary = pd.read_csv(sub / "cv" / "metrics_summary.csv")
    task = "regression" if "r2_mean" in summary.columns else "classification"
    main = "r2" if task == "regression" else "auc"
    best = summary.sort_values("rank").iloc[0] if "rank" in summary.columns else summary.iloc[0]
    want = f"{main.upper() if main == 'auc' else 'R²'}={fmt(main, best[f'{main}_mean'])}"
    ok(want in out, "brief 模型表数值 == metrics_summary（经 present.fmt）", f"期望 {want}")

    n = len(out.splitlines())
    ok(n <= 60, "brief 输出 ≤60 行", f"实际 {n} 行")


def main() -> int:
    ap = argparse.ArgumentParser(description="tools/ 自测")
    ap.add_argument("--data", default=None, help="真实数据表（用于 intake 断言）")
    ap.add_argument("--run-dir", default=None, help="跑完的 run 目录（用于 brief 断言）")
    args = ap.parse_args()

    t_check()
    t_docq()
    t_predict_impute()
    if args.data:
        t_intake(Path(args.data))
    else:
        print("[SKIP] 没给 --data，跳过 intake 断言")
    if args.run_dir:
        t_brief(Path(args.run_dir))
    else:
        print("[SKIP] 没给 --run-dir，跳过 brief 断言")

    print(f"\n{'=' * 60}\n自测：{PASSES} 项通过" + (f"，{len(FAILS)} 项失败：{FAILS}" if FAILS else "，全部通过"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
