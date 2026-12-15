#!/usr/bin/env python
# Copyright 2026 The research-ml-modeling Authors
# SPDX-License-Identifier: Apache-2.0
"""数据接诊：只给一个数据文件，回答 SKILL.md「拿到数据先问 5 个问题」，并给出命令。

    python tools/intake.py --data data/tecator.csv --target fat
    python tools/intake.py --data data/bike.csv --target rentals --task regression --json

不训练、不写 run 目录、不改配置：只读一次表、打一份 ≤40 行的摸底，最后给出
**建议（需确认）** 的配置片段与 `--dry-run` 命令。真正的数字永远由管线算。

口径说明：
- 独立样品数 / 重复测量 / 完全重复行 与 ``sml.audit._group_structure`` /
  ``_duplicate_structure`` 同口径（按分组键的取值计数）。
- 光谱列识别与 ``sml.interp._is_numeric_name`` 同口径（列名能解析成数）。
- 折数建议严格照 SKILL.md「拿到数据先问 5 个问题」：<15 只探索 / 15–30 → 3 折 / >30 → 5 折。
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from sml.io_data import ID_NAME_HINTS, read_table  # noqa: E402
from sml.utils import setup_console  # noqa: E402

BATCH_HINTS = ["batch", "instrument", "machine", "device", "operator",
               "date", "time", "day", "run", "campaign", "批次", "仪器", "日期", "时间"]


def _tokens(name: object) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", str(name).strip().lower()) if t]


def _hits_hint(name: object, hints: list[str]) -> bool:
    low = str(name).strip().lower()
    toks = _tokens(name)
    for h in hints:
        if h.isascii():
            if h in toks:  # 整词匹配：holiday / weekday 不该命中 day
                return True
        elif h in low:  # 中文按子串
            return True
    return False


def _numeric_name(name: object) -> bool:
    try:
        float(str(name).strip())
        return True
    except (TypeError, ValueError):
        return False


def _is_spectral_cols(cols: list) -> tuple[list, float | None, float | None, float | None, str | None]:
    """返回 (数值名列表, start, stop, step, unit)。"""
    nums = [c for c in cols if _numeric_name(c)]
    if len(nums) < 3:
        return [], None, None, None, None
    try:
        vals = sorted(float(str(c).strip()) for c in nums)
    except ValueError:
        return [], None, None, None, None
    diffs = np.diff(vals)
    step = float(np.median(diffs)) if len(diffs) else None
    even = bool(len(diffs) and np.allclose(diffs, step, rtol=1e-3, atol=1e-9))
    # 单位只做保守推断：明确 >2000 才是 MIR 波数；190–2500 且为整数步长才按 UV-Vis/NIR 波长(nm)；
    # 899–1802 这类区间与 3.86 这样的非整数步长可能是 FTIR 波数也可能是 NIR 波长，不硬标成 nm。
    if vals[-1] > 2000:
        unit = "cm-1"
    elif vals[0] >= 190 and vals[-1] <= 2500 and step is not None and abs(step - round(step)) < 0.05:
        unit = "nm"
    elif vals[-1] <= 190:
        unit = "未知单位"
    else:
        unit = "cm-1 或 nm（待确认）"
    return nums, vals[0], vals[-1], step if even else None, unit


def _candidate_group(df: pd.DataFrame, hint: str | None,
                     target: str | None = None) -> tuple[str | None, str, list[tuple[str, int]]]:
    """只认「显式指定」与「名称命中」；其余只报疑似，绝不替用户拍板。

    乱认分组键会直接改变 CV 结果（把 24 小时当成 24 个样品），所以宁可给疑似清单。
    """
    cols = [str(c) for c in df.columns]
    if hint and hint in cols:
        return hint, "命令行 --sample-hint 指定", []
    lowered = {c.strip().lower(): c for c in cols}
    for h in ID_NAME_HINTS:
        if h.lower() in lowered:
            return lowered[h.lower()], "名称命中 sample/id", []
    # 疑似：离散列（非浮点）、唯一值占 10%–90%、每组行数不超过 20%
    n = len(df)
    suspects = []
    for c in cols:
        if c == target:
            continue
        s = df[c]
        if s.dtype.kind not in "Obiu":
            continue  # 浮点列是连续量（目标/浓度），不是样品编号
        nun = s.nunique(dropna=True)
        if nun < 5 or nun > 0.9 * n:
            continue
        if nun / n < 0.10 or s.value_counts().max() > 0.2 * n:
            continue
        suspects.append((c, int(nun)))
    suspects.sort(key=lambda t: -t[1])
    return None, "未识别（请用 --sample-hint 或 data.id_col 显式指定）", suspects[:3]


def _batch_candidates(df: pd.DataFrame) -> list[tuple[str, str]]:
    out = []
    for c in df.columns:
        name = str(c)
        if df[c].dtype.kind == "M":
            out.append((name, "日期类型"))
            continue
        if not _hits_hint(name, BATCH_HINTS):
            continue
        if df[c].dtype.kind in "if" and len(df) >= 30:
            vals = pd.to_numeric(df[c], errors="coerce").dropna()
            if len(vals) == len(df) and vals.is_monotonic_increasing and vals.nunique() == len(vals):
                out.append((name, "单调递增且全唯一（疑似时间轴）"))
                continue
        if df[c].dtype.kind == "O":
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    dt = pd.to_datetime(df[c], errors="coerce", format="mixed")
            except (ValueError, TypeError):
                dt = None
            if dt is not None and dt.notna().mean() > 0.95:
                mono = "，单调递增" if dt.is_monotonic_increasing else ""
                out.append((name, f"可解析为日期{mono}"))
                continue
        out.append((name, "名称命中 batch/日期/仪器"))
    return out


def _task_of(s: pd.Series) -> tuple[str, str]:
    v = s.dropna()
    nun = v.nunique()
    if nun <= 2:
        return "classification", f"仅 {nun} 个取值 → 二分类"
    if nun <= 10 and (v.dtype.kind in "Obiu" or float(nun) / max(len(v), 1) < 0.05):
        return "classification", f"{nun} 个取值 → 多分类（检查是否为有序类别）"
    return "regression", "连续取值 → 回归"


def _folds(n_groups: int) -> tuple[int | None, str]:
    if n_groups < 15:
        return None, f"独立样品 {n_groups} < 15 → 只做探索，不下结论（SKILL.md 规则）"
    if n_groups <= 30:
        return 3, f"独立样品 {n_groups} 在 15–30 → 外层 3 折（SKILL.md 规则）"
    return 5, f"独立样品 {n_groups} > 30 → 外层 5 折（SKILL.md 规则）"


def _quote_value(v: str) -> str:
    """Shell-quote a value for generated --set commands (only when it contains whitespace)."""
    return f"'{v}'" if any(ch.isspace() for ch in str(v)) else str(v)


def _preset(name: str) -> dict:
    """读预设文件，用于判断"预设里的角色列在不在你的表头里"。"""
    try:
        return json.loads((ROOT / "assets" / "config" / f"{name}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def main() -> int:
    setup_console()
    ap = argparse.ArgumentParser(description="数据接诊：5 个问题 + 建议命令")
    ap.add_argument("--data", required=True, help="csv/txt/tsv/xlsx/parquet（parquet 需 pyarrow/fastparquet）")
    ap.add_argument("--target", default=None, help="目标列名；不给则只列候选")
    ap.add_argument("--task", default="auto", choices=["auto", "regression", "classification"])
    ap.add_argument("--sample-hint", default=None, help="指定分组键（sample_id）")
    ap.add_argument("--sheet", default=0, help="Excel 工作表")
    ap.add_argument("--json", action="store_true", help="机器读输出")
    args = ap.parse_args()

    path = Path(args.data)
    try:
        if args.json:
            # 读表层会向 stdout 打编码回退等日志；--json 的输出必须是纯 JSON，
            # 否则 json.load(stdout) 直接失败。日志改丢到 stderr。
            with contextlib.redirect_stdout(io.StringIO()) as _buf:
                df = read_table(path, sheet=args.sheet)
            if _buf.getvalue().strip():
                print(_buf.getvalue().strip(), file=sys.stderr)
        else:
            df = read_table(path, sheet=args.sheet)
    except Exception as exc:  # noqa: BLE001 —— 读不了就直接说，别让 agent 猜
        print(f"读表失败：{exc}")
        return 2

    n_rows, n_cols = df.shape
    num_df = df.select_dtypes(include=[np.number])
    num_cols = [str(c) for c in num_df.columns]
    non_num = [str(c) for c in df.columns if str(c) not in num_cols]
    spec_cols, w_start, w_stop, w_step, w_unit = _is_spectral_cols(
        [c for c in num_cols if str(c) not in (args.target or "")])

    group_col, group_why, suspects = _candidate_group(df, args.sample_hint, args.target)
    n_groups = int(df[group_col].nunique()) if group_col else n_rows
    per_group = df[group_col].value_counts() if group_col else None
    has_reps = bool(per_group is not None and per_group.max() > 1)
    dup_rows = int(df.duplicated().sum())

    batch_cands = _batch_candidates(df)
    batch_pick = next((c for c, _w in batch_cands if int(df[c].nunique()) <= 20), None)

    target = args.target
    tgt_info = None
    if target and target in df.columns:
        s = df[target]
        task_guess, why = _task_of(s)
        if s.dtype.kind in "if":
            if task_guess == "classification":
                # 整数编码的类别标签：目标行也必须显示「分类」及取值计数，
                # 不能一边说「连续→回归」一边把任务定为 classification。
                classes = {}
                for k, v in s.value_counts().items():
                    key = str(int(k)) if float(k).is_integer() else str(k)
                    classes[key] = int(v)
            else:
                classes = None
        else:
            classes = {str(k): int(v) for k, v in s.value_counts().items()}
        tgt_info = {
            "name": target, "task": task_guess, "why": why,
            "n_missing": int(s.isna().sum()),
            "min": None if s.dtype.kind not in "if" else float(s.min()),
            "max": None if s.dtype.kind not in "if" else float(s.max()),
            "mean": None if s.dtype.kind not in "if" else float(s.mean()),
            "classes": classes,
            "numeric_target": bool(s.dtype.kind in "if"),
        }
    elif target:
        print(f"目标列 {target!r} 不在表里。数值列：{num_cols[:15]}{'…' if len(num_cols) > 15 else ''}")
        return 2

    task = args.task if args.task != "auto" else (tgt_info["task"] if tgt_info else "regression")

    miss_heavy = [c for c in df.columns if df[c].isna().mean() > 0.5]
    const_cols = [str(c) for c in num_df.columns if num_df[c].nunique(dropna=True) <= 1]

    is_spectra = bool(spec_cols) and len(spec_cols) >= max(20, int(0.5 * len(num_cols)))
    preset = ("classification_tabular" if task == "classification"
              else "regression_spectra" if is_spectra else "regression_tabular")
    folds, fold_why = _folds(n_groups)
    feat_n = len(spec_cols) if is_spectra else max(len(num_cols) - (1 if target else 0), 1)
    budget = "fast" if n_rows * feat_n > 3e5 else "standard"
    repeats = 3 if n_groups <= 30 else 5

    if args.json:
        print(json.dumps({
            "data": str(path), "n_rows": n_rows, "n_cols": n_cols, "n_numeric": len(num_cols),
            "n_non_numeric": len(non_num), "n_groups": n_groups, "group_col": group_col,
            "group_reason": group_why, "has_replicates": has_reps,
            "n_spectral_cols": len(spec_cols), "wavelength": {"start": w_start, "stop": w_stop,
                                                              "step": w_step, "unit": w_unit},
            "duplicate_rows": dup_rows, "batch_candidates": batch_cands,
            "target": tgt_info, "task": task, "preset": preset,
            "recommended": {"outer": folds, "repeats": repeats, "budget": budget,
                            "reason": fold_why},
        }, ensure_ascii=False, indent=2))
        return 0

    def line(label: str, text: str) -> None:
        print(f"{label}：{text}")

    line("数据", f"{path.name}  {n_rows} 行 × {n_cols} 列   数值 {len(num_cols)} / 非数值 {len(non_num)}")
    if is_spectra:
        axis = (f"{w_start:g}–{w_stop:g} {w_unit}，步长 {w_step:g}" if w_step
                else f"{w_start:g}–{w_stop:g} {w_unit}，间距不等距")
        line("光谱", f"{len(spec_cols)} 个数值列名（{axis}）→ 预设 {preset}")
    else:
        line("预设", f"{preset}（数值列 {len(num_cols)}，未见光谱列名）")
    if group_col:
        desc = f"{n_groups} 个不同值（{group_why}）"
        line("独立样品", desc + (f"；每样品 {int(per_group.min())}–{int(per_group.max())} 行"
                               if has_reps else "；每样品 1 行"))
        line("重复测量", f"**有**（最多 {int(per_group.max())} 次/样品）→ 必须按 {group_col} 分组"
             if has_reps else "无")
    else:
        line("独立样品", f"未识别分组键，按行数 {n_rows} 计（有重复测量时 R² 会虚高，务必给 sample_id）")
        if suspects:
            line("疑似分组键", "；".join(f"{c}（{k} 个不同值）" for c, k in suspects)
                 + " ← 若同一份材料测了多次，请 --sample-hint 指定")
    line("批次/日期", ", ".join(f"{c}（{w}）" for c, w in batch_cands) if batch_cands
         else "无候选 → 只能批内验证，论文里不能声称跨批次外推")
    ts = [c for c, w in batch_cands if "单调递增" in w]
    if ts:
        # 同一个数据里可能同时有逐行时间戳（date）和已经分好的粗粒度批次（batch/day）。
        # 时间外推应该留出最粗的那个现成批次，而不是最后一个 10 分钟时间戳；
        # 后者只留 1 行，既不是真正的外部验证，也会让生成的命令被空格拆坏。
        ts = sorted(ts, key=lambda c: (int(df[c].nunique()), list(df.columns).index(c)))
        n_uniq = int(df[ts[0]].nunique())
        line("⚠ 时序", f"{ts[0]} 单调递增（{n_uniq} 个不同值）→ 按行随机分折会虚高，"
                       f"属 SKILL「不适用场景」")
        last_ts = str(df[ts[0]].dropna().iloc[-1]) if df[ts[0]].notna().any() else ""
        print(f"   要时间外推：--set data.batch_col={ts[0]} --set split.strategy=holdout_batch"
              f" --set split.holdout_batch={_quote_value(last_ts)}（留最后一个批次；**不要** loo_batch，"
              f"批次数={n_uniq}；要多天末段请先构造粗粒度批次列如周/时段）")
    if tgt_info:
        if tgt_info["classes"]:
            hint = "（数值编码类别；若本是有序连续量，改 --task regression）" \
                if tgt_info.get("numeric_target") else ""
            line("目标", f"{target} = {tgt_info['why']}；类别 {tgt_info['classes']}{hint}")
        else:
            line("目标", f"{target} 连续 {tgt_info['min']:.3g}–{tgt_info['max']:.3g}"
                 f"（均值 {tgt_info['mean']:.3g}，缺失 {tgt_info['n_missing']}）→ 回归")
        line("任务", f"{task}（分类要用 task.label_order 显式指定阳性类）"
             if task == "classification" else "regression")
    else:
        line("目标", "未指定（--target）；数值列可选：" + ", ".join(num_cols[-6:]))
    extras = []
    if dup_rows:
        extras.append(f"完全重复行 {dup_rows}")
    if miss_heavy:
        extras.append(f"缺失>50% 的列 {len(miss_heavy)}")
    if const_cols:
        extras.append(f"常数列 {len(const_cols)}")
    # 只统计真正会被当作特征丢掉的非数值列：id/target/选中的批次列是角色列，不算「被丢弃」
    role_cols = {c for c in (group_col, target, ts[0] if ts else None, batch_pick) if c}
    dropped_non_num = [c for c in non_num if c not in role_cols]
    if dropped_non_num:
        extras.append(f"非数值特征列将被丢弃 {len(dropped_non_num)}（{dropped_non_num[:5]}）")
    line("质量", "；".join(extras) if extras else "未见明显问题（详细看 audit.md）")

    print("\n建议（需确认，不要照抄）")
    print(f"  {fold_why}；repeats={repeats}；budget={budget}")
    sets = [f"--set 'task.target=[\"{target}\"]'"] if target else ["--set 'task.target=[\"<目标列>\"]'"]
    entries: list[str] = []
    if task == "classification":
        classes = sorted((tgt_info or {}).get("classes") or {})
        if len(classes) >= 2:
            sets.append(f"--set 'task.label_order={json.dumps(classes, ensure_ascii=False)}'")
            sets.append(f"--set task.positive_label={classes[-1]}")
            entries.append(f"#   阳性类默认取 {classes[-1]}（label_order 末位），按你的语义改")
        else:
            sets.append("--set task.label_order=\"['<阴性>', '<阳性>']\"")
    else:
        entries.append("#   （可选）--set data.target_unit=<单位> 填了才有量纲，不填会挂 blocking 徽标")
    cols = {str(c) for c in df.columns}
    preset_cfg = _preset(preset)
    p_data = preset_cfg.get("data", {})
    p_split = preset_cfg.get("split", {})
    # 预设里的角色列若不在表头，必须显式清空，否则开跑就报 E-IO-015/016。
    if group_col:
        sets.append(f"--set data.id_col={group_col}")
        if p_split.get("group_col") in (None, group_col):
            pass
        else:
            sets.append(f"--set split.group_col={group_col}")
    else:
        for key, val, note in (("data.id_col", p_data.get("id_col"), "走特征指纹兜底，有重复测量时必须改回真实列"),
                               ("split.group_col", p_split.get("group_col"), "")):
            if val and str(val) not in cols:
                sets.append(f"--set {key}=")
                entries.append(f"#   {key}={val} 不在表头 → 已置空（{note}）" if note
                               else f"#   {key}={val} 不在表头 → 已置空")
    ts_hold = None
    if ts and df[ts[0]].notna().any():
        ts_hold = (ts[0], str(df[ts[0]].dropna().iloc[-1]))
    if ts_hold is not None:
        ts_col, ts_last = ts_hold
        sets.append(f"--set data.batch_col={ts_col}")
        sets.append("--set split.strategy=holdout_batch")
        sets.append(f"--set split.holdout_batch={_quote_value(ts_last)}")
        entries.append(f"#   ⚠ 时序列 {ts_col} 单调递增 → 已改为 holdout_batch 留出最后一个批次 "
                       f"[{ts_last}]；要多天末段请先构造粗粒度批次列（如周/时段）")
    elif batch_pick:
        sets.append(f"--set data.batch_col={batch_pick}")
    elif p_data.get("batch_col") and str(p_data["batch_col"]) not in cols:
        sets.append("--set data.batch_col=")
        entries.append(f"#   data.batch_col={p_data['batch_col']} 不在表头 → 已置空")
    if folds and ts_hold is None:
        sets.append(f"--set split.outer.n_splits={folds}")
    block = " \\\n    ".join(["python scripts/run_pipeline.py",
                             f"--config assets/config/{preset}.json",
                             f"--data {path}"] + sets + ["--dry-run"])
    print("\n".join(entries))
    print(block)
    print("  先跑 --dry-run：它会按真实数据算折数与拟合次数，并把审计报告落到 run 目录。")
    print("  外推/工艺窗口：先看 ad/ad_eval.json 的 ad_effective，false 就不能声明可外推。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
