#!/usr/bin/env python
# Copyright 2026 The research-ml-modeling Authors
# SPDX-License-Identifier: Apache-2.0
"""跑完先看这个：把「这次跑得怎么样」压成 ≤60 行，替代通读 report.md（约 150 行）。

    python tools/brief.py --run-dir runs/nir_v1
    python tools/brief.py --run-dir runs/nir_v1 --json
    python tools/brief.py --run-dir runs/nir_v1 --predictions predictions/predictions.csv

设计原则：**不重算、不改写**。
- 「结论摘要」「局限」直接抽取 ``report/report.md`` 对应章节的原文，因此与报告逐字一致；
- 门禁、阶段、模型排名只读落盘产物（JSON / CSV）；
- 缺产物就说缺，不猜数字。

一个 run 目录里没有 ``report/`` 时（只跑了 cv/ad），降级为字段摘要并提示补 report 阶段。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from sml.present import fmt, fmt_p  # noqa: E402
from sml.utils import setup_console  # noqa: E402


def _json_safe(obj):
    """NaN / inf 不是合法 JSON：转成 null，避免调用方 jq / json.loads 报错。"""
    if isinstance(obj, float):
        return obj if obj == obj and abs(obj) != float("inf") else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


CHAPTER_RE = re.compile(r"^##\s+([一二三四五六七八九十]+)、(.+?)\s*$")


# --------------------------------------------------------------------------- #
# 读产物
# --------------------------------------------------------------------------- #
def _json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except (OSError, ValueError):
        return pd.DataFrame()


def _sections(md: str) -> dict[str, list[str]]:
    """按 ``## 一、结论摘要`` 切章；返回 {"一": [正文行]}。"""
    out: dict[str, list[str]] = {}
    cur = None
    for line in md.splitlines():
        m = CHAPTER_RE.match(line)
        if m:
            cur = m.group(1)
            out[cur] = []
        elif cur is not None:
            out[cur].append(line)
    return out


def _trim(lines: list[str], max_lines: int, note: str) -> list[str]:
    kept = [ln for ln in lines if ln.strip()]
    if len(kept) <= max_lines:
        return kept
    return kept[:max_lines] + [f"- …（共 {len(kept)} 条，全文见 {note}）"]


def _task_of(summary: pd.DataFrame) -> str:
    return "regression" if "r2_mean" in summary.columns else "classification"


def _model_table(summary: pd.DataFrame, ci: pd.DataFrame, task: str, k: int) -> list[str]:
    if summary.empty or "model" not in summary.columns:
        return []
    df = summary.copy()
    if "rank" in df.columns and df["rank"].notna().any():
        df = df.sort_values("rank")
    main, sd, extra = (("r2", "r2_sd", "rpd") if task == "regression"
                       else ("auc", "auc_sd", "balanced_accuracy"))
    ci_map = {}
    if not ci.empty and {"metric", "ci_low", "ci_high"} <= set(ci.columns):
        key_metric = "r2" if task == "regression" else "auc"
        for _, r in ci[ci["metric"] == key_metric].iterrows():
            ci_map[str(r["model"])] = (float(r["ci_low"]), float(r["ci_high"]))
    has_target = "target" in df.columns and df["target"].nunique(dropna=False) > 1
    label = {"r2": "R²", "auc": "AUC", "rmse": "RMSE", "rpd": "RPD",
             "balanced_accuracy": "bACC"}.get(main, main.upper())
    rows = []
    for _, r in df.head(k).iterrows():
        name = str(r["model"])
        pooled = str(r.get("metric_basis", "fold")) == "pooled"
        # pooled 行的 *_mean 是「只来自极少数折」的折均值，报告已明令不可引用；
        # 此时点估计/RMSE/RPD 必须取同行的池化列（r2/rmse/rpd 或 auc/balanced_accuracy），
        # 才能与下面同样来自池化 OOF 的 bootstrap CI 配对。
        if pooled:
            mean = r.get(main)
            s = None
        else:
            mean = r.get(f"{main}_mean")
            s = r.get(f"{main}_sd")
        flag = ""
        if pooled:
            flag += " †"
        if int(r.get("n_folds_ok", 99) or 0) < 3:
            flag += " ‡"
        txt = f"{name:10s} {label}={fmt(main, mean)}"
        if s is not None and pd.notna(s):
            txt += f" ± {fmt(main, s)}"
        if name in ci_map:
            lo, hi = ci_map[name]
            # metrics_ci.csv 永远是「池化 OOF」的组 bootstrap 区间；非池化行若折均值
            # 落在区间外（退化折/折间差异大时会发生），把折均值硬配上这个 CI 会让人
            # 以为区间不包含点估计。此时同时给出池化点估计，二者才是同一口径。
            point_pool = r.get(main)
            if (not pooled and pd.notna(point_pool)
                    and not (float(lo) <= float(mean) <= float(hi))):
                txt += (f"（池化 {fmt(main, point_pool)}，95%CI "
                        f"{fmt(main, lo)}–{fmt(main, hi)}）")
            else:
                txt += f"（95%CI {fmt(main, lo)}–{fmt(main, hi)}）"
        if task == "regression":
            rmse_v = r.get("rmse") if pooled else r.get("rmse_mean")
            rpd_v = r.get("rpd") if pooled else r.get("rpd_mean")
            txt += f" · RMSE={fmt('rmse', rmse_v)} · RPD={fmt('rpd', rpd_v)}"
        else:
            bacc_v = r.get("balanced_accuracy") if pooled else r.get("balanced_accuracy_mean")
            txt += f" · bACC={fmt('balanced_accuracy', bacc_v)}"
        if has_target:
            txt = f"[{r['target']}] " + txt
        rows.append(f"  {txt}{flag}")
    return rows


def _stage_line(stages: dict) -> tuple[str, float]:
    order = ["audit", "cv", "interp", "perm", "ad", "report"]
    done = [s for s in order if s in stages]
    secs = sum(float(stages.get(s, {}).get("seconds", 0) or 0) for s in done)
    parts = [f"{s} {float(stages[s].get('seconds', 0) or 0):.1f}s" for s in done]
    missing = [s for s in order if s not in stages]
    txt = " · ".join(parts)
    if missing:
        txt += f" · 未执行 {','.join(missing)}"
    return f"{len(done)}/6 阶段完成（{txt}）", secs


def _human(sec: float) -> str:
    return f"{sec / 60:.1f} 分钟" if sec >= 90 else f"{sec:.0f} 秒"


# --------------------------------------------------------------------------- #
# 单个（子）run
# --------------------------------------------------------------------------- #
def digest(run: Path, max_models: int, max_limitations: int) -> tuple[list[str], dict]:
    audit = _json(run / "audit" / "audit.json")
    cvs = _json(run / "cv" / "cv_summary.json")
    perm = _json(run / "perm" / "permutation.json")
    ad = _json(run / "ad" / "ad_eval.json")
    comp = _json(run / "report" / "compliance.json")
    qc = _json(run / "figures" / "figure_qc.json")
    stages = _json(run / "_stages.json")
    summary = _csv(run / "cv" / "metrics_summary.csv")
    ci = _csv(run / "cv" / "metrics_ci.csv")
    md_path = run / "report" / "report.md"
    md = md_path.read_text(encoding="utf-8") if md_path.exists() else ""
    secs = _sections(md)
    task = _task_of(summary)

    findings = audit.get("findings", [])
    n_crit = sum(1 for f in findings if f.get("level") == "critical")
    n_warn = sum(1 for f in findings if f.get("level") == "warn")
    n_failed = int(cvs.get("n_failed", 0) or 0)
    n_models = int(cvs.get("n_models", 0) or 0)
    n_qc = len(qc) if isinstance(qc, dict) else len(qc or [])

    stage_txt, secs_total = _stage_line(stages)
    target = audit.get("summary", {}).get("target") or (
        str(summary["target"].iloc[0]) if "target" in summary.columns and not summary.empty else "—")
    label = f"{run.parent.parent.name}/{run.name}" if run.parent.name == "targets" else run.name
    lines = [f"[run] {label} · 目标 {target} · {stage_txt} · 合计 {_human(secs_total)}"]
    lines.append(f"[门禁] 审计 critical {n_crit} / warn {n_warn} · 失败模型 {n_failed}/{n_models or '?'}"
                 f" · 措辞违规 {int(comp.get('n_error', 0) or 0)} · 图件 QC {n_qc}")

    # 结论 = report.md 第一章原文
    if secs.get("一"):
        for ln in _trim(secs["一"], 12, "report.md §一"):
            lines.append(ln if ln.startswith(" ") else f"{ln}")
    else:
        lines.append("[结论] 没有 report.md —— 只跑了部分阶段；数字见 cv/metrics_summary.csv，"
                     "要完整措辞请补 --stages report")

    models = _model_table(summary, ci, task, max_models)
    if models:
        lines.append("[模型]（按 rank，†=折数不足用池化口径，‡=有效折<3）")
        lines.extend(models)

    if secs.get("九"):
        lim = []
        for ln in secs["九"]:
            if "写作提示" in ln:  # 后面的「给作者」段落不是论文内容
                break
            lim.append(ln)
        lines.append("[必须写进论文的局限]")
        lines.extend(_trim(lim, max_limitations, "report.md §九"))

    # 写作口径：只从 JSON 的事实推，不另编措辞
    hints = []
    if perm and perm.get("significant") is False:
        hints.append("置换 p ≥ 0.05 → 只能写「探索性」，不得写「排除拟合噪声」")
    if ad:
        verdicts = [str(ev.get("ad_verdict")) for ev in (ad.get("per_model") or {}).values()
                    if isinstance(ev, dict) and ev.get("ad_verdict")]
        if verdicts and all(v != "effective" for v in verdicts):
            hints.append("AD 在所有模型上都未显示判别力 → 不得声称可外推")
        elif len(set(verdicts)) > 1:
            hints.append("AD 结论按模型分裂 → 必须逐模型说明，禁止一句话概称")
    if n_failed:
        hints.append(f"{n_failed} 个模型整模型失败 → 已从表中剔除，不得当作「没跑」")
    if n_crit:
        hints.append("审计有 critical 项 → 先修数据再谈结论")
    if hints:
        lines.append("[禁止/必须]")
        lines.extend(f"  - {h}" for h in hints)

    artifacts = []
    for rel, label in (("report/report.md", "主报告"), ("report/methods_zh.md", "Methods（已可交付，勿改写）"),
                       ("report/reviewer_checklist.md", "审稿清单"), ("tables/tables.xlsx", "表格")):
        if (run / rel).exists():
            artifacts.append(label)
    fig_dir = run / "figures"
    if fig_dir.is_dir() and any(fig_dir.glob("*.png")):
        n_fig = len({p.stem.split("_")[0] for p in fig_dir.glob("*.png")})
        artifacts.append(f"图 {n_fig} 张")
    if artifacts:
        lines.append("[产物] " + " · ".join(artifacts) + f"（{run}）")

    data = {
        "run": str(run), "target": target, "task": task,
        "stages": {k: v.get("seconds") for k, v in stages.items()},
        "gates": {"audit_critical": n_crit, "audit_warn": n_warn,
                  "models_failed": n_failed, "models_total": n_models,
                  "compliance_errors": int(comp.get("n_error", 0) or 0),
                  "figure_qc": n_qc},
        "permutation": {k: perm.get(k) for k in ("p_value", "significant", "n_perm", "mode", "metric")},
        "ad": {"n_groups": ad.get("n_groups"), "n_outside_groups_any": ad.get("n_outside_groups_any"),
               "verdict_mix": ad.get("verdict_mix"), "conclusion": ad.get("conclusion")},
        "conclusion_section": [ln for ln in secs.get("一", []) if ln.strip()],
        "limitations": [ln for ln in secs.get("九", []) if ln.strip()],
        "hints": hints,
        "has_report": bool(md),
    }
    return lines, data


# --------------------------------------------------------------------------- #
# 多目标
# --------------------------------------------------------------------------- #
def _targets(run: Path) -> list[Path]:
    tdir = run / "targets"
    if tdir.is_dir():
        subs = sorted(p for p in tdir.iterdir() if p.is_dir() and (p / "cv").is_dir())
        if subs:
            return subs
    return [run]


def digest_multi(root: Path, max_models: int, max_lim: int, only: str | None) -> tuple[list[str], dict]:
    subs = _targets(root)
    if len(subs) == 1 and only is None:
        return digest(subs[0], max_models, max_lim)

    lines = [f"[run] {root.name} · {len(subs)} 个目标 · 多目标 fan-out（各目标独立产物）"]
    data = {"run": str(root), "targets": {}}
    rows = []
    for sub in subs:
        audit = _json(sub / "audit" / "audit.json")
        summary = _csv(sub / "cv" / "metrics_summary.csv")
        perm = _json(sub / "perm" / "permutation.json")
        ad = _json(sub / "ad" / "ad_eval.json")
        cvs = _json(sub / "cv" / "cv_summary.json")
        task = _task_of(summary)
        main = "r2" if task == "regression" else "auc"
        label = {"r2": "R²", "auc": "AUC"}[main]
        best = summary.sort_values("rank").iloc[0] if not summary.empty and "rank" in summary else None
        tgt = audit.get("summary", {}).get("target") or sub.name
        if best is not None:
            rows.append(f"  {tgt:10s} {str(best['model']):8s} {label}={fmt(main, best.get(f'{main}_mean'))}"
                        f" · p={fmt_p(perm.get('p_value')) if perm else '未跑'}"
                        f" · 域外 {ad.get('n_outside_groups_any', '—')}/{ad.get('n_groups', '—')}"
                        f" · 失败 {int(cvs.get('n_failed', 0) or 0)}/{int(cvs.get('n_models', 0) or 0)}")
        else:
            rows.append(f"  {tgt:10s} 无 cv 结果")
        data["targets"][str(tgt)] = {"dir": str(sub), "best": None if best is None else str(best["model"]),
                                     "p_value": perm.get("p_value")}
    lines.append("[各目标最优（不做跨目标排序）]")
    lines.extend(rows)
    lines.append("  展开某一个目标：--run-dir <该目标子目录>，或加 --target <目标名>")

    if only:
        for sub in subs:
            if only in sub.name or _json(sub / "audit" / "audit.json").get("summary", {}).get("target") == only:
                d_lines, d = digest(sub, max_models, max_lim)
                lines.extend([""] + d_lines)
                data["expanded"] = d
                break
    return lines, data


# --------------------------------------------------------------------------- #
# 预测结果摘要
# --------------------------------------------------------------------------- #
def predictions(path: Path) -> tuple[list[str], dict]:
    df = _csv(path)
    if df.empty:
        return [f"[预测] 读不了 {path}（空表或格式不对）"], {}
    lines = [f"[预测] {path.name} · {len(df)} 行 · 列 {list(df.columns)[:8]}"
             + ("…" if len(df.columns) > 8 else "")]
    if "ad_flag" in df.columns:
        n_out = int((pd.to_numeric(df["ad_flag"], errors="coerce") == 1).sum())
        lines.append(f"  适用域：{n_out}/{len(df)} 行在域外（{n_out / len(df) * 100:.1f}%）"
                     + ("→ 域外只能作参考，不能写进结论" if n_out else ""))
    pcol = "prediction" if "prediction" in df.columns else None
    if pcol:
        s = pd.to_numeric(df[pcol], errors="coerce").dropna()
        if not s.empty:
            lines.append(f"  预测分布：min {s.min():.4g} · 中位 {s.median():.4g} · max {s.max():.4g}")
    for c in df.columns:
        if c.startswith("proba") or c.startswith("p") and c[1:].isdigit():
            s = pd.to_numeric(df[c], errors="coerce").dropna()
            if not s.empty:
                lines.append(f"  {c}：中位 {s.median():.3f} · ≥0.5 的比例 {(s >= 0.5).mean() * 100:.0f}%")
            break
    lines.append("  前 3 行（只挑结果列，不带光谱）：")
    keep = [c for c in df.columns if c in ("sample_id", "id", "prediction", "proba_max", "ad_flag")
            or (c.startswith("proba") and c not in ("proba_max",))]
    if not keep:
        keep = list(df.columns)[-4:]
    for _, r in df.head(3).iterrows():
        cells = [f"{k}={r[k]:.4g}" if isinstance(r[k], (int, float)) else f"{k}={r[k]}" for k in keep]
        lines.append("    " + "  ".join(cells))
    return lines, {"n_rows": len(df), "columns": list(df.columns)}


def main() -> int:
    setup_console()
    ap = argparse.ArgumentParser(description="跑完看这个：≤60 行结论摘要")
    ap.add_argument("--run-dir", required=True, help="run 目录（根目录或 targets/0N_xxx 子目录）")
    ap.add_argument("--target", default=None, help="多目标时展开指定目标")
    ap.add_argument("--max-models", type=int, default=3, help="模型表保留前几名（默认 3）")
    ap.add_argument("--max-limitations", type=int, default=6, help="局限最多列几条（默认 6）")
    ap.add_argument("--predictions", default=None, help="顺带摘要一份 predict.py 的输出")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    run = Path(args.run_dir)
    if not run.is_dir():
        print(f"不是目录：{run}")
        return 2

    lines, data = digest_multi(run, args.max_models, args.max_limitations, args.target)
    if args.predictions:
        plines, pdata = predictions(Path(args.predictions))
        lines.extend([""] + plines)
        data["predictions"] = pdata

    if args.json:
        print(json.dumps(_json_safe(data), ensure_ascii=False, indent=2,
                         default=str, allow_nan=False))
    else:
        print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
