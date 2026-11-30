#!/usr/bin/env python
# Copyright 2026 The research-ml-modeling Authors
# SPDX-License-Identifier: Apache-2.0
"""文档 / 错误码 / 图表目录检索：把「整份读 references」换成「只取那一节」。

    python tools/docq.py --toc                     # 13 行：每个文件干什么、有哪些节
    python tools/docq.py 分组 泄漏                  # 只回命中的小节（≤3 条、每条 ≤25 行）
    python tools/docq.py --error E-CFG-045         # 码 → 抛错行 + 消息 + 修法 + 文档节
    python tools/docq.py --figures                 # F1..F9（从 sml.plots.FIGURE_INDEX 现取）
    python tools/docq.py --tables                  # T1..T7（从 report.build_tables 现取）

references 合计 2,253 行 / 106 KB，整份读一次就是一次任务的全部预算。这里按标题切节，
只回你要的那几行，并给出 ``file:line`` 便于原文核对。
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKILL = ROOT / "SKILL.md"
REFS = sorted((ROOT / "references").glob("*.md"))
SCRIPTS = ROOT / "scripts"

HEADING = re.compile(r"^(#{2,4})\s+(.+?)\s*$")


def _sections(path: Path) -> list[dict]:
    """按 #/##/### 切节，返回 {line, level, title, body:[...]}。"""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out: list[dict] = []
    cur = None
    for i, line in enumerate(lines, start=1):
        m = HEADING.match(line)
        if m:
            if cur:
                out.append(cur)
            cur = {"line": i, "level": len(m.group(1)), "title": m.group(2), "body": []}
        elif cur is not None:
            cur["body"].append(line)
    if cur:
        out.append(cur)
    return out


def _files() -> list[Path]:
    return ([SKILL] if SKILL.exists() else []) + REFS


def _rel(p: Path) -> str:
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def cmd_toc(needle: str | None) -> int:
    rows = []
    for f in _files():
        text = f.read_text(encoding="utf-8")
        heads = [s["title"] for s in _sections(f)]
        n_lines = text.count("\n") + 1
        rows.append((f, n_lines, heads))
    if needle:
        n = needle.casefold()
        rows = [r for r in rows if n in _rel(r[0]).casefold()
                or any(n in h.casefold() for h in r[2])]
        if not rows:
            print(f"没有文件名或标题匹配 {needle!r}。")
            return 1
        for f, n_lines, heads in rows:
            print(f"\n{_rel(f)}  {n_lines} 行")
            for h in heads:
                print(f"  · {h}")
        return 0
    total = sum(r[1] for r in rows)
    nchars = sum(len(r[0].read_text(encoding="utf-8")) for r in rows)
    n_ref = sum(1 for r in rows if r[0].name != "SKILL.md")
    print(f"共 {len(rows)} 个文档（SKILL.md + {n_ref} 个 reference）/ {total} 行 / "
          f"{nchars / 10000:.1f} 万字符。按需检索，别整份读。\n")
    for f, n_lines, heads in rows:
        joined = " | ".join(heads)
        if len(joined) > 110:
            joined = joined[:110] + "…"
        print(f"{_rel(f):38s} {n_lines:4d} 行  {joined}")
    print("\n用法：docq.py <关键词>   /   docq.py --toc <文件名片段>   /   docq.py --error E-XXX-000")
    return 0


def cmd_search(keywords: list[str], max_hits: int, max_lines: int) -> int:
    kws = [k.casefold() for k in keywords if k.strip()]
    if not kws:
        print("给个关键词，例如：docq.py 分组 泄漏")
        return 2
    scored = []
    for f in _files():
        for sec in _sections(f):
            blob = (sec["title"] + "\n" + "\n".join(sec["body"])).casefold()
            score = sum(blob.count(k) for k in kws)
            if score:
                scored.append((score, f, sec))
    if not scored:
        print(f"没命中：{', '.join(keywords)}。试试 docq.py --toc 看有哪些节。")
        return 1
    scored.sort(key=lambda t: (-t[0], -len(t[2]["body"])))
    for score, f, sec in scored[:max_hits]:
        body = [ln for ln in sec["body"] if ln.strip()]
        shown = body[:max_lines]
        print(f"\n{_rel(f)}:{sec['line']}  {'#' * sec['level']} {sec['title']}")
        print("\n".join(shown))
        if len(body) > len(shown):
            print(f"…（本节共 {len(body)} 行，这里给前 {len(shown)} 行；需要全文读 {_rel(f)}:{sec['line']}）")
    if len(scored) > max_hits:
        others = ", ".join(f"{_rel(f)}:{s['line']}" for _, f, s in scored[max_hits:max_hits + 4])
        print(f"\n另有 {len(scored) - max_hits} 处命中：{others}")
    return 0


def cmd_error(code: str, max_lines: int) -> int:
    code = code.strip().upper()
    if not code:
        print("给个错误码，例如：docq.py --error E-CFG-045")
        return 2
    hits = []
    for py in sorted(SCRIPTS.rglob("*.py")):
        try:
            lines = py.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for i, line in enumerate(lines):
            if code in line:
                hits.append((py, i + 1, lines))
    # 注释里提到这个码不算抛错点：先只留非注释行，实在没有再退回全部
    real = [h for h in hits if not h[2][h[1] - 1].strip().startswith("#")]
    hits = real or hits

    def _score(h) -> tuple:
        py, ln, lines = h
        cur = lines[ln - 1]
        prev = lines[ln - 2] if ln >= 2 else ""
        strong = 2 if ("raise" in cur or "raise" in prev or "ConfigError(" in cur) else 0
        return (-(strong + (1 if "sml" in py.parts else 0)), len(str(py)), ln)

    hits.sort(key=_score)
    if not hits:
        found = set()
        for py in SCRIPTS.rglob("*.py"):
            found.update(re.findall(r"E-[A-Z]+-\d{3}", py.read_text(encoding="utf-8", errors="ignore")))
        same = sorted(c for c in found if c.startswith(code.rsplit("-", 1)[0]))
        print(f"代码里没有 {code}。")
        if same:
            print("同前缀的码：" + ", ".join(same[:12]))
        return 1

    for py, ln, lines in hits[:3]:
        text = lines[ln - 1].rstrip()
        print(f"\n{_rel(SCRIPTS / py.name) if py.parent == SCRIPTS else _rel(py)}:{ln}")
        print(f"  {text.strip()}")
        # 多行消息：把紧跟的字符串行也带出来（最多 8 行），到空行或新语句为止
        for extra in lines[ln:ln + 8]:
            s = extra.strip()
            if not s or (s.startswith(("def ", "class ", "return ", "if ", "for ")) and not s.startswith(("f\"", "\""))):
                break
            if s.startswith(("\"", "f\"", "'", "f'", ")", "))")) or text.rstrip().endswith(("(", ",")):
                print(f"  {s}")
            else:
                break

    doc_hits = []
    for f in REFS:
        for sec in _sections(f):
            blob = sec["title"] + "\n" + "\n".join(sec["body"])
            if code in blob:
                doc_hits.append((f, sec))
    if doc_hits:
        f, sec = doc_hits[0]
        body = [ln for ln in sec["body"] if ln.strip()][:max_lines]
        print(f"\n--- 文档：{_rel(f)}:{sec['line']}  ## {sec['title']}")
        print("\n".join(body))
        if len(doc_hits) > 1:
            print(f"（另有 {len(doc_hits) - 1} 处文档提及，未展开）")
    else:
        print("\n--- 文档：references 里没有这个码的专节；以上异常消息已包含修法。")
    return 0


def cmd_figures() -> int:
    sys.path.insert(0, str(SCRIPTS))
    try:
        from sml.plots import FIGURE_INDEX  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        print(f"导入 sml.plots 失败：{exc}")
        return 2
    print(f"{len(FIGURE_INDEX)} 张图（真源：scripts/sml/plots.py 的 FIGURE_INDEX，非手抄）")
    for k in sorted(FIGURE_INDEX):
        print(f"{k}  {FIGURE_INDEX[k]}")
    print("\n每张图输出 png(300dpi) + pdf(矢量)；F9 仅分类任务。")
    return 0


def cmd_tables() -> int:
    src = (SCRIPTS / "sml" / "report.py").read_text(encoding="utf-8")
    comment = None
    rows: list[tuple[str, str]] = []
    seen: set[str] = set()
    for line in src.splitlines():
        cm = re.search(r"#\s*(T\d+[a-z]?)[：:]\s*(.+)", line)
        if cm:
            comment = cm.group(2).strip()
        for pat in (r'tables\["(T\d+[a-z]?_[A-Za-z0-9_]+)"\]',
                    r'out\["(T\d+[a-z]?_[A-Za-z0-9_]+)"\]',
                    r'"(T\d+[a-z]?_[A-Za-z0-9_]+)"\s*:'):
            for name in re.findall(pat, line):
                if name not in seen:
                    seen.add(name)
                    rows.append((name, comment or ""))
    if not rows:
        print("没解析到表清单，请直接看 scripts/sml/report.py 的 build_tables。")
        return 1

    def _ord(n: str) -> tuple[int, str]:
        m = re.match(r"T(\d+)([a-z]?)", n)
        return (int(m.group(1)) if m else 99, m.group(2) if m else "")

    rows.sort(key=lambda r: _ord(r[0]))
    print(f"{len(rows)} 张表（真源：scripts/sml/report.py 的 build_tables / _classification_detail，非手抄）")
    for name, desc in rows:
        print(f"{name:26s} {desc}")
    print("\n输出：tables/<name>.csv + tables/tables.xlsx；T2 是 repeat 均值口径，F1/F3 是池化口径。")
    print("T7/T7b/T8 仅分类任务（混淆矩阵、逐类报告、阈值敏感性）。")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="references / 错误码 / 图表目录检索")
    ap.add_argument("keywords", nargs="*", help="关键词（可多个，任一命中即算）")
    ap.add_argument("--toc", nargs="?", const="", default=None, metavar="FILE",
                    help="列出文档目录；给文件名片段则展开该文件的全部标题")
    ap.add_argument("--error", default=None, metavar="CODE", help="按错误码查抛错点与文档")
    ap.add_argument("--figures", action="store_true", help="列出 F1..F9")
    ap.add_argument("--tables", action="store_true", help="列出 T1..T7")
    ap.add_argument("--max-hits", type=int, default=3)
    ap.add_argument("--max-lines", type=int, default=25)
    args = ap.parse_args()

    if args.toc is not None:
        return cmd_toc(args.toc or None)
    if args.error:
        return cmd_error(args.error, args.max_lines)
    if args.figures:
        return cmd_figures()
    if args.tables:
        return cmd_tables()
    return cmd_search(args.keywords, args.max_hits, args.max_lines)


if __name__ == "__main__":
    raise SystemExit(main())
