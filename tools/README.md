# tools/ — 只读辅助脚本（不在三哈希范围内）

管线本身（`scripts/`）已经把所有计算做完了。这四个脚本解决的是另一类开销：**agent 为了
"知道该干什么、刚才发生了什么"而读进来的一大堆文件**。

它们**只读产物、只打印**，不重算任何指标、不写 run 目录、不参与 `code_sha256`，因此
加进来不会改变任何一次 run 的结果，也不会让旧 run 的 `--resume` 失效。

| 脚本 | 一行用法 | 替代了 |
|---|---|---|
| `check.py` | `python tools/check.py` | 读 `selfcheck.py` 的 129 行输出（63 项 × 2 行） |
| `intake.py` | `python tools/intake.py --data X.csv --target Y` | 自己打开原始表、手算样品数/重复测量/任务类型 |
| `brief.py` | `python tools/brief.py --run-dir runs/<id>` | 通读 `report.md`（150–180 行）+ 4 个 stage JSON |
| `docq.py` | `python tools/docq.py --toc` / `<关键词>` / `--error E-CFG-045` | 整份读 `references/*.md`（12 文件 / 6.4 万字符） |

## 为什么它们不会与报告"各说一套"

- `brief.py` 的结论句**直接从 `report/report.md` 抽对应章节**（一、六、七、九），不是重新生成；
  数字取自已落盘的 `cv/*.csv`、`perm/permutation.json`、`ad/ad_eval.json`。
- `check.py` 只读 `selfcheck.py --json-out` 写出的结果，不复制任何断言。
- `docq.py --figures/--tables` 从 `sml.plots.FIGURE_INDEX` 与 `report.build_tables` 的代码常量
  重新生成清单，因此不会像手抄文档那样过期。
- `intake.py` 只做**建议**（明确标注「需确认」），不写配置、不开跑。

## 自测

```bash
python tools/_selftest.py --data <真实数据表> --run-dir <跑完的 run>
```

17 项断言：工具与报告同源、错误码能定位到抛错行、brief ≤60 行、数值与
`metrics_summary.csv` 经 `present.fmt` 后一致；另含 `predict_frame` 的缺失值回填回归
（pandas 3 只读数组会在这里崩）。

## 边界

- 不要在这四个脚本里做指标计算。要改口径就改 `scripts/`，那边有自检与复现哈希兜着。
- `intake.py` 的分组键识别**只认显式指定与名称命中**；其余只报"疑似"，因为猜错分组键会
  直接改变 CV 结果（把 24 小时当成 24 个样品）。
