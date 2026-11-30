# research-ml-modeling

> 仓库地址已改为 `chemometrics-agent-skill`（旧地址自动 301 跳转）；技能名 `research-ml-modeling` 与插件包 `dsh-research-ml-modeling` 不变。

**审稿级机器学习预测建模**：把「原始表格 → 数据审计 → 嵌套分组交叉验证 → 置换检验 → 适用域 → 论文级图表 + Methods 草稿 + 审稿质疑清单」固化成一条命令。

面向材料、化学、光谱（NIR / FTIR / Raman / XRD / XPS / UV-Vis）与配方工艺参数等表格数据的回归与分类。也适用于任何"样本少、维度高、同一批次/同一样品测了多次"的实验数据。

**关键词**：化学计量学 chemometrics · 近红外 NIR 定量建模 · 中红外 FTIR · 拉曼 Raman · XRD · PLS / PCR 回归 · 分组交叉验证 · 嵌套交叉验证 · 重复交叉验证 · 数据泄漏 data leakage · 适用域 applicability domain · Williams plot · Hotelling T² · Y 随机化置换检验 · VIP 变量重要性 · RPD / RPIQ · 光谱预处理 SNV / MSC / SG / airPLS · 小样本高维回归 · 论文 Methods 撰写 · 审稿意见回复

> **这是一个 Agent Skill，不是要你自己敲命令的 CLI。**
> 装进支持 Agent Skills 的 agent（Claude Code、Codex、Cursor、DeepSeek Harness 等）之后，
> 你只要说「用这批 NIR 数据做个水分预测，按审稿标准来」，agent 会自己读 `SKILL.md`、
> 判断该走哪几个 stage、跑脚本、把 Gate 拦住的问题原话报给你。
> 下面「快速开始」里那些命令是**给 agent 调的**，也是你想自己复核时的入口——不是使用前提。

---

## 它解决什么

化学计量学论文最容易死在三个地方，而且都死在方法学，不是死在模型：

1. **同一样品测了多次，随机划分就泄漏**——R² 虚高，审稿人一问"你的分组键是什么"就答不上来
2. **调参和评估用的是同一批折**——R² 是调出来的，不是测出来的
3. **没有不确定度、没有适用域**——"新样品能不能用"无法回答

这套管线把每个漏洞都做成了**会拦你的 Gate**，而不是写在文档里的建议：

| Gate | 触发后果 |
|---|---|
| 审计发现目标泄漏 / ID 当特征 | 报 `critical`，必须先修才能往下走 |
| 置换检验 p ≥ 0.05 | 报告强制写明「不能排除拟合噪声」 |
| 适用域被判定无效 | 禁止宣称模型可外推，写入 limitations |
| 最优模型与次优差异不显著 | 全文只能写「性能相当」，不许写「X 优于 Y」 |

## 安装

**方式一：任何支持 Agent Skills 的 agent（`npx skills`，一条命令）**

```bash
npx skills add xingwang0/chemometrics-agent-skill -g       # 装到用户级
npx skills add xingwang0/chemometrics-agent-skill --list   # 只看仓库里有哪些 skill
```

Claude Code、Codex、Cursor、OpenCode 读的是同一套 `SKILL.md`，装一次自动落到各自的 skills 目录，不用为每个 agent 重装。**你装这一次**还会把它登记进 [skills.sh](https://skills.sh) 目录——别人的 agent 用 `find-skills` 搜「chemometrics」「NIR 建模」时才找得到它。

Claude Code 也可以用插件市场（本仓库根目录的 `SKILL.md` 按单技能插件加载）：

```
/plugin marketplace add xingwang0/chemometrics-agent-skill
/plugin install chemometrics-agent-skill@chemometrics-agent-skill
```

**方式二：DeepSeek Harness 插件（一条命令）**

```bash
dsh plugin --profile desktop add github:xingwang0/chemometrics-agent-skill
```

装的是 `dsh-research-ml-modeling`：加载时把本仓库的 `SKILL.md` 注册成 skill，`references/`、`scripts/`、`assets/` 随包走，**不往 `~/.dsh/skills` 复制**，升级插件即升级技能。装完**新开会话**才生效。

> 已经用方式三装过同名 skill 的，二者留一个就行——同名技能会被注册两次。

**方式三：作为 skill 装进 agent**

```bash
# 克隆到 agent 的 skills 目录（按你的 agent 换成实际路径）
git clone https://github.com/xingwang0/chemometrics-agent-skill ~/.claude/skills/research-ml-modeling
# Claude Code  ~/.claude/skills/    DeepSeek Harness  ~/.dsh/skills/
```

已经有一份本地工作副本、又想跟着 git 更新时，用目录链接代替拷贝：

```bash
# Windows（cmd）：建 junction，不占额外空间
mklink /J "%USERPROFILE%\.dsh\skills\research-ml-modeling" "D:\path\to\research-ml-modeling"
# macOS / Linux
ln -s /path/to/research-ml-modeling ~/.claude/skills/research-ml-modeling
```

装好后**新开一个会话**——skill 列表在会话启动时加载，当前会话看不到。

需要 Python 3.11+ 与 `requirements.txt` 里的依赖；装完先跑一次 `selfcheck.py`（63 项）确认环境。

**方式四：不装 skill，直接跑命令行** — 见下方「快速开始」，效果一样，只是得自己决定跑哪几个 stage。

## 快速开始

```bash
# 在仓库根目录执行（agent 内部也是这么调的）

# 1) 先验环境：63 项自检（换机必跑）
python scripts/selfcheck.py

# 2) 再跑通：30 秒冒烟，用合成数据走完全流程
python scripts/run_pipeline.py --config assets/config/smoke.json \
    --out runs/smoke --budget fast

# 3) 换成你的数据
python scripts/run_pipeline.py --config assets/config/regression_spectra.json \
    --data your_data.xlsx --out runs/v1 --budget standard \
    --stages audit,cv,interp,perm,ad,report
```

`selfcheck` 全绿之前不要碰真实数据——它失败的方式不是报错，而是给你一份看起来很漂亮的错数字。

### 四个只读辅助脚本（`tools/`，不参与复现哈希）

管线算数是全自动的，真正费上下文的是「知道该干什么、刚才发生了什么」。这四个脚本就是干这个的，
它们**只读产物、只打印**，加进来不改变任何一次 run 的结果，也不影响旧 run 的 `--resume`：

```bash
python tools/check.py                                          # 自检：全绿只打 2 行（原 129 行）
python tools/intake.py --data your_data.xlsx --target 水分       # 摸底 + 直接给出该跑的命令
python tools/brief.py --run-dir runs/v1                        # 跑完看这个：≤60 行结论
python tools/docq.py --toc                                     # 该读哪个文档 / --error E-CFG-045 查报错
```

`brief.py` 的句子与 `report.md` **逐字同源**（直接抽取，不重新生成），所以它不会和报告各说一套；
`intake.py` 只给「建议（需确认）」，不写配置、不替你开跑。详见 `tools/README.md`。

## 四个预设

| 配置 | 场景 |
|---|---|
| `regression_spectra.json` | 光谱回归（700+ 维，需 SNV/MSC/SG/airPLS） |
| `regression_tabular.json` | 普通表格回归（几十列，DoE / 工艺参数） |
| `classification_tabular.json` | 分类（合格/不合格、相识别），不做 SMOTE |
| `smoke.json` | 合成数据冒烟，验证安装 |

`data.path` 留空时必须用 `--data` 指定文件；也可填相对本文件所在目录的路径。

改参数用 `--set a.b=c`，删列表元素用 `--set-remove`（**不要**用 `--set` 重写整串，漏抄一个字段就泄漏）。字段全表见 `references/config-schema.md`。

## 六个阶段

```
audit → cv → interp → perm → ad → report
```

| 阶段 | 产物 | 关键约束 |
|---|---|---|
| `audit` | `audit/audit.md` | 目标泄漏、ID 当特征 |
| `cv` | `cv/oof_predictions.csv`（唯一真源） | 嵌套分组重复 CV |
| `interp` | VIP / 波段重要性 / 系数稳定性 | — |
| `perm` | `perm/permutation.json` | 样品级置换 y |
| `ad` | `ad/ad_eval.json` | 四法判域 + 有效性检验 |
| `report` | 8 张图 + 10 张表 + Methods 草稿 + 审稿清单 | 每个数字可回溯到 OOF |

## 严谨性红线

**必须做**：按 `sample_id` 分组 CV、嵌套 CV 分离调参与评估、重复 CV 报 mean±sd、按组 bootstrap、Y-randomization、PLS 基线 + RPD/RPIQ、适用域 + 有效性验证、预处理进搜索空间、AD 报独立样品数。

**禁止做**：随机 KFold 报论文结果、用测试折选超参、按行 bootstrap、按行置换 y、只报 GBDT 不报 PLS、剔除域外样本后再报性能、把 OOF 行数当样品数（60 样品 × 3 重复 × 2 repeat = 360 行，会放大 6 倍）。

完整 57 条见 `references/reviewer-checklist.md`；每次运行自动生成带 ✓/⚠ 的 `report/reviewer_checklist.md`。

## 产出物

```
runs/<id>/
├── config.resolved.json  provenance.json      ← 三哈希，改一行代码就失效重跑；多目标时在 targets/01_<目标>/
├── audit/audit.md                             ← 先看这个
├── cv/     oof_predictions.csv · metrics_summary.csv · metrics_ci.csv · comparison.csv
├── perm/permutation.json
├── ad/     ad_eval.json · ad_model.joblib
├── model/  final_model.joblib · model_card.json
├── figures/ F1..F8  png(300dpi) + pdf(矢量)  + figure_qc.json（图件完整性检查）
├── tables/  T1..T6  csv + xlsx
└── report/  report.html（单文件响应式）· report.md · methods_zh.md · methods_en.md ·
            reviewer_checklist.md · compliance.json
```

`report.html` 是新增的主交付物：CSS 全内联、零外链零 JS，断网与审稿系统里都能原样打开；
三档响应式断点 + A4 打印样式；图引用 `../figures/*.png` 原图（不重采样）；每个数字带
`data-raw` 全精度原值，悬停可看来源文件——**页面上看到的是舍入后的，CSV 里存的仍是原始 float**。

要带单位的 RMSE 请在配置里写 `data.target_unit`（如 `"%"`、`"mg/kg"`）。不填时表头与图内轴
标签会明确写「单位未指定」并挂红色徽标，不会静默省掉量纲。

多目标自动按目标拆成独立子 run，**兄弟目标列会从特征里剔除**——否则会用「蛋白」预测「水分」，分数虚高且审计难以识别。

## 数据要求

1. 一行一次测量；`sample_id` 能标识"同一份材料/样品"
2. 角色列（`id / batch / replicate / target`）不进特征矩阵，管线自动剥离
3. 光谱列名写成波数（`4000`、`4008`…），画图和波段分组才不用额外配置
4. 目标缺失行剔除；特征缺失 >50% 的列丢弃；其余列中位数插补（审计会警告）
5. 中文路径可用，但 `--out` 建议 ASCII

## 已知边界

- 不做深度学习（依赖矩阵里没有 torch）
- 不做统计假设检验（ANOVA / t 检验）
- 不做纯图像分割、NLP
- 独立样品 < 15 时只做探索，不下结论

## 常见坑

- `--budget` 只接受 `fast` / `standard` / `thorough`；`smoke` 是**配置名**不是预算档
- `--resume` 按三哈希判定：改任何一个 `.py`（哪怕注释）都会让产物失效重跑，这是故意的
- 中文路径下多进程报 pickle 错，加 `--n-jobs 1`
- 报告里的数字对不上，先怀疑自己手改了表——所有数字都能从 `cv/oof_predictions.csv` 重算

## 常见问题

**同一批样品测了多次，随机划分算不算数据泄漏？**
算。同一个样品同时出现在训练折和验证折里，模型等于见过答案，R² 会虚高。本管线默认按 `sample_id` 分组划分，并把调参折与评估折分开（嵌套 CV）；把「样品数 × 重复次数」当样本数报也会在审计阶段被拦。

**审稿人质疑 R² 是调参调出来的，怎么回应？**
给嵌套交叉验证的结果——外层只评估、内层才调参；配 `cv/metrics_summary.csv` 的 mean±sd 与按组 bootstrap 置信区间，再附 Y 随机化置换检验的 p 值（`perm/permutation.json`），说明模型显著优于随机打乱标签。

**新样品能不能直接拿来预测？**
看适用域。`ad/ad_eval.json` 用 Hotelling T²、Q 残差、kNN 距离、Williams 杠杆四种方法判域，并检验「域外误差是否真的更大」。判定无效时报告会禁止宣称模型可外推——这是 Gate，不是建议。

**PLS 和梯度提升树该报哪个？**
两个都报。管线强制保留 PLS 基线并给 RPD / RPIQ，不允许只报树模型的提升幅度——化学计量学的审稿人默认要看到线性基线。

**同时有好几个目标（比如水分和蛋白）要跑几次？**
一次运行。配置里给多个 target，每个目标各自走一遍 CV / 置换 / 判域，报告按目标分开出。

**支持什么数据格式？**
CSV 与 Excel（`.xlsx` / `.xls` / `.xlsm`），一行一次测量，光谱列名写成波数（`4000`、`4008`…）。不做图像、不做深度学习。

## 许可

Apache License 2.0，见 `LICENSE` 与 `NOTICE`。允许商用与修改，须保留版权声明并标注改动；不授予商标权；AS IS，不提供任何担保。

**全部输出（指标表、图表、Methods 草稿、审稿清单）都是计算产物，投稿前必须人工核对**样品来源、仪器型号与测量条件、指标口径。

本项目**未针对**监管申报（ICH / USP / CLSI / GB）、临床诊断、生产实时控制等场景做过验证，不要把管线输出直接当作上述用途的判定依据。**作者不对据此作出的科研结论、生产决策、监管申报或商业交付承担任何责任。** 上述免责受适用法律约束；中国法下依法不得排除的责任（故意或重大过失致财产损失）不因本声明而免除。

引用时请注明版本号（对应 GitHub Release，如 `v1.2.1`）与对应 run 目录下 `provenance.json` 的三哈希。机器可读的引用信息见 `CITATION.cff`。
