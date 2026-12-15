---
name: research-ml-modeling
description: "Reviewer-grade ML modelling for NIR/FTIR/Raman/XRD/XPS/UV-Vis spectra and tabular regression or classification: grouped and nested cross-validation, repeated CV, Y-randomization permutation tests, applicability domain (Hotelling T2, Q residuals, kNN distance, Williams leverage), RPD/RPIQ/VIP, PLS/PCR baselines, cluster bootstrap confidence intervals, publication-quality figures, Methods draft, reviewer rebuttal checklist. Use when the user asks for chemometrics or NIR/FTIR/Raman/XRD modelling, a PLS or PCR calibration, an applicability domain or Williams plot, a permutation test, RPD/VIP, or is answering reviewers about data leakage, overfitting, repeated measurements or batch effects. 科研级机器学习预测建模：近红外 NIR、红外 FTIR、拉曼 Raman、XRD、XPS、UV-Vis 光谱建模，配方/工艺参数等表格数据的回归与分类，论文 Methods 撰写，审稿质疑回应，RPD / VIP / 适用域 / 置换检验 / 分组交叉验证 / 数据泄漏。"
description_en: "Reviewer-grade machine-learning predictive modelling for materials, chemistry and spectroscopy (NIR, FTIR, Raman, XRD, XPS, UV-Vis) and general tabular regression/classification. Provides grouped and nested cross-validation, repeated CV, Y-randomization permutation tests, applicability domain (Hotelling T2, Q residuals, kNN distance, Williams leverage), calibration, cluster-bootstrap confidence intervals, multiple-comparison correction, publication-quality figures, a draft Methods paragraph and a reviewer-response checklist."
version: "1.2.14"
license: "Apache-2.0"
license_url: "https://www.apache.org/licenses/LICENSE-2.0"
allowed-tools: Read, Write, Edit, Glob, Grep, Bash
agent_created: true
---

# research-ml-modeling

把「审稿级严谨」的预测建模流程固化成一条命令：**原始表格 → 数据审计 → 嵌套分组 CV → 置换检验 → 适用域 → 论文级图表 + Methods 草稿 + 审稿清单**。

不适用于：纯统计假设检验（ANOVA/t 检验）、深度学习训练（本机无 torch）、图像分割、NLP。

## 省 token 的执行顺序（强制，违反会让上下文爆掉）

推理该由模型做的部分（选阈值、判断能不能宣称最优）管线已经做完并落盘；下面这些**不需要你思考，只需要跑一行**：

| 步骤 | 跑这个 | 不要做 |
|---|---|---|
| ① 环境自检 | `python tools/check.py` → 全绿只打 2 行 | 不要读 63 项 × 2 行的原始输出 |
| ② 数据摸底（回答「拿到数据先问 5 个问题」） | `python tools/intake.py --data X.csv --target Y` | **不要 Read 原始数据文件**、不要自己写 pandas 统计 |
| ③ 预演 | `python scripts/run_pipeline.py ... --dry-run`，只读「折数」与「拟合次数」两行 | 不要逐行读模型表 |
| ④ 正式跑 | `--stages audit,cv,interp,perm,ad,report` | — |
| ⑤ 看结果 | `python tools/brief.py --run-dir <run>` → ≤60 行 | 不要通读 `report.md`（150 行）；**`report.html` 只给人看，不读** |
| ⑥ 报错 | `python tools/docq.py --error E-XXX-000` | 不要读 `troubleshooting.md`（400 行） |
| ⑦ 查规范/图表目录 | `python tools/docq.py <关键词>` / `--figures` / `--tables` | **禁止整份读 `references/*.md`**（12 个文件 / 6.4 万字符） |
| ⑧ 交付文字 | `methods_zh.md` / `methods_en.md` / `reviewer_checklist.md` 已自动生成 | **直接交付，禁止改写或重写**；只有仪器型号、伦理审批等外部信息可追加 |

`brief.py` 里每条结论都与 `report.md` 逐字同源（直接抽取，不重新生成），所以**回答用户时用它的句子，不要重新组织数字**。只有当 brief 明确指向某章时才去读 `report.md` 的那一节。

## 路径与首次使用

```
解释器  python                # 验证环境 3.14.7，版本矩阵见 references/environment.md
技能根  /path/to/research-ml-modeling
```

**换机或换人**：把上面两行换成自己的，先 `python tools/check.py`（内部就是 `scripts/selfcheck.py` 的 63 项），全绿再动数据——自检失败不报错，只会给出看起来正常的错数字。

Python 3.14.7 + sklearn 1.9.1 + xgboost/lightgbm/catboost + shap + matplotlib。
**没有** PyYAML / statsmodels / optuna / imbalanced-learn / torch / kaleido —— 不要写依赖它们的代码。

**升级提示**：旧 run（≤1.2.4）的 `ad/ad_model.joblib` 是坏的（拿待判样品自己当杠杆参考集），必须 `--stages ad,report` 重出；`permutation.mode=full` 现在显式报 `E-CFG-045`。逐版本变更见 `CHANGELOG.md`。

## 不适用场景（1.2.12 明确）

本技能做的是**宽表 + 数值特征 + 回归/二分类/多分类**。下面这些能"跑完"，但结论是错的，审计会给 `warn`，**不要照抄结果**：

| 场景 | 会发生什么 | 该怎么办 |
|---|---|---|
| **时间序列**（按时间连续采样） | 按行随机分折把相邻时点分到训练/测试两侧，OOF 失真。实测 Appliances：随机 R²=0.360 vs 按天外推 0.220，**虚高 0.14**，模型排名会翻转 | 把时间列写成 `data.batch_col` + `split.strategy=holdout_batch`（留末段）；没有 walk-forward / 自回归 |
| **图像** | 像素被当"波段"，`interp/importance.csv` 会输出 `kind=band`；无卷积、无空间邻接 | 换图像模型；解释性产物不可引用 |
| **多标签**（一行多个标签） | 只支持二元相关法。**其余标签列会留在特征矩阵里**，实测把 AUC 抬高 0.06–0.07 | 用 `data.exclude_from_features` 排除其余标签列；不能声称做了"多标签学习" |
| **生存分析 / 计数 / 有序多分类** | 目标被当普通回归或分类，删失、偏移量、类别顺序都没建模 | 换专门的模型族 |

审计的 `scope` 组会点名「疑似时间序列」「疑似多标签」「疑似图像/像素矩阵」；看到就别往下走，先改数据组织方式。

## 拿到数据先问 5 个问题

`tools/intake.py` 已按同样规则自动回答并给出命令，人只需确认：

| 问题 | 答案 → 必须做的事 |
|---|---|
| 有多少**独立样品**？（不是光谱条数） | < 15 → 只做探索，不下结论；15–30 → 外层 3 折；> 30 → 5 折 |
| 同一样品是否测了多次？ | 是 → **必须有 `sample_id`**，否则 R² 虚高（见 `references/validation-protocols.md`） |
| 有没有批次/仪器/日期？ | 有 → 主结果 `nested_group`，另跑 `loo_batch` 作真外推 |
| 回归还是分类？ | 分类 → 检查类别不平衡；阳性类要用 `task.label_order` 显式指定 |
| 要不要外推到新样品？ | 要 → 必须看适用域（`ad/`）且验证其有效性 |

## 三条命令

```bash
PY="python"                                    # 换成你自己的解释器
ROOT="/path/to/research-ml-modeling"
DATA="/path/to/your_spectra.xlsx"

$PY "$ROOT/tools/check.py"                     # 1) 自检（内部 63 项，全绿 2 行）
$PY "$ROOT/tools/intake.py" --data "$DATA" --target 含量    # 2) 摸底 + 生成命令

$PY "$ROOT/scripts/run_pipeline.py" --config "$ROOT/assets/config/regression_spectra.json" \
    --data "$DATA" --dry-run                   # 3) 预演：只审计 + 报要拟合多少次
$PY "$ROOT/scripts/run_pipeline.py" --config "$ROOT/assets/config/regression_spectra.json" \
    --data "$DATA" --out runs/nir_v1 --budget standard \
    --stages audit,cv,interp,perm,ad,report    # 4) 正式跑

$PY "$ROOT/tools/brief.py" --run-dir runs/nir_v1          # 5) 先看这 60 行
```

`--config` 有 4 个预设：`regression_spectra`、`regression_tabular`、`classification_tabular`、`smoke`（1 分钟冒烟）。
改参数用 `--set a.b=c`，不要手写整份配置；字段全表见 `references/config-schema.md`。

**列表列要用 `--set-remove` 删元素，别用 `--set` 重写整串**：`--set` 对列表是整体替换，做「去掉 time 的敏感性运行」时漏抄 `data.drop_cols` 里的任何一个字段，那个字段就回到特征矩阵里——泄漏就是这么来的。

```bash
$PY "$ROOT/scripts/run_pipeline.py" --config ... --set-remove data.drop_cols=time
$PY "$ROOT/scripts/run_pipeline.py" --config ... --set split.repeats=10 --set permutation.n_perm=1000
```

## 模型注册表（kind × 任务）

同一个 `kind` 按任务自动落到对应估计器，**能力边界是显式的**：写错在开跑前就报错，不会"跑了两小时、结果表里少了一个模型"。

| kind | 回归 | 分类 | 备注 |
|---|---|---|---|
| `pls` | PLS 回归 | PLS-DA（有概率） | 强制基线，删不掉 |
| `pcr` | PCA + OLS | PCA + 逻辑回归 | `n_components` 按折内样本数裁到合法上界 |
| `ridge` `lasso` `enet` `knn` `rf` `et` `gbr` `xgb` `lgbm` `cat` `svr` | ✓ | ✓ | `svr` 分类下落 SVC；`lasso`/`enet` 分类下变 L1/ElasticNet 逻辑回归，超参是 `C` 不是 `alpha` |
| `gp` | GP 回归 | GP 分类（Laplace） | 分类无 `alpha`；O(n³)，高维光谱慎用 |
| `logreg` `svc` `ridge_clf` `gnb` `lda` | **明确拒绝**（`E-MOD-003`） | ✓ | 分类器拟合连续 y 只会得到 `Unknown label type` |

**搜索键规则**：键一律写**参数名**（`model__` 前缀由程序加），嵌套估计器写完整路径；开跑前用 `set_params` 校验，拼错报 `E-MOD-002` 并给最接近候选名（xgboost/catboost 会**静默接受**未知 kwarg，这一步不能省）；`fixed` 优先于 `search`，按末级参数名匹配。

**概率三态**：模型若无原生 `predict_proba`（只有 `decision_function`），打分器自动换 `balanced_accuracy`，Brier/ECE/log-loss 与 F5 按缺失处理（`proba_kind=decision`），AUC/AP 照常——绝不用 sigmoid 假概率算 Brier。

## 六阶段与 Gate

| 阶段 | 做什么 | 产物 | Gate（不满足就别往下走） |
|---|---|---|---|
| `audit` | 数据审计 | `audit/audit.md` | 有 `critical`（目标泄漏/ID 当特征）必须先修；默认在 audit 后以 `E-GATE-001` 拦截，不进入 cv（确认接受风险才加 `--allow-critical`，critical 仍写入报告顶部与 brief 门禁） |
| `cv` | 嵌套分组重复 CV | `cv/oof_predictions.csv`（唯一真源） | 失败折 > 20% 要查原因；整模型全失败会在报告顶部告警并从表中剔除 |
| `interp` | 波段重要性/VIP/系数稳定性 | `interp/*.csv` | — |
| `perm` | Y-randomization | `perm/permutation.json` | p ≥ 0.05 必须写"不能排除拟合噪声" |
| `ad` | 适用域 + 有效性验证 | `ad/ad_scores.csv`、`ad/ad_eval.json` | `ad_effective=false` 时禁止宣称可外推 |
| `report` | 图/表/报告/Methods | `report/report.md`、`figures/F1..F9`（F2 仅回归、F9 仅分类；无原生概率接口的模型胜出时 F5 省略并在报告说明） | 数字必须能回溯到 OOF |

单跑某个阶段：`--run-dir <已有 run 目录>`（此时不需要 `--config`）。

## 数据最小契约（5 条硬规则）

1. **一行一次测量**；`sample_id` 必须能标识"同一份材料/样品"。
2. 角色列（`id / batch / replicate / target`）绝不进特征矩阵——管线自动剥离。
3. 光谱列名写成波数（`4000`、`4008`…），画图与波段分组才不需要额外配置。
4. 目标缺失的行会被剔除；特征缺失 > 50% 的列被丢弃；其余用列中位数插补（审计会警告）。
5. 中文路径可用，但 `--out` 建议 ASCII；多进程报 pickle 错就 `--n-jobs 1`。

细节（长表、批次复合键、多目标、NA 取值）见 `references/data-format.md`。

## 严谨性红线

| 必须做 | 视情况做 | 禁止做 |
|---|---|---|
| 分组 CV（按 sample_id） | 留一批次外部验证 | 随机 KFold 报论文结果 |
| 嵌套 CV（调参与评估分离） | 重复 10 次（`--budget thorough`） | 用测试折选超参/定阈值 |
| 重复 CV 报 mean±sd（先按 repeat 聚合） | 多模型比较 + BH 校正 | 把 R×k 折混算 sd |
| 按组（cluster）bootstrap CI | DeLong（仅参考） | 按行 bootstrap |
| Y-randomization（样品级置换） | 波段级特征置换的 FDR | 按行置换 y |
| PLS 基线 + RPD/RPIQ | GP/贝叶斯优化 | 只报 GBDT 不报 PLS |
| 适用域 + 有效性验证 | 域外样本单独报性能 | 剔除域外样本后再报性能 |
| 预处理进搜索空间（`prep__which`） | 波段裁剪也作为候选 | 在全量数据上 fit 预处理 |
| AD 报**独立样品数**（含判定规则） | 同时给"多数测量越界"口径 | 把 OOF 行数当样品数（60 样品×3 重复×2 repeat=360 行，放大 6 倍） |
| 同页出现两个口径就标注（表=repeat 均值，图=OOF 池化） | 图注直接写口径 | 图 0.971 与表 0.969 并列却不解释 |

方法学理由见 `references/validation-protocols.md`、`metrics-and-inference.md`、`applicability-domain.md`、`interpretation.md`。

## 两个可选开关（默认关闭，开了会改抽样）

默认配置 = 历史行为，结果逐位可复现。只有明确要"更严格的抽样语义"时才打开，开任何一个都会在启动时打 `E-CFG-040`/`E-CFG-041`：

| 开关 | 默认 | 打开后 | 代价 |
|---|---|---|---|
| `runtime.seed_scheme=per_model` | `legacy` | 种子改 `(seed_r*100+k)*100+模型序`，模型数 ≥10 时 fold 种子不再跨折撞车 | 候选抽样序列变，旧 run 不能对拍 |
| `preprocess.stratify_sampling=true` | `false` | random 搜索按 `prep__which` 分层均分 n_iter（旧版会偏成 7/4/6/5/8） | 同上；grid 不受影响（只告警） |

## 审稿人会说 → 你交什么

| 质疑 | 证据 |
|---|---|
| "随机划分导致同一样品泄漏" | `cv/fold_results.csv`（含 `n_train_groups`）+ 自检泄漏探针 |
| "R² 是调参调出来的" | 嵌套 CV：`cv/metrics_summary.csv` |
| "换个划分就变了" | `figures/F3_cv_distribution.png` |
| "怎么证明不是拟合噪声" | `perm/permutation.json`、`figures/F6_y_randomization.png` |
| "新样品能用吗" | `ad/ad_eval.json`、`figures/F4_williams.png` |
| "指标没不确定度" | `cv/metrics_ci.csv` |
| "两个模型差异显著吗" | `cv/comparison.csv`（含 `p_BH`、`p_bonf`） |
| "为什么不用 PLS" | `interp/vip.csv` + T2 里的 PLS 行 |
| "有没有系统偏差" | `figures/F5_calibration.png`、`calibration` 字段 |
| "预处理是不是挑过的" | `cv/fold_results.csv` 的 `prep` 列 |
| "怎么复现" | `provenance.json`（三哈希 + 版本 + 种子） |

完整 57 条见 `references/reviewer-checklist.md`；每次运行自动生成带 ✓/⚠ 的 `report/reviewer_checklist.md`。

## 降级措辞（数据不支持时必须这么写）

| 情形 | 论文里怎么写 |
|---|---|
| 无重复测量 | "本研究每个样品仅单次测量，无法评估重复测量带来的泄漏风险" —— 不要写"采用分组 CV 避免泄漏" |
| 无批次信息 | "模型仅在当前批次内验证，跨批次/跨仪器外推未经验证" |
| AD 无效 | "适用域分析未能识别出误差显著更大的域外样本，因此不对模型外推能力作声明" |
| 置换 p≥0.05 | "置换检验未能排除模型拟合噪声的可能，结果应视为探索性" |
| 最优与次优差异不显著 | "两者性能相当（配对 bootstrap，BH 校正 p=…），不能宣称其中某一个更优" |
| 独立样品 < 30 | "样本量有限（n=…），性能估计的置信区间较宽，模型尚未定型" |

## 产出物

```
runs/<id>/
├── config.resolved.json  provenance.json  _stages.json   targets_index.json
├── audit/audit.md         数据审计（先看这个）
├── cv/                    oof_predictions.csv · metrics_summary.csv · metrics_by_prep.csv
│                          metrics_ci.csv · comparison.csv · cv_summary.json
├── interp/                importance.csv · vip.csv · coef_stability.csv
├── perm/permutation.json  ad/ad_eval.json · ad/ad_model.joblib
├── model/                 final_model.joblib · model_card.json（全量重训，供新样品预测）
├── figures/F1..F9         png(300dpi) + pdf(矢量) + figure_qc.json（F2 仅回归、F9 仅分类）
├── tables/                T*.csv（回归 10 张：T1,T1b,T2~T6c；分类 12 张，另有 T7,T7b,T8）+ tables.xlsx
└── report/                report.html（给人看）· report.md · methods_zh.md · methods_en.md
                           reviewer_checklist.md · compliance.json · report_index.json
```

`report.html` 与 `report.md` 十章同名同序，CSS 全内联、零外链零 JS（断网可读），图引用原图，每个数字带 `data-raw`。**要读就读 `report.md` 或 `tools/brief.py`，别读 html。**

## 多目标与聚合口径

多目标（`task.target` 给多列）时**按目标拆成独立子 run**（`targets/01_<目标A>/` …），每个子目录是一套完整产物，**兄弟目标列自动从特征里剔除**（否则会用「蛋白」预测「水分」）。回归与分类都走同一 fan-out：分类多列时每个目标各建一个独立分类模型（逐标签独立，binary relevance），**不是多标签联合学习**，不输出 Hamming loss / subset accuracy / mAP；真正的多标签任务需先改标签或换工具。根目录另有 `targets_index.json` / `targets_summary.md`（各目标最优并列，不做跨目标排序）。`--no-fanout` 单目录模式下分类只允许 1 个目标列（`E-IO-022`）。

- `metrics_summary.csv` 按 **(target, model)** 聚合，`rank` 与 `gap_to_best` 都在**目标内**计算，且用**与选模相同的主指标**（回归 R²、分类 AUC，列名 `r2_gap_to_best`）。
- **不要**按"模型×预处理"拆开排名——预处理是逐折内选出的超参，拆开排名等于在几十个组合里挑最优（winner's curse）。细分结果另存 `metrics_by_prep.csv`。
- `metric_basis=pooled` 表示有效折不足 3 个（留一法下必然如此），**折均值不可引用**；排名、报告与 F1/F8 改用池化 OOF，报告标 † 并说明。
- **「最优」必须有显著性支撑**：取与次优的配对 bootstrap 差值（BH 校正），CI 跨 0 就全文写"性能相当"，并自动进 limitations 与审稿清单。`comparison.csv` 是证据位置。

改了聚合口径又不想重跑 CV：`scripts/rebuild_tables.py --run-dir <run> [--bootstrap 5000]`。

## 预测新样品（工艺窗口、外推）

`ad/ad_model.joblib` 只判域，不给预测值；最终模型在 `cv` 阶段就存好了：`model/final_model.joblib` + `model/model_card.json`。性能数字仍只引用 `cv/metrics_summary.csv`，**不要拿训练集拟合值当性能**。

```bash
$PY "$ROOT/scripts/predict.py" --run-dir runs/nir_v1/targets/01_水分 --data new.csv
$PY "$ROOT/scripts/predict.py" --run-dir ... --retrain        # 只重建最终模型
$PY "$ROOT/tools/brief.py" --run-dir ... --predictions predictions/predictions.csv   # 看汇总，别读整张表
```

- 新样品表**列名必须与训练特征完全一致**；缺列报 `E-PRED-002` 并列出前 10 个缺失列，不按 0 悄悄填。缺失格用训练集中位数插补。
- 输出：`prediction`；分类另有 `proba_positive` / `p0..pN` + `proba_max`；另有 `ad_flag`、`ad_votes`、`ad_majority`。**`ad_flag=1` 落在域外，只能作参考，不能写进结论。**
- 工艺窗口：把候选参数写成一张表（一行一个点）喂 `--data` 批量预测，再用 `ad_flag=0` 的边界画窗口。
- **不要**自己 `import sml` 手搓——超参键前缀、预处理链、中位数插补、判域调用都得对齐，`predict.py` 已封装。

## 需要更多细节时

不要整份读 `references/`（12 个文件 / 6.4 万字符）。用检索：

```bash
$PY "$ROOT/tools/docq.py" --toc            # 有哪些文件、每个文件有哪些节（13 行）
$PY "$ROOT/tools/docq.py" 分组 泄漏         # 只回命中的小节 + file:line
$PY "$ROOT/tools/docq.py" --error E-CFG-045
$PY "$ROOT/tools/docq.py" --figures        # F1..F9 真源目录（含 F9 混淆矩阵，仅分类）
$PY "$ROOT/tools/docq.py" --tables         # T1..T7 真源目录
```

## 三条容易忘的

1. `--dry-run` 一定先跑：这个技能失败的方式不是报错，而是"跑了六小时才发现折数设错"。
2. `--resume` 按三哈希判定：改任何一个 `scripts/**.py`（哪怕注释）都会让产物失效重跑，这是故意的。`tools/` 不在哈希范围内。
3. 报告里的每个数字都能从 `cv/oof_predictions.csv` 重算；如果对不上，先怀疑自己手改了表。

## 许可与免责

以 **Apache License 2.0** 发布，全文见 `LICENSE`，归属与免责见 `NOTICE`。

- 允许商用、修改、再分发；须保留版权与许可声明，**修改过的文件须标注改动**。不授予商标权。
- **AS IS**：不提供任何担保。全部输出（指标表、图、Methods 草稿、审稿清单）都是计算产物，**投稿前必须人工核对**样品来源、仪器型号与测量条件、指标口径。
- **未针对**监管申报（ICH/USP/CLSI/GB）、临床诊断、生产实时控制验证过，不得将输出直接作为上述用途的判定依据；作者不对据此作出的结论或决策负责。

引用时请注明 `version` 与对应 run 目录下 `provenance.json` 的三哈希。
