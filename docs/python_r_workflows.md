# Python 与独立 R 工作流

CellScope 的公开入口仍为 io、pp、tl、pl。常规 Python 算法沿用官方包的调用接口，复杂 R 分析通过导出包中的分步脚本执行。

## 数据约定

| 内容 | 推荐存放位置 | 要求 |
| --- | --- | --- |
| 原始 UMI 计数 | layers["counts"] | 完整基因、非负整数 |
| 标准化表达 | X 或明确指定的 layer | 非负、未 scale 的 log1p 表达 |
| 生物学样本 | obs["sample_id"] | 不能用细胞或 cluster 代替重复样本 |
| 患者、条件、批次 | obs 中单独列 | 列名由各脚本开头指定 |
| 细胞类型 | obs["cell_type"] | 无缺失值，保留实际标签 |
| PCA、UMAP | obsm["X_pca"]、obsm["X_umap"] | 与当前细胞顺序一致 |
| 基因坐标 | var["chromosome"]、["start"]、["end"] | 与参考基因组和基因 ID 匹配 |

高变基因选择保留全部基因。通讯、CNV 和 R 导出从完整表达对象开始。物种、基因 ID 类型和参考版本由项目记录并在选用数据库时检查，不自动猜测或转换。

## 导出到 R

```python
import cellscope as cs

cs.io.export_r_bundle(
    adata, "r_input",
    counts_layer="counts",
    reductions=("X_pca", "X_umap"),
)
```

目标目录必须不存在。Python 无需安装 R。导出包含 counts.mtx、logcounts.mtx、obs.json、var.json、降维坐标、manifest.json，以及可编辑的 R 分析模板。矩阵为基因 × 细胞的稀疏格式。manifest 保存数据来源、标准化设置、版本和文件 SHA256 指纹，便于核对输入。

默认从原始计数计算 log1p(10000 × counts / 每细胞总计数)，不修改输入对象。原始计数在 X 时设 counts_layer=None。已有标准化表达可以用 logcounts_layer 指定，调用者负责确认其为合适的表达尺度。零文库细胞、重复标识和无效矩阵会被拒绝。

JSON 元数据保留缺失值、布尔值、分类顺序及未使用的分类水平，字符串 NA 保持为标签。数值列在 R 中为 numeric，分类标签在跨语言时统一为字符串。不导出 Python 模型、邻接图、任意 uns 内容或所有 assays。

## SCE 和 Seurat

```python
cs.io.write_sce(adata, "sce.rds")
cs.io.write_seurat(adata, "seurat.rds")

sce = cs.io.to_sce(adata)
restored = cs.io.from_sce(sce)
```

直接写 RDS 需要 cellscope[r] 和本地 R。write_sce 默认输出 counts、logcounts、colData、rowData 和已有降维。write_seurat 需要 SeuratObject，输出 RNA counts/data、元数据和降维。若 Seurat 重命名基因导致标识改变，导出明确失败，避免静默错配。

没有 R 的 Python 环境先 export_r_bundle，再在 R 环境运行 00_build_objects.R 即可。默认建立 sce.rds，脚本开头 write_seurat=TRUE 可同时建立 Seurat 对象。

## 分析模板

在导出目录中运行 R，先编辑脚本开头参数。也可以使用仓库 scripts/r 中同名文件。

| 文件 | 执行方式和输出 |
| --- | --- |
| 00_build_objects.R | 建立 SCE，可选 Seurat |
| 01_cellchat.R | 每个条件独立计算，保存输入、预处理和最终对象、通讯表和气泡图；类型覆盖相同时生成总量比较图 |
| 02_nichenet.R | 显式设置发送/接收细胞、表达阈值和本地先验，保存有效目标/背景基因和配体活性 |
| 03_monocle3.R | 设置真实根细胞 ID，保存降维、图和定向结果、拟时序表及单图 |
| 04_monocle2.R | 先输出未定根轨迹，检查 State，再设 root_state 从中间对象继续 |
| 05_copykat.R | 每个捕获文库独立分析，设置参考正常细胞，保存原始结果及逐细胞预测 |
| 06_infercnv.R | 使用 R inferCNV 和指定的基因坐标，保存输入与最终对象 |

R 模板不安装软件，不自动下载数据库。图形支持的地方分别保存 PDF/PNG。各输出目录保存 sessionInfo，重跑前核对输入和参数。中间 RDS 可以在 R 中 readRDS 后从下一段继续；脚本没有自动判断缓存是否有效。

CellChat 的 logcounts 来自明确的 RNA 表达。条件间缺失的细胞类型会记录在 cell_type_sizes.csv 与 shared_cell_types.txt，比较前明确筛选共同类型。CellChat 分数和网络总量比较本身不构成患者级统计检验。

NicheNet 的目标基因来自接收细胞的样本级差异分析，表达背景仅取接收细胞，候选配体同时检查发送细胞表达和接收细胞受体。模板通过显式参数选择细胞类型，条件特异分析先在 Python 中筛选目标条件后导出独立包。数据库物种和基因符号必须匹配。

Monocle3 可选择沿用已有 UMAP，但仍由 Monocle 聚类、分区及学习轨迹图。无可达根的分区可能得到 Inf 拟时序，保留该结果供检查。Monocle2 使用独立的 ordering genes 文件，不默认把所有 marker 都用于排序。

## 回读 R 表格

```python
table = cs.io.read_r_results(
    adata, "monocle3_results/pseudotime.tsv",
    key_added="monocle3",
)
adata.obs["monocle3_pseudotime"] = table["pseudotime"]
```

输入必须有唯一 cell_id。默认要求所有细胞完全匹配，按当前 AnnData 的 ID 顺序重排。allow_partial=True 允许缺失输入细胞并填空，但仍拒绝未知细胞 ID。返回表同时保存在 uns["cellscope"][key_added]["table"]，不自动覆盖 obs。RDS 模型和复杂网络留在 R 中。通讯、配体活性等非逐细胞表可直接用 pandas.read_csv 读取。

## 已有 Python 接口和本次安排

| 功能 | 入口和用途 |
| --- | --- |
| 质控 | pp.qc、filter_cells、filter_qc、mad_outliers、doublets，保留 scDblFinder/decontX |
| 聚类 | pp.normalize、highly_variable_genes、neighbors；tl.pca、leiden、umap；Harmony/scVI 为可选后端 |
| 注释 | tl.find_all_markers、annotate、celltypist、reference_mapping |
| 差异分析 | tl.find_markers 寻找群 marker；tl.pseudobulk_de 用生物学样本比较条件 |
| 通讯 | tl.communication 使用 LIANA；method="cellchat" 仅指 LIANA 中的实现，完整 R CellChat 使用模板 |
| NicheNet | tl.nichenet 默认使用原作者团队 nichenetpy，显式传入目标、背景和配体先验 |
| 拟时序 | tl.trajectory 使用 PAGA/DPT；tl.palantir；tl.velocity 需要 spliced/unspliced |
| 转录调控 | tl.activity、aucell、grn、scenic_regulons、regulon_activity，按阶段保存结果 |
| CNV | tl.infercnv 使用 infercnvpy；R inferCNV 和 CopyKAT 模板独立运行 |

examples/rna_analysis_steps.py 展示质控到 R 交接，examples/rna_downstream_steps.py 展示独立下游分析和调控网络检查点。它们是可编辑、逐段运行的分析配方，需要先替换项目路径、比较条件和数据库文件。各可选后端使用 pyproject 中对应安装 extra，避免将所有工具强制安装在同一个环境。

## 验证范围

自动测试覆盖稀疏计数、标准化数值、分类和缺失元数据、已有降维、真实 SCE/Seurat RDS 转换、逐细胞结果的 ID 对齐，以及仓库与安装包模板的一致性。各 R 脚本通过 R 语法解析。

复杂分析模板仍需在目标数据上验证。当前验证不等同于完整运行 CellChat、NicheNet、Monocle、CopyKAT 或 R inferCNV，也不证明各方法之间结果等价。infercnvpy 与 R inferCNV 为不同实现，尤其 R 的可选 HMM 不在 infercnvpy 的 infercnv 路径中。
