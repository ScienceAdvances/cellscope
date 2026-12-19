# 单基因检出率与表达丰度

四个绘图函数各自返回 Matplotlib Axes。默认不写文件，传入 `filename` 时分别导出 PDF 和 PNG。下方图片使用模拟计数和模拟坐标，仅演示样式，不能用于推断 ICAM1 的真实表达。

## 调用示例

```python
import cellscope as cs

gene = "ICAM1"
group = dict(groupby="CellType", sample_col="Sample")
output = dict(outdir="figures", formats=("pdf", "png"), dpi=300)
maps = dict(**group, basis="umap", max_cells=50, random_state=0)
stats = dict(**group, layer="counts", min_cells=20)

a = cs.pl.celltype_embedding(adata, **maps, filename="cell_types", **output)
b = cs.pl.gene_embedding(adata, gene, **maps, layer="counts",
                         filename=f"{gene}_expression", **output)
c = cs.pl.gene_detection(adata, gene, **stats, filename=f"{gene}_detection", **output)
d = cs.pl.gene_abundance(adata, gene, **stats, filename=f"{gene}_abundance", **output)
```

默认列名为 `cell_type` 和 `sample_id`。传入 MuData 时用 `mod` 指定模态，默认使用 `gex`。基因名称必须匹配 `var_names`。请使用保留全部基因的原始 UMI 计数矩阵，仅保留高变基因会改变归一化分母。原始计数在 X 时传入 `layer=None`。

## 细胞类型

![模拟细胞类型](images/celltype_embedding.png)

读取已有的 `obsm["X_umap"]`，不重新降维。可改用 `basis="tsne"`。默认每个样本的每种细胞最多取 50 个。设 `max_cells=None` 展示全部细胞。只有细胞类型标签时，两张嵌入图可以传入 `sample_col=None`，此时按细胞类型抽样。使用相同数据、行顺序、分组、抽样上限和随机种子即可对齐两张图。

## 单基因表达

![模拟表达](images/gene_embedding.png)

灰色表示原始计数为 0。阳性细胞按 `log1p(10000 × 基因计数 / 细胞总计数)` 着色，高表达细胞后绘制。色阶默认上限是全体阳性细胞的第 99 百分位数，可传入固定的 `vmax` 跨图比较。使用 `cmap` 调整渐变色。

## 检出率

![模拟检出率](images/gene_detection.png)

使用全量细胞，先按样本和细胞类型分组，仅保留至少 `min_cells` 个细胞的组合。每组检出率为该基因计数大于 0 的细胞数除以组内细胞数，再乘以 100。括号内是有效样本数。每个样本权重相同，点为中位数，横线为第 25 至第 75 百分位数。单个样本的区间会缩成一个点。

## Pseudobulk 丰度

![模拟丰度](images/gene_abundance.png)

每组 CPM 为组内目标基因计数之和除以组内所有基因计数之和，再乘以一百万。汇总方法与检出率相同。两张统计图均按中位检出率从高到低排列。使用 `order` 指定从上到下的全部有效细胞类型。细胞类型图和两张统计图可共用 `palette` 颜色字典，默认优先使用分类变量对应的 Scanpy 配色。

## 提取统计表

```python
c.cellscope_samples.to_csv("ICAM1_samples.csv", index=False)
c.cellscope_table.to_csv("ICAM1_detection_summary.csv")
d.cellscope_table.to_csv("ICAM1_cpm_summary.csv")

# 也可以只计算逐样本表
table = cs.tl.gene_detection(adata, gene, **stats)
```
