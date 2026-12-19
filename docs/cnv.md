# 单细胞 CNV 分析

在 cellscope 仓库目录下安装所需的 Python 依赖。

```bash
python -m pip install -e '.[copykat,infercnv]'
```

CopyKAT 还需要在所选的 R 中安装 `copykat`。若 R 包安装在系统 R 中，在首次导入 rpy2 前选定该 R，必要时重启 Python。

```bash
R_HOME="$(/usr/bin/R RHOME)" python -m IPython
```

## CopyKAT

`layer` 选择原始 UMI 计数。默认用 `adata.var_names` 作为基因 ID。如 gene symbol 或 Ensembl ID 在另一列，用 `gene_id_key` 指定。Ensembl ID 使用 `id_type="E"`。可以用 `normal_cells` 传入已知正常细胞的完整 barcode。CopyKAT 在 R 端使用稠密矩阵，多捕获文库时用 `batch_key` 逐文库运行可减少内存占用。

```python
import cellscope as cs

cs.tl.copykat(
    adata, layer="counts", batch_key="sample_id",
    genome="hg20", random_state=42, n_cores=1,
    output_dir="results/copykat",
)
```

- `run.json` 记录 CopyKAT 版本、输入层、选项和捕获文库的目录对应关系。
- `capture_001/` 等子目录保存原版 CopyKAT 生成的热图、CNA 矩阵和中间结果。实际文件取决于原版所走的分支。`copykat_result.rds` 保存完整 R 返回对象。需要 IGV 分段文件时，指定 `output_seg=True`。
- `cell_ids.tsv` 将 R 输出中的内部 ID 映射回原始 barcode，并记录指定的正常参考细胞。
- `console.log` 记录每个文库的 R 控制台输出，可以在运行中查看。
- 每个完成的文库和总目录都有 `cells.tsv`。总目录的 `result.h5ad` 含 `obs["copykat_prediction"]`。原版未给出分类的细胞标成 `not.defined`，已有原版标签按原样保存。

## infercnvpy

输入是 log-normalized 表达，并要求 `adata.var` 包含 `chromosome`、`start` 和 `end`。可用 `infercnvpy.io.genomic_position_from_gtf()` 从匹配基因 ID 和基因组版本的 GTF 添加坐标。下例假定 log-normalized 表达放在 X。

```python
cs.tl.infercnv(
    adata, layer=None,
    reference_key="cell_type", reference_cat=["T cell", "B cell"],
    groupby="sample_id", n_jobs=4,
    output_dir="results/infercnv",
)
```

- `result.h5ad` 保存 `obsm["X_cnv"]`、染色体边界和逐细胞 `obs["cnv_burden"]`。Burden 是每个细胞在所有窗口上的平均绝对 CNV 信号。
- `cnv_matrix.npz` 保存稀疏的细胞 × CNV 窗口矩阵。`cells.tsv` 与矩阵行顺序一致。`chromosome_offsets.tsv` 保存每条染色体在矩阵中从零开始的列偏移。`gene_positions.tsv` 保存输入基因坐标。
- `chromosome_heatmap.pdf` 和 `chromosome_heatmap.png` 保存逐细胞热图。合并对象可用 `groupby` 按样本分组，也可按细胞类型分组。
- 数值输出和 H5AD 先落盘，随后绘图。绘图失败时可从已保存的 H5AD 重新出图。

每次运行使用空目录。CopyKAT 各文库的原版结果随运行写入对应目录，便于检查已经完成的文库。
