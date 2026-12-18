# QuantSim

[下载完整项目](https://github.com/andyhandsom6/QuantSim/releases/latest/download/QuantSim-CSI2000.zip) · [人工评分](https://andyhandsom6.github.io/QuantSim/) · [一键发布](https://github.com/andyhandsom6/QuantSim/actions/workflows/release.yml)

中证 2000 年报 MD&A 时序相似性。2022–2025 年共 **7,750 份** MD&A，其中 **1,849 家**四年齐全，计算了 **5,547 对**年报相似度，并跑了 **3,682 条**下一财年营收增长回归。

| 内容 | 查看 |
| --- | --- |
| 样本和来源 | [四年齐全公司](analysis/inputs/balanced_companies.csv) · [年报清单](data/download_manifest.csv) |
| 相似度 | [汇总](analysis/results/similarity/method_summary.csv) · [2022–2023](analysis/results/similarity/similarity_2022-2023.csv) · [2023–2024](analysis/results/similarity/similarity_2023-2024.csv) · [2024–2025](analysis/results/similarity/similarity_2024-2025.csv) |
| 模拟人工评分结果 | [评分表](analysis/results/ratings/simulated_human_ratings.csv) · [抽样清单](analysis/results/ratings/sample_manifest.csv) |
| 回归 | [OLS](analysis/results/regression/ols_results.csv) · [跨年预测](analysis/results/regression/temporal_holdout.csv) |
| 算法 | [TF-IDF 与 Jaccard](analysis/code/lexical.py) · [BGE](analysis/code/semantic.py) · [营收回归](analysis/code/regress_revenue.py) |

模拟人工评分由 AI 按原四维评分表生成，覆盖 50 家公司、150 组相邻财年。

## 复跑

在 mirros 的 Linux CUDA 环境中安装 [相似度依赖](analysis/requirements-similarity.txt) 和 [回归依赖](analysis/requirements-regression.txt)，分别用 `QUANTSIM_SIM_PYTHON` 和 `QUANTSIM_REGRESSION_PYTHON` 指定解释器。从项目根目录执行：

```bash
bash analysis/run_analysis.sh rerun_results
```

## 发布

打开 [Publish QuantSim](https://github.com/andyhandsom6/QuantSim/actions/workflows/release.yml)，点击 **Run workflow**。发布包包含 SQLite、代码、营收快照和结果。
