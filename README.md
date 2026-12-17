# QuantSim

[打开人工评分网页](https://andyhandsom6.github.io/QuantSim/) · [评分说明](评分网页/使用与复现.md)

北大 AI 投资课程项目。以 2024 年首批中证 A500 成分股为固定股票篮子，研究同一家公司相邻财年年报管理层讨论与分析（MD&A）的文本变化。

| 内容 | 位置 |
| --- | --- |
| 2022–2023、2023–2024、2024–2025 三期相似度与指标对比 | [相似度结果](MD%26A时序相似性/results) |
| TF-IDF、五单元 Jaccard、BGE 分块比较的实现与复跑方法 | [相似度实验记录](MD%26A时序相似性/实验记录.md) |
| 下一财年营收增速回归、样本和时间留出检验 | [回归实验记录](MD%26A时序相似性/回归/回归实验记录.md) |

2026 年 12 月 17 日使用版面整理库重跑了 1,498 个相邻财年配对、15 项 OLS 和时间留出检验。后续的相似度、BGE 编码和回归在 `mirros` 上执行，数据与运行目录放在 `~/nas/lianqi/`。

## 年报数据库

**版面整理版（data-v2）**覆盖 2022–2025 财年 1,998 份报告、63,014 个 MD&A 物理页。数据库的 `reports` 表记录来源与页码，`pages` 表保存逐页 Markdown 和复查标记。[下载 SQLite 压缩包](https://github.com/andyhandsom6/QuantSim/releases/download/data-v2/csi-a500-mda-layout-2022-2025.sqlite3.gz) · [发布说明、覆盖清单与疑难页清单](https://github.com/andyhandsom6/QuantSim/releases/tag/data-v2)

```bash
gzip -dc csi-a500-mda-layout-2022-2025.sqlite3.gz > 'MD&A整理版.sqlite3'
shasum -a 256 'MD&A整理版.sqlite3'
```

版面整理版解压后的 SHA-256 为 `e40a8c95b2dcc84fce52f4ecd2de3ebfd91eeae6ce29bee4a35fdb86fe85d05e`。

### 复现所需的来源数据库（data-v1）

复跑程序用来源库读取披露日、公司和缺报记录，并核验版面整理库对应的报告版本。相似度正文来自 `data-v2`。[下载来源数据库](https://github.com/andyhandsom6/QuantSim/releases/download/data-v1/csi-a500-mda-2022-2025.sqlite3.gz)

下载 `csi-a500-mda-2022-2025.sqlite3.gz` 后，在仓库根目录解压为现有实验脚本使用的文件名。

```bash
gzip -dc csi-a500-mda-2022-2025.sqlite3.gz > '中证A500首批样本_MD&A_2022-2025.sqlite3'
shasum -a 256 '中证A500首批样本_MD&A_2022-2025.sqlite3'
```

SQLite 文件的 SHA-256 为 `35268c2bb676f783b2c8c3d7e79102894a3cf6b3599398542e54ec4f482d4644`。
