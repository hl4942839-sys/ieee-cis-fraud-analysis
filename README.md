# IEEE-CIS 线上交易欺诈识别

本课程项目研究每日人工复核资源有限时，如何识别欺诈交易、说明风险来源并比较不同排序策略。实验按交易时间划分拟合、选型、校准和留出窗口。

| 阶段 | 报告 | 程序与图件 |
| --- | --- | --- |
| 数据采集 | [采集报告](reports/01-数据采集.docx) | [文件核验清单](采集与预处理交接/采集阶段/采集报告撰写材料/数据依据/原始文件清单.csv) |
| 数据预处理 | [预处理报告](reports/02-数据预处理.docx) | [预处理脚本](采集与预处理交接/预处理阶段/prepare_ieee.py) · [预处理图件](采集与预处理交接/预处理阶段/预处理报告图件/) |
| 统计分析 | [统计分析报告](reports/03-统计分析.docx) | [统计脚本](统计分析写作交接/统计分析.py) · [统计工作簿](统计分析写作交接/统计结果与绘图数据.xlsx) · [统计图件](统计分析写作交接/统计图件/) |
| 数据挖掘 | [数据挖掘分析报告](reports/04-数据挖掘.docx) | [六幅分析图](数据挖掘分析写作交接/六图交付.md) · [汇总结果](数据挖掘分析写作交接/evidence/) |

## 主要结果

- 全特征 LightGBM 在留出期的平均精确率（AP）为 **0.551**，ROC-AUC 为 **0.900**。
- 七条关联规则合计命中 **7.42%** 的留出交易，覆盖 **33.98%** 的欺诈笔数。
- 在名义日复核配额为 **3%** 时，概率优先覆盖 **49.90%** 的欺诈笔数。历史回放的基础成本情景下，预期净价值优先覆盖 **50.63%** 的欺诈交易金额，并取得四种策略中的最高净价值代理。

## 核验与绘图

建议使用 Python 3.12，并在仓库根目录运行以下命令。核验和两组图件复绘使用仓库中的汇总表。绘图使用等线等中文字体。

```bash
python -m pip install -r requirements.txt
python "数据挖掘分析写作交接/check_mining_results.py"
python "数据挖掘分析写作交接/mining_charts.py" --output build/mining-figures
python "统计分析写作交接/统计绘图.py"
```

## 获取竞赛数据并重新计算

从 [Kaggle 官方数据页](https://www.kaggle.com/competitions/ieee-fraud-detection/data) 下载 IEEE-CIS 文件前，需登录并接受[竞赛规则](https://www.kaggle.com/competitions/ieee-fraud-detection/rules)。将下载的 `ieee-fraud-detection.zip` 放在仓库根目录。公开版提供项目脚本、脱敏报告、图表和汇总结果。逐笔交易数据、处理后明细表、原始样例、实机截图和课程课件保留在本地归档。

```bash
python "采集与预处理交接/预处理阶段/prepare_ieee.py" ieee-fraud-detection.zip --output "采集与预处理交接/预处理阶段/运行结果"
python "统计分析写作交接/统计分析.py" --test "采集与预处理交接/预处理阶段/运行结果/data/analysis_test.parquet" --output build/statistics

python -m pip install -r "数据挖掘分析写作交接/requirements-models.txt"
python "数据挖掘分析写作交接/fraud_models.py" lgbm --work build/models
python "数据挖掘分析写作交接/fraud_models.py" xgb --work build/models
python "数据挖掘分析写作交接/fraud_models.py" final --work build/models
python "数据挖掘分析写作交接/fraud_rules.py" --out build/evidence
python "数据挖掘分析写作交接/evaluate_mining.py" --work build/models --out build/evidence
```
