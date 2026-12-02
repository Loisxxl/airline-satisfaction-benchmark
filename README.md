# airline-satisfaction-benchmark
在 Kaggle S6E10 航司满意度数据（699,635 条）上对比 XGBoost、MLP 与 TabNet 的分类性能与计算效率。固定分层划分、最小二乘回归插值、特征工程后 z-score 与 one-hot 编码；KernelSHAP 与 TreeSHAP 双方法解释；贪心顺序调参；DeLong 检验判别 AUC 差异。XGBoost AUC 0.9585、F1 93.30%，验证集全流程耗时 2.25 s。
