# 梯度提升树与神经网络在航班乘客满意度的预测对比 （airline-satisfaction-benchmark  ）
在 Kaggle S6E10 航司满意度数据（699,635 条）上对比 XGBoost、MLP 与 TabNet 的分类性能与计算效率。固定分层划分、最小二乘回归插值、特征工程后 z-score 与 one-hot 编码；KernelSHAP 与 TreeSHAP 双方法解释；贪心顺序调参；DeLong 检验判别 AUC 差异。XGBoost AUC 0.9585、F1 93.30%，验证集全流程耗时 2.25 s。
# 一、数据来源：从 Kaggle Playground S6E10 下载 train.csv 所在的竞赛压缩包，无需解压。
https://www.kaggle.com/competitions/playground-series-s6e10/data
# 二、环境配置：系统要求 / 安装 / 版本兼容 / FAQ
Python 3.12 · 纯 CPU 运行（无需 GPU）
numpy==2.5.5
pandas==3.1.2
scipy==1.18.1
scikit-learn==1.9.1
matplotlib==3.11.2
seaborn==0.13.2
statsmodels==0.15.0
xgboost==3.4.2
shap==0.52.0
pytorch-tabnet==4.1.0
torch 建议单独安装 CPU 构建，避免拉取 CUDA 依赖：
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
torch==2.15.0
# 三、实验代码：airline.py
单次完整实验约10小时+
