## 项目：分类评估指标实战

### 你将学到什么
- 理解混淆矩阵的四个核心概念：TP、FP、FN、TN
- 计算并解读精确率、召回率、F1分数
- 绘制ROC曲线并计算AUC-ROC值

### 环境准备
- 运行环境：Python 3.8+
- 安装依赖：`pip install scikit-learn matplotlib numpy`
- 无需API Key

### 背景介绍
在机器学习中，训练模型只是第一步，更重要的是评估模型表现。本项目使用sklearn生成二分类数据集，
训练逻辑回归模型，系统性地计算并可视化各类评估指标，建立完整的分类评估知识体系。

### 任务分解

**Task 1: 生成数据集与训练模型**
- 目标：使用sklearn的make_classification生成二分类数据集，划分训练集和测试集，训练逻辑回归模型
- 提示：参考sklearn.datasets.make_classification文档，注意设置random_state保证可复现
- 对应文件：src/main.py

**Task 2: 计算并可视化混淆矩阵**
- 目标：根据模型预测结果计算混淆矩阵，用热力图可视化
- 提示：使用sklearn.metrics.confusion_matrix计算，matplotlib绘制热力图，标注TP/FP/FN/TN
- 对应文件：src/main.py

**Task 3: 计算精确率、召回率、F1分数**
- 目标：手动实现precision、recall、F1的计算公式，对比sklearn.metrics的结果
- 提示：precision = TP/(TP+FP)，recall = TP/(TP+FN)，F1 = 2*precision*recall/(precision+recall)
- 对应文件：src/main.py

**Task 4: 绘制ROC曲线并计算AUC**
- 目标：计算不同阈值下的TPR和FPR，绘制ROC曲线，计算曲线下面积AUC
- 提示：使用sklearn.metrics.roc_curve获取fpr、tpr、thresholds，用auc计算面积
- 对应文件：src/main.py

### 项目结构
- `src/main.py`（脚手架）：脚手架文件，包含数据集生成、模型训练、指标计算的框架代码
- `answer/main.py`（参考答案）：参考答案，实现完整的数据生成、模型训练、混淆矩阵计算、精确率/召回率/F1计算、ROC曲线绘制
- `tests/test_answer.py`（测试文件）：pytest 测试，只验证 answer 目录下的参考实现

### 验收标准
- [ ] 数据集成功生成，训练集和测试集划分正确
- [ ] 混淆矩阵计算正确，热力图清晰展示TP/FP/FN/TN
- [ ] 精确率、召回率、F1分数计算正确（与sklearn结果一致）
- [ ] ROC曲线绘制完整，AUC值计算正确
- [ ] 所有可视化结果保存为图片文件

### 挑战任务
- [ ] 选做1：对比不同分类阈值下精确率与召回率的变化，绘制P-R曲线
- [ ] 选做2：使用sklearn的鸢尾花数据集（多分类）扩展，验证宏平均和微平均F1分数