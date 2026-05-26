## 项目：端到端房价预测

### 你将学到什么

- 将业务需求转化为可解决的机器学习问题
- 使用 pandas 进行数据探索与缺失值分析
- 使用 scikit-learn 进行数据预处理与特征工程
- 使用 GridSearchCV 进行模型选择与超参数调优
- 使用 joblib 保存和加载训练好的模型

### 环境准备

- Python 3.8+
- pandas、numpy、matplotlib、scikit-learn、joblib
- 运行 `pip install pandas numpy matplotlib scikit-learn joblib`

### 背景介绍

你是一家房地产公司的数据分析师，接到一个任务：基于历史房屋数据，建立一个房价预测模型，帮助评估师快速估算房屋售价。业务目标是模型预测误差控制在 15% 以内，从而提高评估师的工作效率。

### 任务分解

本项目分为 4 个 Task，每个 Task 对应 `src/main.py` 中的一个代码段，你需要补充 `# TODO` 部分。

**Task 1：问题定义与数据探索**
- 目标：理解业务问题，导入数据，识别缺失值和异常值
- 提示：使用 `pd.read_csv()` 加载数据，用 `isnull().sum()` 统计缺失值，用 `describe()` 查看数据分布
- 文件：`src/main.py` 中的 `# TODO: Task 1` 部分

**Task 2：数据预处理与特征工程**
- 目标：处理缺失值，划分特征和标签，拆分训练集测试集
- 提示：中位数填充数值特征缺失值，使用 `train_test_split` 划分数据集
- 文件：`src/main.py` 中的 `# TODO: Task 2` 部分

**Task 3：模型选择与超参数调优**
- 目标：对比多种回归算法，使用 GridSearchCV 找到最佳超参数组合
- 提示：尝试 LinearRegression、RandomForestRegressor、GradientBoostingRegressor，对比 RMSE 和 R² 指标
- 文件：`src/main.py` 中的 `# TODO: Task 3` 部分

**Task 4：模型部署与持久化**
- 目标：将训练好的最佳模型保存为文件，用新数据测试预测功能
- 提示：使用 `joblib.dump()` 保存模型，`joblib.load()` 加载模型
- 文件：`src/main.py` 中的 `# TODO: Task 4` 部分

### 项目结构
- `src/main.py`（脚手架）：端到端房价预测项目的脚手架文件，包含数据探索、预处理、模型训练、模型部署四个模块
- `answer/main.py`（参考答案）：完整的参考答案，实现脚手架中所有 TODO 部分的代码
- `tests/test_answer.py`（测试文件）：pytest 测试文件，验证参考答案的正确性

### 验收标准

- [ ] 代码无语法错误，可以正常运行
- [ ] Task 1 能输出数据的缺失值统计和基本分布信息
- [ ] Task 2 能完成数据预处理并划分训练测试集
- [ ] Task 3 能对比 3 种以上模型并输出最优模型的 RMSE 和 R²
- [ ] Task 4 能成功保存模型并对新数据进行预测

### 挑战任务

- **挑战 1**：添加特征工程，创建有业务意义的特征组合（如房间数与面积的比率）
- **挑战 2**：使用 Pipeline 将预处理和模型训练串联，实现端到端预测