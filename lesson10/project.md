## 项目：用 scikit-learn 构建端到端机器学习流程

### 你将学到什么

- 理解 scikit-learn 统一 API 设计哲学（fit/transform/predict）
- 掌握 StandardScaler 数据预处理的正确用法
- 使用 Pipeline 将预处理与模型串联为端到端流程
- 使用 GridSearchCV 自动搜索最优超参数组合

### 环境准备

- Python 3.8+
- 依赖：`pip install scikit-learn numpy pandas`
- 数据集：scikit-learn 内置 Iris 数据集

### 背景介绍

Iris 数据集是机器学习入门的经典数据集，包含 150 朵鸢尾花的 4 个特征和对应的品种标签。本项目将构建一个端到端的分类流程：从数据加载、划分、预处理，到模型训练、超参数搜索，最终评估模型性能。通过这个流程，你将深刻体会 scikit-learn 统一 API 的优雅设计。

### 任务分解

**Task 1: 数据加载与划分**

- **目标**：使用 `load_iris()` 加载内置数据集，使用 `train_test_split()` 划分训练集和测试集
- **提示**：`train_test_split` 返回的顺序是 X_train, X_test, y_train, y_test；设置 `random_state=42` 保证可复现性
- **对应文件**：`src/main.py` 的「# TASK 1」部分

**Task 2: 数据预处理 - 正确使用 StandardScaler**

- **目标**：对数值特征进行标准化，理解 `fit_transform` 与 `transform` 的区别
- **提示**：训练集用 `fit_transform()` 学习均值和标准差，验证集和测试集只用 `transform()` 沿用训练集的统计量，避免数据泄露
- **对应文件**：`src/main.py` 的「# TASK 2」部分

**Task 3: 构建 Pipeline 串联预处理与模型**

- **目标**：使用 `Pipeline` 将 StandardScaler 和 LogisticRegression 串联为一个端到端流程
- **提示**：`Pipeline` 的每一步是 (名称, 转换器/估计器) 元组；调用 `pipeline.fit()` 时会自动依次执行各步骤的 fit
- **对应文件**：`src/main.py` 的「# TASK 3」部分

**Task 4: GridSearchCV 自动超参数搜索**

- **目标**：使用 `GridSearchCV` 在 Pipeline 上搜索 LogisticRegression 的最优超参数（如 C、max_iter）
- **提示**：参数网格的键名要写成 `'模型步骤名__参数名'` 的格式（如 `'classifier__C'`）；设置 `cv=5` 进行 5 折交叉验证
- **对应文件**：`src/main.py` 的「# TASK 4」部分

### 项目结构
- `src/main.py`（脚手架）：脚手架文件，包含 4 个 Task 的 # TODO 标记，学生按顺序完成数据加载、预处理、Pipeline 构建、超参数搜索
- `answer/main.py`（参考答案）：参考答案，基于 src/main.py 补全所有 TODO，实现完整的端到端机器学习流程
- `tests/test_answer.py`（测试文件）：pytest 测试，只验证 answer 目录下的参考实现

### 验收标准

- [ ] `load_iris()` 成功加载数据，`train_test_split()` 按 8:2 比例划分数据集
- [ ] `StandardScaler` 正确使用：训练集 `fit_transform()`，测试集 `transform()`，无数据泄露
- [ ] `Pipeline` 成功串联 StandardScaler 和 LogisticRegression，一行代码完成 fit/predict
- [ ] `GridSearchCV` 找到最优超参数组合，`best_score_` 达到 0.9 以上
- [ ] 代码输出测试集准确率，格式清晰可读

### 挑战任务（选做）

- 更换模型：尝试用 `DecisionTreeClassifier` 替换 LogisticRegression，观察 Pipeline 如何实现无缝切换
- 多参数搜索：在 GridSearchCV 中同时搜索 StandardScaler 的 `with_mean` 和 `with_std` 参数