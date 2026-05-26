## 项目：房价预测——线性回归进阶实战

### 你将学到什么

- 实现特征标准化与归一化，理解其对梯度下降收敛速度的影响
- 使用正规方程求解多元线性回归参数
- 通过学习曲线诊断过拟合与欠拟合问题
- 实现 L1 正则化（Lasso）与 L2 正则化（Ridge），理解稀疏解与平滑解的差异

### 环境准备

- Python 3.8+
- NumPy、Matplotlib（已在 requirements.txt 中列出）
- 无需外部 API Key

### 背景介绍

房价受多个因素影响：面积、房间数、地段、房龄等。本项目使用模拟的房价数据集，从零实现特征缩放与正则化回归，亲手体会这些技术在实际建模中的关键作用。

### 任务分解

**Task 1: 特征缩放——让梯度下降「飞」起来**

- 目标：实现 StandardScaler 和 MinMaxScaler 类，对比缩放前后梯度下降的收敛速度
- 提示：标准化用 (x-mean)/std，归一化用 (x-xmin)/(xmax-xmin)；注意 fit 只在训练集上调用
- 对应文件：`src/main.py` 中的 `StandardScaler`、`MinMaxScaler` 类

**Task 2: 多元线性回归——正规方程求解**

- 目标：使用正规方程 θ=(X^T X)^{-1} X^T y 求解多特征回归参数
- 提示：记得在 X 前加一列全 1 作为截距项；使用 np.linalg.pinv 避免矩阵奇异
- 对应文件：`src/main.py` 中的 `LinearRegression` 类

**Task 3: 过拟合与欠拟合诊断——学习曲线**

- 目标：绘制训练集与测试集的学习曲线，判断模型偏差方差状态
- 提示：横轴是训练样本数，纵轴是 MSE；观察两条曲线的gap与走势
- 对应文件：`src/main.py` 中的 `plot_learning_curve` 函数

**Task 4: L1 与 L2 正则化——稀疏解 vs 平滑解**

- 目标：实现 Ridge 回归（L2）和 Lasso 回归（L1），对比参数分布
- 提示：L2 正则项加入参数平方和，L1 正则项加入参数绝对值和；观察 L1 能将某些参数压为 0
- 对应文件：`src/main.py` 中的 `RidgeRegression`、`LassoRegression` 类

### 项目结构
- `src/main.py`（脚手架）：包含特征缩放、线性回归、学习曲线、正则化回归的全部代码框架，学生需补全 TODO 部分
- `answer/main.py`（参考答案）：完整的参考实现，包含所有 TODO 的答案
- `tests/test_answer.py`（测试文件）：pytest 测试，只验证 answer 目录下的参考实现

### 验收标准

- [ ] `StandardScaler` 正确实现 fit/transform，训练集均值≈0、标准差≈1
- [ ] `MinMaxScaler` 正确实现 fit/transform，训练集范围在 [0,1]
- [ ] `LinearRegression` 用正规方程求出的参数，能使预测值与真实值接近
- [ ] 学习曲线正确显示训练集误差随样本增加的变化趋势
- [ ] L1 正则化产生至少一个为 0 的参数，L2 正则化使参数整体缩小但非零

### 挑战任务（选做）

- 挑战 1：实现带正则化的梯度下降版本，而非闭式解
- 挑战 2：使用 sklearn 的波士顿房价真实数据集替换模拟数据，完整走一遍流程