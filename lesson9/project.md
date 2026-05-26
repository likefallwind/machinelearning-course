## 项目：超参数调优实战

### 你将学到什么

- 区分模型参数与超参数的本质区别
- 使用网格搜索系统探索超参数空间
- 使用随机搜索高效采样超参数组合
- 通过学习曲线诊断过拟合或欠拟合问题
- 比较不同调参策略的效果

### 环境准备

- Python 3.8+
- scikit-learn
- numpy、matplotlib
- pandas

安装命令：`pip install scikit-learn numpy matplotlib pandas`

### 背景介绍

超参数是控制模型学习方式的配置开关，与模型参数的本质区别在于：模型参数由训练数据学习得到，超参数需要人工设定。

本项目使用乳腺癌数据集（sklearn 内置），通过 SVM 分类器演示超参数调优的完整流程。你将亲手实现网格搜索、随机搜索，并用学习曲线诊断模型状态，最终找到一组使模型性能最优的超参数配置。

### 任务分解

**Task 1: 超参数与模型参数的本质区别**

- **目标**: 定义一个 SVM 模型，对比超参数设定前后模型内部参数的变化
- **提示**: 创建 SVM 模型时设定 `C=1.0, kernel='rbf'`，调用 `fit()` 后观察 `model.coef_` 或 `model.support_vectors_` 等模型参数的变化。超参数（如 C、kernel）是我们设定的，模型参数（如 coef_）是由 `fit()` 从数据学习得到的
- **对应文件**: `src/main.py` 中的 `task_1_differentiate_params()` 函数

**Task 2: 网格搜索调参**

- **目标**: 使用 `GridSearchCV` 对 SVM 的 C 和 gamma 参数进行穷举搜索
- **提示**: 定义参数网格 `param_grid = {'C': [0.1, 1, 10], 'gamma': [0.01, 0.1, 1]}`，使用 5 折交叉验证评估每种组合，通过 `best_params_` 获取最优配置
- **对应文件**: `src/main.py` 中的 `task_2_grid_search()` 函数

**Task 3: 随机搜索调参**

- **目标**: 使用 `RandomizedSearchCV` 在超参数空间中随机采样搜索
- **提示**: 使用 `scipy.stats.uniform` 定义参数的连续分布，设定 `n_iter=20` 采样 20 个组合。对比两种方法找到的最优参数是否接近，评估运行时间差异
- **对应文件**: `src/main.py` 中的 `task_3_random_search()` 函数

**Task 4: 学习曲线诊断模型状态**

- **目标**: 绘制学习曲线，根据曲线形状诊断模型是过拟合还是欠拟合
- **提示**: 调用 `sklearn.model_selection.learning_curve`，绘制不同训练集大小下的训练分数与验证分数曲线。验证分数持续下降且与训练分数差距大 → 过拟合；两者都低 → 欠拟合。根据诊断结果建议调整方向（如增加正则化、增大训练数据等）
- **对应文件**: `src/main.py` 中的 `task_4_learning_curve()` 函数

**Task 5: 综合对比与总结**

- **目标**: 对比默认参数、网格搜索最优、随机搜索最优三种配置的测试集性能
- **提示**: 使用 `cross_val_score` 评估各配置的交叉验证分数，输出对比表格。思考：哪种方法更适合当前场景？随机搜索在高维超参数空间中为什么更高效？
- **对应文件**: `src/main.py` 中的 `task_5_compare_strategies()` 函数

### 项目结构
- `src/main.py`（脚手架）：主练习文件，包含 5 个 Task 函数的骨架代码，学生需补全 TODO 部分
- `answer/main.py`（参考答案）：参考实现：补全 scaffold 中的所有 TODO，输出完整可运行的调参流程代码
- `tests/test_answer.py`（测试文件）：pytest 测试，只验证 answer 目录下的参考实现

### 验收标准

- [ ] Task 1: 能说出 SVM 的 C 和 kernel 是超参数，fit() 后得到的 `coef_` 或 `support_vectors_` 是模型参数
- [ ] Task 2: `GridSearchCV` 能正确运行，输出包含 `best_params_` 和 `best_score_`
- [ ] Task 3: `RandomizedSearchCV` 能正确运行，对比了 20 次采样与网格搜索 9 种组合的效率
- [ ] Task 4: 学习曲线图清晰展示训练分数与验证分数随训练样本数的变化趋势，并能根据曲线形状给出诊断结论
- [ ] Task 5: 输出三种配置的性能对比表格，总结不同调参策略的适用场景

### 挑战任务（选做）

- **挑战 1**: 将调参范围扩展到决策树或随机森林等其他算法，对比不同算法的调参难度与效果
- [ ] **挑战 2**: 尝试使用 `optuna` 或 `hyperopt` 库实现贝叶斯优化调参，与网格搜索/随机搜索对比效率