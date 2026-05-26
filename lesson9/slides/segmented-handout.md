## 9.1 超参数与模型参数：本质区别与调参的必要性

在机器学习中，**参数（Parameters）** 是一个经常被混淆的概念。我们需要严格区分两类本质不同的参数。

**概念解释**

**模型参数（Model Parameters）** 是模型从训练数据中自动学习得到的。以线性回归为例，权重系数 w 和偏置项 b 就是模型参数——它们通过最小化损失函数（如 MSE）由算法自动计算得出，我们不需要也不应该手动指定这些值。模型参数的维度由数据特征决定，其值取决于训练过程。

<!-- SLIDE_BREAK -->

**超参数（Hyperparameters）** 则是模型的“配置开关”，需要我们在训练之前人为设定。超参数不是从数据学习的，而是由开发者根据经验或实验来选择的。例如：学习率 α 控制梯度下降的步长大小；决策树的最大深度限制模型的复杂度；正则化强度 λ 决定对模型复杂度的惩罚力度；K 近邻算法中的 K 值决定预测时参考的邻居数量。

**为什么必须调参？**

超参数的选择直接影响模型性能。同样的算法（如 SVM），使用不同的超参数配置，性能可能相差 10% 以上。超参数调优的目的是找到一组使模型在验证集上表现最好的配置，这是提升模型性能的关键手段之一。

<!-- SLIDE_BREAK -->

**示例**

```python
from sklearn.svm import SVC

# model_params: 由训练数据学习得到
model = SVC(C=1.0, kernel='rbf')  # C 和 kernel 是超参数
# 训练后 model.fit(X_train, y_train) 会自动求出模型内部的决策函数参数

# 超参数控制模型的学习方式：
# - C 越大 -> 对误分类的惩罚越重 -> 模型更复杂 -> 容易过拟合
# - C 越小 -> 容忍错误分类 -> 模型更简单 -> 容易欠拟合
```

<!-- SLIDE_BREAK -->

**易错点**

- **混淆两类参数**：新手常问“为什么不也用梯度下降来自动学习 C 值？”答案是 C 不是从数据学习的，而是控制学习方式的配置。
- **超参数选择随意**：看到别人代码用 C=1.0 就直接照抄，不理解这个值背后的含义和影响范围。正确的做法是理解每个超参数的物理意义，然后通过实验确定适合当前数据和任务的取值。
- **忘记调参**：认为模型参数学好就完事了，忽略超参数的影响。实际上，特征工程 + 超参数调优往往比换算法带来的提升更显著。

---

## 9.2 网格搜索与随机搜索：穷举与随机采样的调参策略对比

**概念解释**

当超参数空间（Hyperparameter Space）包含多个参数时，我们需要系统地探索这个空间，找到最优或近似最优的配置。两种最常用的策略是**网格搜索**和**随机搜索**。

**网格搜索（Grid Search）** 采用穷举策略：定义每个超参数的可能取值集合，然后枚举所有可能的组合。假设有两个超参数：`C = [0.1, 1, 10]` 和 `gamma = [0.01, 0.1, 1]`，网格搜索会逐一评估 3×3 = 9 种组合，计算每种组合的交叉验证得分，最终选择得分最高的配置。

<!-- SLIDE_BREAK -->

**随机搜索（Random Search）** 则在超参数空间中随机采样固定数量的组合。与网格搜索不同，它不需要遍历所有组合，而是根据概率分布随机抽取。例如，同样采样 9 个样本，随机搜索可能只探索 9 个随机选择的点，而非均匀分布的网格点。

**对比与适用场景**

| 特性 | 网格搜索 | 随机搜索 |
|------|----------|----------|
| 采样方式 | 穷举所有组合 | 随机抽取固定数量 |
| 时间复杂度 | O(n₁ × n₂ × ... × CV_folds) | O(n_samples × CV_folds) |
| 高维优势 | 维度爆炸，组合数激增 | 更高效，尤其当只有部分参数重要时 |
| 探索能力 | 保证找到网格内的最优 | 可能遗漏最优，但大概率接近 |

**为什么随机搜索在高维更有效？**

研究表明，当超参数空间中只有少数参数真正重要时，随机搜索往往比网格搜索更高效。原因在于：网格搜索在不重要维度上浪费了大量探索次数，而随机搜索更可能覆盖到关键参数的重要取值区域。Bergstra 和 Bengio 的论文《Random Search for Hyper-parameter Optimization》通过实验证实了这一结论。

<!-- SLIDE_BREAK -->

**示例：使用 scikit-learn 实现**

```python
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.svm import SVC
import numpy as np

# 定义超参数搜索空间
param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': [0.001, 0.01, 0.1, 1],
    'kernel': ['rbf', 'linear']
}

# 网格搜索：穷举所有组合
grid_search = GridSearchCV(
    estimator=SVC(),
    param_grid=param_grid,
    cv=5,          # 5折交叉验证评估每组配置
    scoring='accuracy',
    n_jobs=-1      # 使用所有CPU核心并行计算
)
grid_search.fit(X_train, y_train)
print(f"网格搜索最优参数: {grid_search.best_params_}")
print(f"最优得分: {grid_search.best_score_:.4f}")

# 随机搜索：随机采样
param_dist = {
    'C': stats.loguniform(1e-3, 1e3),   # 对数均匀分布
    'gamma': stats.loguniform(1e-4, 1e-1),
    'kernel': ['rbf', 'linear']
}

random_search = RandomizedSearchCV(
    estimator=SVC(),
    param_distributions=param_dist,
    n_iter=30,        # 只采样30个组合
    cv=5,
    scoring='accuracy',
    random_state=42    # 保证可复现
)
random_search.fit(X_train, y_train)
```

<!-- SLIDE_BREAK -->

**易错点**

- **搜索空间定义过大**：网格搜索时将 C 的范围设为 [0.001, 0.002, 0.003, ..., 1000]，组合数爆炸导致计算时间过长。先用对数尺度粗略搜索，再在有前景的区域精细搜索。
- **忘记交叉验证**：直接用训练集评估不同超参数配置，这样会导致对训练集过拟合的配置被误判为最优。使用交叉验证在独立的验证集上评估，才能获得可靠的泛化性能估计。
- **随机搜索的随机性**：随机搜索结果不固定，每次可能不同。务必设置 `random_state` 参数以保证结果可复现。

---

## 9.3 贝叶斯优化：有策略地探索超参数空间

**概念解释**

网格搜索和随机搜索都是“无指导”的搜索方法——它们不考虑之前的评估结果，下一个探索点与之前的结果完全独立。**贝叶斯优化（Bayesian Optimization）** 则利用历史评估信息来指导后续探索，实现“智能搜索”。

贝叶斯优化的核心思想是构建一个**代理模型（Surrogate Model）** 来近似表示“超参数配置 → 模型性能”的映射函数。每次评估一组超参数后，用结果更新代理模型；然后基于代理模型选择下一个最有希望的配置点。

<!-- SLIDE_BREAK -->

**工作流程**

1. **初始化**：随机评估几个超参数组合，记录性能结果
2. **建模**：用高斯过程（Gaussian Process）或树模型（如 Parzen estimator）拟合“超参数 → 性能”的映射
3. **选择下一个点**：定义**采集函数（Acquisition Function）**，如 Expected Improvement（EI）或 Upper Confidence Bound（UCB），在代理模型预测的基础上，平衡探索（高不确定性区域）和利用（预测高性能区域）
4. **迭代**：评估选中的配置，用新结果更新代理模型，重复步骤 2-3 直到达到预算限制

**为什么比随机搜索更高效？**

贝叶斯优化在每次选择时都考虑了历史信息——如果某个区域之前评估过且表现不错，下次探索时会更倾向于在它附近寻找；反之，如果某个区域从未被探索过但根据代理模型预测可能有潜力，也会适度探索。这种“学习”的策略使得在有限的评估预算下，更可能接近最优配置。

<!-- SLIDE_BREAK -->

**示例：使用 hyperopt 库**

```python
from hyperopt import fmin, tpe, hp, Trials, STATUS_OK
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score

# 定义超参数搜索空间（使用条件表达式）
space = {
    'C': hp.loguniform('C', np.log(1e-2), np.log(1e2)),
    'gamma': hp.loguniform('gamma', np.log(1e-4), np.log(1e-1)),
    'kernel': hp.choice('kernel', ['rbf', 'linear'])
}

# 定义目标函数
def objective(params):
    clf = SVC(**params)
    scores = cross_val_score(clf, X_train, y_train, cv=5, scoring='accuracy')
    return {'loss': -scores.mean(), 'status': STATUS_OK}

# 使用 Tree-structured Parzen Estimator (TPE) 算法
trials = Trials()
best = fmin(
    fn=objective,
    space=space,
    algo=tpe.suggest,
    max_evals=100,      # 评估100次
    trials=trials,
    rstate=np.random.default_rng(42)
)

print(f"最优配置: {best}")
```

<!-- SLIDE_BREAK -->

**易错点**

- **计算预算分配不当**：贝叶斯优化需要足够多的迭代才能发挥优势，通常建议至少评估 50-100 次。对于小规模问题，网格搜索或随机搜索可能更简单直接。
- **搜索空间设计**：超参数空间的定义影响优化效果。如果先验范围设得太窄，可能错过真正的最优区域。使用对数尺度定义连续参数（如 C、gamma）的搜索范围通常更合理。
- **混淆代理模型和最终模型**：代理模型只是用来指导搜索，不代表最终模型的性能。最终模型是用最优超参数在完整训练集上重新训练的。

---

## 9.4 学习曲线分析：诊断模型问题的可视化工具

**概念解释**

**学习曲线（Learning Curve）** 是机器学习中诊断模型问题的重要工具。它展示了模型在训练集和验证集上的性能随训练样本数量增加而变化的关系。通过观察曲线形态，我们可以判断模型当前的状态（过拟合、欠拟合或良好拟合）并指导后续改进方向。

**曲线形态与模型状态**

**欠拟合（Underfitting）**：训练集和验证集的得分都很低，且随着样本增加，两条曲线趋于接近但都处于低位。这表明模型容量不足以捕捉数据中的模式。

**过拟合（Overfitting）**：训练集得分很高但验证集得分较低，两者之间存在明显差距。随着样本增加，验证集得分可能继续提升或趋于平稳，但与训练集的差距不会显著缩小。

**良好拟合（Good Fit）**：训练集和验证集得分都较高，且两者差距适中，验证集曲线趋于平稳。

<!-- SLIDE_BREAK -->

**示例：绘制学习曲线并解读**

```python
import matplotlib.pyplot as plt
from sklearn.model_selection import learning_curve
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# 创建包含预处理和模型的 Pipeline
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', LogisticRegression(max_iter=1000))
])

# 计算学习曲线数据
train_sizes, train_scores, val_scores = learning_curve(
    pipeline,
    X_train, y_train,
    train_sizes=np.linspace(0.1, 1.0, 10),  # 从10%到100%的训练样本
    cv=5,                      # 5折交叉验证
    scoring='accuracy',
    n_jobs=-1,
    shuffle=True,
    random_state=42
)

# 计算均值和标准差
train_mean = train_scores.mean(axis=1)
train_std = train_scores.std(axis=1)
val_mean = val_scores.mean(axis=1)
val_std = val_scores.std(axis=1)

# 绘制学习曲线
plt.figure(figsize=(10, 6))
plt.plot(train_sizes, train_mean, 'o-', color='blue', label='训练集得分')
plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.2, color='blue')
plt.plot(train_sizes, val_mean, 'o-', color='orange', label='验证集得分')
plt.fill_between(train_sizes, val_mean - val_std, val_mean + train_std, alpha=0.2, color='orange')
plt.xlabel('训练样本数量')
plt.ylabel('准确率')
plt.title('学习曲线分析')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('learning_curve.png', dpi=150)
plt.show()
```

<!-- SLIDE_BREAK -->

**改进方向指导**

| 曲线形态 | 问题诊断 | 改进策略 |
|----------|----------|----------|
| 训练/验证得分都低 | 欠拟合 | 增加模型复杂度（如增加特征、减小正则化）；换用更复杂的模型；诊断并改进数据质量 |
| 训练得分高、验证得分低，两曲线差距大 | 过拟合 | 增加训练样本；简化模型（如减少特征、增大正则化）；使用集成方法 |
| 验证曲线仍在上升 | 边际效应未达到 | 增加更多训练样本可能有帮助 |
| 两条曲线都已收敛且接近 | 良好拟合 | 当前模型和样本量配置合理，可考虑微调或集成 |

**易错点**

- **只关注验证集曲线**：学习曲线的关键在于两条曲线的**相对关系**。如果只看验证集得分，可能误判为“还有提升空间”而忽略过拟合问题。
- **混淆学习曲线与验证曲线**：有时“学习曲线”也指“验证曲线”（模型在验证集上的性能随训练轮次/epoch 的变化），特指训练过程中的曲线。明确上下文中的含义。
- **样本量不足时的误判**：当训练样本非常少（如<100）时，学习曲线的估计方差较大，可能产生误导。可以考虑增加 CV 的折数或使用重复交叉验证来获得更稳定的估计。

---

## 核心概念回顾

| 概念 | 关键要点 |
|------|----------|
| **超参数 vs 模型参数** | 超参数需人工设定、控制学习过程；模型参数从数据自动学习 |
| **网格搜索** | 穷举所有组合，保证在定义空间内找到最优，但计算成本高 |
| **随机搜索** | 随机采样固定数量，在高维空间更高效，可能错过最优但大概率接近 |
| **贝叶斯优化** | 利用历史信息建模性能函数，平衡探索与利用，适合计算预算有限的情况 |
| **学习曲线** | 通过训练/验证曲线诊断过拟合或欠拟合，指导数据收集和模型改进方向 |

**进阶学习路径**：如需更深入，可探索协方差矩阵自适应进化策略（CMA-ES）等高级优化方法，以及自动化机器学习（AutoML）框架如 Auto-sklearn、Ray Tune 等，它们将超参数调优集成到完整的模型选择 pipeline 中。