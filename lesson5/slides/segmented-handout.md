## 5.1 特征缩放：让梯度下降不再「走迷宫」

### 概念解释

想象你在一片不平坦的地面上走路，地面在不同方向上的倾斜程度差异巨大——往东走一步就下降10米，往北走一步只下降0.01米。这就是未缩放特征时梯度下降面临的处境：当特征的量纲差异巨大时（如房屋面积在几千平方米，而房间数量只有几个），代价函数的等高线会呈狭长的椭圆状，梯度下降不得不在「窄边」方向上小心翼翼地迈小步，在「宽边」方向上才能大步前进。这导致收敛极慢，甚至可能振荡发散。

**标准化（Z-Score Normalization）** 将特征转换为均值为0、标准差为1的分布：

$$z = \frac{x - \mu}{\sigma}$$

**归一化（Min-Max Scaling）** 将特征映射到 [0, 1] 区间：

$$x' = \frac{x - x_{\min}}{x_{\max} - x_{\min}}$$

两种方法殊途同归，都是让所有特征在同一起跑线上。标准化更常用，因为它对异常值更稳健；归一化则适合已知数据有明确边界的场景。

<!-- SLIDE_BREAK -->

### 示例

```python
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# 模拟房价预测数据：面积(100-500)和房间数(1-6)
X = np.array([[350, 3], 
              [120, 1], 
              [480, 5], 
              [200, 2]])

# 标准化
scaler = StandardScaler()
X_standardized = scaler.fit_transform(X)
print("标准化后:\n", X_standardized)
# 输出特征均值接近0，标准差接近1

# 归一化
minmax = MinMaxScaler()
X_normalized = minmax.fit_transform(X)
print("归一化后:\n", X_normalized)
# 输出值都在 [0, 1] 范围内
```

<!-- SLIDE_BREAK -->

### 易错点

**误区：认为所有特征都需要缩放。** 实际上，对于取值本身已经是比例或概率的特征（如0到1之间的百分比），再次缩放反而可能丢失信息。另外，对决策树类算法（随机森林、XGBoost等），特征缩放通常不是必需的，因为树模型对特征的绝对数值不敏感。

**另一个常见错误：使用训练集的统计量来变换测试集。** fit_transform() 只应在训练集上调用，然后用训练集的均值和标准差来 transform 测试集——否则会面临「数据泄漏」问题，导致评估结果过于乐观。

<!-- SLIDE_BREAK -->

## 5.2 多元线性回归：矩阵形式的参数求解

### 概念解释

当输入特征从单一变量扩展为多个变量时，线性回归的假设函数变为：

$$h_\theta(x) = \theta_0 + \theta_1 x_1 + \theta_2 x_2 + \cdots + \theta_n x_n$$

用向量形式简洁表达为 $h_\theta(x) = \theta^T x$（这里假设 $x_0 = 1$ 以包含截距项）。

代价函数依然是最小二乘法：

$$J(\theta) = \frac{1}{2m} \sum_{i=1}^{m}(h_\theta(x^{(i)}) - y^{(i)})^2$$

当特征维度较高时，使用**正规方程**可以直接求出解析解：

$$\theta = (X^T X)^{-1} X^T y$$

其中 $X$ 是 $m \times (n+1)$ 的设计矩阵（含偏置列），$y$ 是目标向量。这条公式的背后是最小二乘的几何意义：我们要找到在特征空间中使得残差平方和最小的参数向量。

<!-- SLIDE_BREAK -->

### 示例

```python
import numpy as np

# 构造设计矩阵 X（加入全1列作为偏置）
X = np.array([[1, 100, 2],
              [1, 120, 3],
              [1, 200, 4],
              [1, 250, 5]])

y = np.array([150, 180, 280, 350])

# 正规方程求解
XtX = X.T @ X
XtX_inv = np.linalg.inv(XtX)
theta = XtX_inv @ X.T @ y

print("参数向量:", theta)
# theta[0] 是截距，theta[1:] 是各特征的系数
```

在实际工程中，直接用 `np.linalg.inv()` 求逆在矩阵病态（条件数过大）时可能产生数值不稳定。更稳妥的做法是使用 `np.linalg.lstsq()` 或 `np.linalg.solve()`，它们在数值上更稳健。

<!-- SLIDE_BREAK -->

### 易错点

**正规方程的陷阱：当 $(X^T X)$ 不可逆时怎么办？** 这通常发生在两个场景——(1) 特征之间存在精确的线性相关（多重共线性），(2) 特征数量超过样本数量。对于前者，需要移除冗余特征；对于后者，常规的正规方程失效，需要引入正则化或降维技术。这恰恰引出了下一节将要讨论的过拟合问题。

<!-- SLIDE_BREAK -->

## 5.3 过拟合与欠拟合：诊断与治疗

### 概念解释

**欠拟合（Underfitting）** 是模型太简单，以至于连训练数据的基本规律都捕捉不到——高偏差（Bias）状态。诊断特征是训练集和测试集的误差都很高。

**过拟合（Overfitting）** 是模型太复杂，它把训练数据中的噪声也当作规律学了进去——高方差（Variance）状态。诊断特征是训练误差很低但测试误差远高于训练误差。

**学习曲线**是诊断这两种状态的利器。我们分别在不同规模的训练集上训练模型，记录训练集和验证集（测试集）的性能。当训练集规模增大时，训练误差会逐渐上升（因为更大的数据集更难完美拟合），而验证误差会逐渐下降（因为模型学到了更多泛化规律）。

- 如果训练误差和验证误差都高且趋于接近 → 欠拟合，需要增加模型复杂度
- 如果训练误差低但验证误差高且差距大 → 过拟合，需要降低复杂度或增加数据

<!-- SLIDE_BREAK -->

### 示例

```python
import matplotlib.pyplot as plt
from sklearn.model_selection import learning_curve
from sklearn.linear_model import LinearRegression, PolynomialFeatures
from sklearn.pipeline import Pipeline

# 创建不同复杂度的模型
model_simple = Pipeline([
    ('poly', PolynomialFeatures(degree=1)),
    ('reg', LinearRegression())
])

model_complex = Pipeline([
    ('poly', PolynomialFeatures(degree=10)),
    ('reg', LinearRegression())
])

# 绘制学习曲线
train_sizes, train_scores, val_scores = learning_curve(
    model_complex, X, y, cv=5, 
    train_sizes=np.linspace(0.1, 1.0, 10),
    scoring='neg_mean_squared_error'
)

train_errors = -train_scores.mean(axis=1)
val_errors = -val_scores.mean(axis=1)

plt.plot(train_sizes, train_errors, 'o-', label='训练误差')
plt.plot(train_sizes, val_errors, 'o-', label='验证误差')
plt.xlabel('训练样本数')
plt.ylabel('MSE')
plt.legend()
plt.title('学习曲线：过拟合模型的表现')
```

如果观察到训练误差很低但验证误差远高于训练误差，说明模型在背诵训练数据而非学习规律。

<!-- SLIDE_BREAK -->

### 易错点

**混淆「模型在训练集上的性能」和「模型真实性能」。** 很多初学者只看训练集上的 R² 分数，看到0.99就以为大功告成。实际上，过拟合模型的训练集分数必然很高，问题在于泛化能力差。正确的做法是始终保留独立的验证集或使用交叉验证来评估。

**认为「增加训练数据」能解决一切问题。** 增加数据确实能帮助缓解过拟合，但如果模型假设本身有问题（如用线性模型拟合指数关系），再多的数据也无法弥补——这属于欠拟合的范畴，需要从根本上改变模型结构。

<!-- SLIDE_BREAK -->

## 5.4 L1 与 L2 正则化：控制模型复杂度的两种哲学

### 概念解释

正则化的核心思想是：在最小化代价函数的同时，惩罚参数的大小。对于线性回归：

- **L2 正则化（Ridge Regression）**：在代价函数中加入 $\lambda \sum_{j=1}^{n} \theta_j^2$，使参数趋向于小而均匀地分布。参数解析解为 $\theta = (X^T X + \lambda I)^{-1} X^T y$（其中 $I$ 是单位矩阵）。这相当于在 $X^T X$ 的对角线上加上一个正值，使得原本可能病态的矩阵变得良态，求逆更稳定。

- **L1 正则化（Lasso Regression）**：在代价函数中加入 $\lambda \sum_{j=1}^{n} |\theta_j|$，使得部分不重要的参数被压缩为零，从而实现特征选择。这种「稀疏化」特性使得 Lasso 成为一种嵌入式特征选择方法。

两种正则化的选择如同选择不同的工具刀：**Ridge** 像一把锉刀，把所有参数都均匀地磨小，适合特征之间有关联、但你不确定哪些真正重要的场景；**Lasso** 像一把剪刀，直接把不重要的枝干剪掉，适合希望自动进行特征筛选、模型解释性更强的场景。

<!-- SLIDE_BREAK -->

### 示例

```python
from sklearn.linear_model import Ridge, Lasso, ElasticNet

# L2 正则化（Ridge）
ridge = Ridge(alpha=1.0)
ridge.fit(X_train, y_train)

# L1 正则化（Lasso）
lasso = Lasso(alpha=1.0)
lasso.fit(X_train, y_train)

# 弹性网（L1 + L2 混合）
elastic = ElasticNet(alpha=1.0, l1_ratio=0.5)
elastic.fit(X_train, y_train)

# 查看稀疏性：Ridge 的参数普遍较小，Lasso 可能有很多零
print("Ridge 参数:", ridge.coef_)
print("Lasso 参数:", lasso.coef_)
```

**正则化系数 alpha 的选择需要谨慎。** alpha 太小，正则化几乎不起作用，模型仍可能过拟合；alpha 太大，模型被过度惩罚，参数被压缩到趋近于零，导致欠拟合。最佳做法是通过交叉验证来选择 alpha 的值：

```python
from sklearn.model_selection import GridSearchCV

ridge_cv = GridSearchCV(Ridge(), {'alpha': [0.01, 0.1, 1, 10, 100]}, cv=5)
ridge_cv.fit(X_train, y_train)
print("最佳 alpha:", ridge_cv.best_params_)
```

**忽视特征缩放与正则化的关系。** L1 和 L2 正则化都对参数的「大小」进行惩罚。如果特征之间量纲差异巨大，那么数值大的特征对应的参数更容易被正则化「盯上」，导致不公平的惩罚。因此，在应用正则化之前，务必先进行特征标准化。

<!-- SLIDE_BREAK -->

### 进阶路标

当特征数量动辄成千上万（如文本数据的词袋模型）时，Lasso 的稀疏解特性配合稀疏矩阵存储能大幅降低内存占用；若想在保持稀疏性的同时兼顾稳定性，Elastic Net（L1+L2 混合正则化）是值得探索的方向。此外，更深入的理解可以延伸到正则化与贝叶斯估计的等价性——L2 正则化对应于先验为高斯分布的最大后验估计，L1 正则化对应于先验为拉普拉斯分布的最大后验估计。