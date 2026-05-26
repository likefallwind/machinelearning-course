# 第 4 课：线性回归算法与优化

## 4.1 线性假设函数：向量化表示与参数的几何意义  

### 概念解释  

线性回归的核心是 **假设函数**（hypothesis），它把特征映射到一个预测值。  
在一维情形下，假设函数写作  

\[
f(x)=w\,x+b
\]

其中 **\(w\)** 是斜率（权重），**\(b\)** 是截距（偏置）。  

当特征为 **\(n\) 维向量** \(\mathbf{x}=(x_1,\dots,x_n)^{\top}\) 时，假设函数可以写成向量化的形式  

\[
f(\mathbf{x})=\mathbf{w}^{\top}\mathbf{x}+b
\]

其中 \(\mathbf{w}\in\mathbb{R}^{n}\) 与 \(b\in\mathbb{R}\) 为模型参数。  
把偏置吸收进增广向量里，常把特征矩阵 \(\mathbf{X}\) 设为 \(m\times (n+1)\)（最后一列全为 1），参数向量 \(\boldsymbol{\theta}=(\mathbf{w},b)^{\top}\)，则  

\[
f(\mathbf{X})=\mathbf{X}\boldsymbol{\theta}
\]

**几何意义**：  
- 在二维平面 \(\mathbb{R}^2\) 中，\(w\) 表示直线的斜率，\(b\) 表示与 \(y\) 轴的截距。  
- 在更高维空间 \(\mathbb{R}^n\) 中，\(\mathbf{w}\) 指向数据分布的 **主方向**（若特征已标准化），\(b\) 则是该方向上平移的距离。  

### 示例  

假设有 4 条样本，特征为 2 维：  

\[
\mathbf{X}= \begin{bmatrix}
1 & 2 & 1\\
3 & 1 & 1\\
2 & 4 & 1\\
5 & 0 & 1
\end{bmatrix},
\quad
\mathbf{y}= \begin{bmatrix}
5\\6\\7\\8\end{bmatrix}
\]

这里最后一列是偏置列 1。参数向量 \(\boldsymbol{\theta}=(w_1,w_2,b)^{\top}\)。  
利用向量化运算一次性得到全部预测  

\[
\hat{\mathbf{y}} = \mathbf{X}\boldsymbol{\theta}
\]

### 易错点  

1. **忘记加入偏置列**：若只用原始特征矩阵 \(\mathbf{X}\)（不含全 1 列），模型将只能表示过原点的直线，偏离实际截距。  
2. **形状不匹配**：`np.dot(X, w)` 时若 `w` 维度不对，会报 “shapes not aligned” 错误；确保 `w` 长度为 `n+1`（含偏置）。  
3. **未标准化导致数值不稳定**：不同特征的量纲差异大，会让 \(\mathbf{w}\) 的各分量尺度相差悬殊，进而影响学习率选取和收敛速度。  

---

## 4.2 均方误差损失函数：凸性、唯一最优解与正规方程  

### 概念解释  

**均方误差（Mean Squared Error，MSE）** 定义为  

\[
J(\mathbf{w},b)=\frac{1}{2m}\sum_{i=1}^{m}\bigl(f(\mathbf{x}^{(i)})-y^{(i)}\bigr)^2
\]

使用矩阵记号，\( \mathbf{X}\in\mathbb{R}^{m\times (n+1)} \)，\( \mathbf{y}\in\mathbb{R}^{m} \)，则  

\[
J(\boldsymbol{\theta})=\frac{1}{2m}\bigl\|\mathbf{X}\boldsymbol{\theta}-\mathbf{y}\bigr\|^2
\]

#### 凸性证明（概念层面）  

损失函数是 **二次型**，其 Hessian 矩阵为  

\[
\nabla^2 J(\boldsymbol{\theta}) = \frac{1}{m}\mathbf{X}^{\top}\mathbf{X}
\]

只要 \(\mathbf{X}^{\top}\mathbf{X}\) 是 **半正定**（对任意 \(\mathbf{u}\)，\(\mathbf{u}^{\top}\mathbf{X}^{\top}\mathbf{X}\mathbf{u}\ge 0\)），则 Hessian 矩阵半正定，\(J\) 为 **凸函数**。  
如果 \(\mathbf{X}\) 列满秩（即特征之间线性独立），\(\mathbf{X}^{\top}\mathbf{X}\) 正定，**全局唯一最小点** 必然存在。  

#### 正规方程（闭式解）  

令梯度为零：\(\nabla J(\boldsymbol{\theta})=0\)  

\[
\mathbf{X}^{\top}\mathbf{X}\,\boldsymbol{\theta}^{*}= \mathbf{X}^{\top}\mathbf{y}
\quad\Longrightarrow\quad
\boldsymbol{\theta}^{*}= (\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{X}^{\top}\mathbf{y}
\]

这就是 **正规方程（Normal Equation）**，它直接给出最优参数的解析解，无需迭代。  

> **进阶提示**：当特征数 \(n\) 非常大（\(n>10^4\)）或矩阵奇异时，使用 **伪逆** `np.linalg.pinv` 或加入正则项 \(\lambda\mathbf{I}\) 来提升数值稳定性。  

### 示例  

沿用上面的数据，求正规方程解：

```python
X = np.array([[1, 2, 1],
              [3, 1, 1],
              [2, 4, 1],
              [5, 0, 1]])
y = np.array([5, 6, 7, 8])

theta = np.linalg.inv(X.T @ X) @ X.T @ y   # 闭式解
print(theta)   # [w1, w2, b]
```

如果列不满秩（如存在共线性），`np.linalg.inv` 会抛异常，换成 `np.linalg.pinv` 可得最小范数解。  

### 易错点  

1. **损失函数的归一化系数**：有的教材使用 \(\frac{1}{2m}\)，有的使用 \(\frac{1}{m}\)。系数只影响梯度的大小，对最优解位置没有影响，但会导致学习率需要相应调节。  
2. **忽视特征尺度**：未对特征做均值归零、方差归一化时，\(\mathbf{X}^{\top}\mathbf{X}\) 的特征值差异巨大，使正规方程求解时数值误差放大，求逆不稳定。  
3. **混淆伪逆与普通逆**：在不可逆情况下（列不满秩），使用普通逆会导致 `LinAlgError`，应使用 `np.linalg.pinv` 或加入正则化项 \(\lambda\mathbf{I}\)。  

---

## 4.3 梯度下降法：负梯度迭代、学习率与收敛诊断  

### 概念解释  

当特征维度较大或样本量极大时，直接求解正规方程的计算代价为 \(O(n^3)\)。**梯度下降（Gradient Descent，GD）** 通过 **沿负梯度方向迭代** 来逼近最优解，复杂度仅为 \(O(m\cdot n \cdot k)\)，其中 \(k\) 为迭代次数。  

#### 更新规则（以 MSE 为例）  

\[
\begin{aligned}
\mathbf{w} &:= \mathbf{w} - \alpha \frac{1}{m}\mathbf{X}^{\top}\!(\mathbf{X}\boldsymbol{\theta}-\mathbf{y})_{:n} \\
b &:= b - \alpha \frac{1}{m}\sum_{i=1}^{m}\bigl(\mathbf{x}^{(i)}\mathbf{w}+b - y^{(i)}\bigr)
\end{aligned}
\]

其中 \(\alpha>0\) 为 **学习率**（step size），控制每次更新的幅度。  

#### 学习率对收敛的影响  

| 学习率 \(\alpha\) | 收敛表现 | 常见症状 |
|-------------------|----------|----------|
| 太小（< 1e‑5） | 需要极多迭代才能下降，训练时间爆表 | 学习曲线几乎水平 |
| 适中（0.01–0.1） | 快速下降且平稳收敛 | 曲线平滑下降 |
| 太大（> 0.5） | 越过最优点，可能震荡或发散 | 损失值上下跳动、爆炸式增长 |

**收敛判定**：常用方法包括  

- **绝对改进**：\(\|J^{(t)}-J^{(t-1)}|<\varepsilon\)  
- **相对改进**：\(\frac{|J^{(t)}-J^{(t-1)}|}{J^{(t-1)}}<\varepsilon\)  
- **固定迭代次数**：根据经验预设迭代数（如 10 k）并配合学习曲线观察。  

#### 学习曲线的绘制  

绘制每次迭代的损失值 \(J^{(t)}\)，可以直观看到：  

- 是否出现**震荡**（学习率过大）  
- 是否出现**平台期**（学习率过小或特征尺度不一致）  
- 是否达到**平稳**（收敛）  

### 示例  

下面给出一个完整的 **批量梯度下降（Batch GD）** 实现（Python/NumPy）：

```python
import numpy as np
import matplotlib.pyplot as plt

def linear_regression_gd(X, y, alpha=0.1, n_iter=1000, tol=1e-6):
    """
    参数
    ----------
    X : (m, n) ndarray，已包含偏置列（全1列）
    y : (m,) real target
    alpha : 学习率
    n_iter : 最大迭代次数
    tol : 收敛阈值（相对改进）

    返回
    -------
    theta : (n,) 参数向量
    loss_history : 每次迭代的损失记录
    """
    m, n = X.shape
    theta = np.zeros(n)               # 初始化参数
    loss_history = []

    for i in range(n_iter):
        # 1. 计算预测值
        pred = X @ theta
        # 2. 计算误差
        error = pred - y
        # 3. 计算梯度
        grad = (1/m) * (X.T @ error)
        # 4. 更新
        theta -= alpha * grad
        # 5. 记录损失
        loss = (1/(2*m)) * np.dot(error, error)
        loss_history.append(loss)

        # 简单收敛判断：相对改进 < tol
        if i > 0 and abs(loss_history[i] - loss_history[i-1]) / loss_history[i-1] < tol:
            print(f"在第 {i} 次迭代收敛")
            break

    return theta, loss_history

# 示例使用
X = np.array([[1, 2, 1],
              [3, 1, 1],
              [2, 4, 1],
              [5, 0, 1]])
y = np.array([5.0, 6.0, 7.0, 8.0])

# 标准化（可选，仅为了演示）
X[:, :2] = (X[:, :2] - X[:, :2].mean(axis=0)) / X[:, :2].std(axis=0)

theta, loss_hist = linear_regression_gd(X, y, alpha=0.1, n_iter=5000)

plt.plot(loss_hist)
plt.xlabel('迭代次数')
plt.ylabel('MSE')
plt.title('学习曲线')
plt.show()
```

运行后，你会看到损失随迭代迅速下降；若把 `alpha` 调至 0.5，可能会观察到曲线剧烈震荡甚至发散。  

### 易错点  

1. **未做特征标准化**：梯度大小与特征尺度成正比，导致同一学习率在不同维度上表现悬殊，可能出现“方向”偏离。  
2. **学习率设置不当**：过高导致数值溢出或震荡，过低导致训练极慢。建议先用 **对数尺度** 探索（如 0.001、0.01、0.1）并绘制学习曲线。  
3. **误把偏置列忘记**：若在 `X` 中忘记加全 1 列，梯度更新公式里的 `b` 将始终为 0，导致截距始终不更新。  
4. **收敛判断过于宽松**：仅检查 `loss < 1e-3` 可能误以为收敛，实际仍未达到最小值；建议同时监控 **参数更新的范数** \(\|\Delta\boldsymbol{\theta}\|\)。  

---

## 进阶路标：正规方程 vs. 梯度下降  

| 方法 | 优点 | 缺点 | 适用场景 |
|------|------|------|----------|
| **正规方程** | 直接得到闭式解，无需手动调学习率 |  计算复杂度 \(O(n^3)\)，数值不稳定（奇异性） | 特征数 \(n\) 小于几千，且矩阵 \(\mathbf{X}^{\top}\mathbf{X}\) 可逆 |
| **梯度下降** | 对大规模数据更高效，易于加入正则化、学习率调度 | 需调学习率、迭代次数，可能局部收敛到非全局最优（非凸时） | 特征数或样本量很大，或需要实时在线学习 |

如果你的数据特征数超过 **10 000** 或出现 **共线性**，建议使用 **带正则化的最小二乘**（Ridge）或 **随机梯度下降（SGD）** 结合 **学习率衰减** 来提升收敛速度。  

---  

**本讲义的核心要点**：  
1. **线性假设函数** 的向量/矩阵写法是实现高效算法的基石；别忘了偏置列。  
2. **均方误差** 是凸函数，\(\mathbf{X}^{\top}\mathbf{X}\) 正定时拥有唯一最优解；正规方程提供闭式解，但对大特征维度不友好。  
3. **梯度下降** 通过负梯度迭代逼近最优解，学习率是调节收敛速度与稳定性的关键；学习曲线是诊断收敛和调参的利器。  

掌握这三个概念后，你已经具备从理论到实现线性回归的全部工具，后续可以在项目 `project.md` 中将这些知识应用到真实数据集上，进行模型训练、评估与调优。祝学习愉快！