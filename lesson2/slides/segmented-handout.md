## 数据集划分与交叉验证

### 概念解释

机器学习模型的训练过程本质上是在 **训练集** 上学习参数（权重、偏置等），随后通过 **验证集** 调整超参数（如学习率、网络层数、正则化系数），最后在 **测试集** 上评估模型的 **泛化能力**。三者的作用可以类比为：

| 数据集 | 角色 | 是否参与参数/超参数学习 |
|--------|------|--------------------------|
| 训练集 | 用来拟合模型，学习参数 | 是 |
| 验证集 | 用来选择模型、调参、 early stopping | 否 |
| 测试集 | 用来最终评估模型在未见数据上的表现 | 否 |

<!-- SLIDE_BREAK -->

常见的划分比例为 **70% / 15% / 15%**（或 **80% / 10% / 10%**），但并非绝对。数据量越大，测试集的比例可以越小；数据量极小（如几千条）时，往往采用 **交叉验证** 来最大化利用数据。

**交叉验证（Cross‑Validation）** 是一种在有限数据上更稳健的评估方法。最常用的是 **K‑折交叉验证**（K‑Fold CV）：

1. 将全部样本随机划分为 K 个大小相近的子集（称为"折"）；
2. 每次取其中 **1 折** 作为验证集，其余 **K‑1 折** 作为训练集；
3. 重复 K 次，得到 K 个评估指标；
4. 最终用这 K 个指标的平均值（以及标准差）来评估模型。

K‑折交叉验证的两个核心优势：
- **提高评估稳定性**：每个样本都被用作验证一次，降低了单次划分带来的噪声；
- **提升数据利用效率**：每个模型都在几乎全部数据上进行训练，尤其适合数据稀缺的场景。

<!-- SLIDE_BREAK -->

### 示例

下面给出两种常用实现方式：

1. **固定划分（hold‑out）**
   ```python
   from sklearn.model_selection import train_test_split
   from sklearn.datasets import make_regression
   from sklearn.ensemble import RandomForestRegressor
   from sklearn.metrics import mean_squared_error, r2_score

   # 生成随机回归数据集
   X, y = make_regression(n_samples=1000, n_features=10, noise=0.1, random_state=42)

   # 先划分出测试集（20%），再在剩余数据中划分训练/验证集（各50%）
   X_train_val, X_test, y_train_val, y_test = train_test_split(
       X, y, test_size=0.2, random_state=42)
   X_train, X_val, y_train, y_val = train_test_split(
       X_train_val, y_train_val, test_size=0.5, random_state=42)

   # 用训练集训练模型
   model = RandomForestRegressor(n_estimators=100, random_state=42)
   model.fit(X_train, y_train)

   # 在验证集上调参（如选择最佳 n_estimators）
   val_pred = model.predict(X_val)
   print("验证集 MSE:", mean_squared_error(y_val, val_pred))
   print("验证集 R²:", r2_score(y_val, val_pred))

   # 固定参数后在测试集上做最终评估
   test_pred = model.predict(X_test)
   print("测试集 MSE:", mean_squared_error(y_test, test_pred))
   print("测试集 R²:", r2_score(y_test, test_pred))
   ```

<!-- SLIDE_BREAK -->

2. **K‑折交叉验证**
   ```python
   from sklearn.model_selection import cross_val_score, KFold

   # 定义 K‑折交叉验证器
   kf = KFold(n_splits=5, shuffle=True, random_state=42)

   # 交叉验证返回的默认评分是负 MSE（sklearn 约定），需要取负并开根号得到 RMSE
   scores = cross_val_score(
       RandomForestRegressor(n_estimators=100, random_state=42),
       X, y, cv=kf, scoring='neg_mean_squared_error')
   mse_scores = -scores               # 转回正数
   rmse_scores = mse_scores**0.5

   print("各折 MSE:", mse_scores)
   print("平均 MSE:", mse_scores.mean(), "±", mse_scores.std())
   print("各折 RMSE:", rmse_scores)
   print("平均 RMSE:", rmse_scores.mean(), "±", rmse_scores.std())
   ```

<!-- SLIDE_BREAK -->

### 易错点

| 常见错误 | 说明 | 正确做法 |
|----------|------|----------|
| **不随机打乱数据** | 如果数据本身有序（如时间序列），直接划分会导致分布不均，模型学到的是"顺序"而非真实规律。 | 使用 `shuffle=True`（或手动打乱）后再划分；时间序列应采用 **时间切片** 而非随机划分。 |
| **将测试集用于调参** | 直接在测试集上选模型或调超参数，会导致 **信息泄露**，低估真实误差。 | 所有调参只能在训练/验证集上进行，测试集只能出现一次且只能用来报告最终性能。 |
| **交叉验证时未保持特征归一化/标准化的统一** | 若在每折内部独立进行 `StandardScaler`，会导致验证折的均值/标准差泄露训练折信息。 | 将 **预处理（如缩放）** 放进 `Pipeline`，交叉验证会把整个 pipeline 一起切分，避免数据泄露。 |
| **使用相同随机种子不固定** | 不同运行产生不同的划分，导致结果不可复现。 | 记录并共享 `random_state`（如 `random_state=42`），便于团队复现实验。 |

---

## 回归模型评估指标

### 概念解释

回归任务的目标是让预测值 `ŷ` 与真实值 `y` 尽可能接近。常用的衡量指标包括：

| 指标 | 公式 | 特点 | 常用场景 |
|------|------|------|----------|
| **均方误差 (MSE)** | \(\displaystyle \frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2\) | 对大误差平方放大，**敏感于异常点** | 当我们更在意大误差、想要抑制较大偏差时使用（如金融风险模型） |
| **均方根误差 (RMSE)** | \(\displaystyle \sqrt{MSE}\) | 与目标变量同单位，易于解释 | 常用于报告模型表现（因为单位与原始目标一致） |

<!-- SLIDE_BREAK -->

| 指标 | 公式 | 特点 | 常用场景 |
|------|------|------|----------|
| **平均绝对误差 (MAE)** | \(\displaystyle \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|\) | 对异常值 **鲁棒**，误差等权 | 当数据中可能存在噪声或异常值，且不希望这些点对模型评估产生过大影响时使用 |
| **决定系数 (R²)** | \(\displaystyle 1-\frac{\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}{\sum_{i=1}^{n}(y_i-\bar{y})^2}\) | 衡量模型解释的目标变量方差比例，取值范围通常 **\((-∞, 1]\)**，**1 为完美拟合** | 用于快速判断模型相对基准（均值预测）的提升程度，适用于业务报告 |

> **注意**：R² 在线性回归等模型中常被解释为 "模型解释了目标变量多少比例的变异"。但在非线性模型或存在严重欠拟合的情况下，R² 可能为负，表示模型比直接预测均值还差。

<!-- SLIDE_BREAK -->

### 示例

继续使用上面的回归数据，计算各种指标：

```python
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np

# 假设已有真实值 y_test 与预测值 test_pred
# 计算四个指标
mse = mean_squared_error(y_test, test_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, test_pred)
r2 = r2_score(y_test, test_pred)

print(f"MSE : {mse:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"MAE : {mae:.4f}")
print(f"R²  : {r2:.4f}")
```

**如何选择指标**？下面通过一个带异常值的简单实验直观展示：

```python
import matplotlib.pyplot as plt

# 生成含异常值的回归数据
np.random.seed(0)
X = np.linspace(0, 10, 100)
y = 2*X + 1 + np.random.randn(100)*1.5
y[90] = 100  # 添加极端异常点

# 划分训练/测试（此处仅演示，不做交叉验证）
X_train, X_test, y_train, y_test = train_test_split(X.reshape(-1,1), y, test_size=0.2, random_state=42)

# 两个简单模型：线性回归 vs. 对异常点不敏感的 HuberRegressor
from sklearn.linear_model import LinearRegression, HuberRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

pipe_lr = Pipeline([('scaler', StandardScaler()), ('model', LinearRegression())])
pipe_hb = Pipeline([('scaler', StandardScaler()), ('model', HuberRegressor())])

pipe_lr.fit(X_train, y_train)
pipe_hb.fit(X_train, y_train)

pred_lr = pipe_lr.predict(X_test)
pred_hb = pipe_hb.predict(X_test)

print("线性回归 – MSE:", mean_squared_error(y_test, pred_lr),
      "MAE:", mean_absolute_error(y_test, pred_lr),
      "R²:", r2_score(y_test, pred_lr))
print("Huber回归 – MSE:", mean_squared_error(y_test, pred_hb),
      "MAE:", mean_absolute_error(y_test, pred_hb),
      "R²:", r2_score(y_test, pred_hb))
```

<!-- SLIDE_BREAK -->

从输出可以看到：在同一组含异常点的测试集上，**线性回归** 的 MSE 远高于 **Huber 回归**（因为 MSE 对异常点平方放大），而 MAE 差异相对较小，R² 也相应更低。此实验说明：当我们关心整体误差时可以用 MSE/RMSE，当我们希望评估在异常干扰下的稳健性时更应关注 MAE（或使用鲁棒回归模型）。

### 易错点

| 常见错误 | 说明 | 正确做法 |
|----------|------|----------|
| **将 MSE 和 RMSE 混用** | MSE 单位是目标变量单位的平方，难以直接解释；RMSE 与目标变量同单位，更适合业务沟通。 | 报告时通常使用 **RMSE**；若只比较相对误差，则可以用 **MSE**（因为 MSE 与 RMSE 只差 sqrt，不影响模型比较的排序）。 |
| **忽略目标变量的尺度** | 若目标变量跨度极大（如房价预测中有的房子价值 100 万，有的 10 万），MAE 会被大值主导。 | 可使用 **相对误差**（如 MAPE）或 **归一化 RMSE（NRMSE）** 进行跨尺度比较。 |
| **误以为 R² 越高越好且永不为负** | 在模型严重欠拟合或使用了不合理的特征时，R² 可能为负。 | 当看到负 R² 时，需要检查模型结构、特征工程或是否出现数据泄漏，而不是盲目追求更高 R²。 |
| **不检查残差分布** | 仅凭 MSE/MAE 难以发现系统误差（如残差呈偏斜或周期性）。 | 绘制 **残差图**（残差 vs. 预测值）和 **Q‑Q 图**，确保模型假设（如同方差、正态）成立。 |

---

## 指标选择的实战原则

### 概念解释

在实际项目中，指标的选取并不是"哪个更好"，而是"哪个更符合业务需求"。以下是几条常用准则：

1. **关注大误差的代价**  
   - 若一次大偏差会导致严重后果（如金融风控、无人驾驶），应使用 **MSE / RMSE**，因为它会放大这些大误差的惩罚。  
   - 若每个错误的代价大致相同，则 **MAE** 更合适。

2. **对异常值的鲁棒性**  
   - 数据噪声较多或可能出现极端值（如传感器故障），**MAE** 或 **Huber Loss** 更稳健。  
   - 若异常点本身就是业务关注的重点（如欺诈检测），则需要 **专门建模**（如使用异常检测模型），而不是单纯依赖 MSE。

<!-- SLIDE_BREAK -->

3. **需要相对比较或业务解释**  
   - **R²** 能快速说明模型相较于"始终预测均值"提升了百分之多少，适合在报告中展示模型贡献。  
   - 若业务对误差有明确的容忍阈值（例如预测误差不超过 5%），可将误差阈值转化为 **自定义评分函数**（如 `np.mean(np.abs(y - ŷ) <= 0.05*y)`）。

4. **跨模型、跨任务的统一评价**  
   - 当需要在多种模型、不同特征集或不同数据集之间进行比较时，使用 **归一化 RMSE（NRMSE = RMSE / (y_max - y_min)）** 或 **相对 MAE（MAE / mean(y)）** 可消除尺度影响。

### 示例：业务场景下的指标选取

假设我们要预测 **房屋租金**（单位：元/月），业务方关注的痛点是：

- **租金误差超过 200 元** 时，用户体验下降明显，平台可能收到投诉；
- 但偶尔出现极端错误（如误把 5000 元租金预测成 3000 元）虽然损失大，但并不常见。

**决策**：因为业务对 **固定阈值误差** 更敏感，可以采用 **MAE** 作为主要评估指标；同时用 **RMSE** 监控异常误差，以防出现极端错误。

```python
# 示例：自定义阈值误差比例
def threshold_error_rate(y_true, y_pred, threshold=200):
    """返回误差超过阈值的样本比例"""
    return np.mean(np.abs(y_true - y_pred) > threshold)

print("阈值误差率:", threshold_error_rate(y_test, test_pred))
```

<!-- SLIDE_BREAK -->

### 易错点

| 常见错误 | 说明 | 正确做法 |
|----------|------|----------|
| **把单一指标当作唯一评价标准** | 真实业务往往伴随多个目标（精度、解释性、推理速度）。单一指标可能掩盖模型的其它缺陷。 | 构建 **指标矩阵**（如同时报告 MAE、RMSE、R²、阈值误差率），并在项目报告中阐明每个指标的侧重点。 |
| **在模型调参阶段使用与上线后评估不同的指标** | 调参时若采用 MSE，而实际业务关心 MAE，可能导致最终模型与业务需求不匹配。 | **统一评估流程**：调参、模型选择、最终报告均使用同一套指标（或在调参阶段使用业务指标）。 |
| **忽视数据分布的变化（概念漂移）** | 随着时间推移，目标变量的分布可能变化（如租金随季节波动），导致原先的指标不再适用。 | 定期 **重新评估模型**，并根据最新数据重新计算指标；必要时切换到 **在线学习** 或 **动态阈值**。 |

---

### 小结

- **数据划分**：训练集学习参数、验证集调超参、测试集评估泛化能力，务必保持 **随机打乱** 与 **信息隔离**。  
- **交叉验证**：K‑折 CV 能充分利用有限数据，提供更稳健的性能估计；记得把预处理放进 `Pipeline`，防止数据泄漏。  
- **回归指标**：MSE/RMSE 对大误差敏感，MAE 对异常值鲁棒，R² 描述相对改进；选指标要看 **业务需求** 与 **误差代价**。  
- **实践技巧**：在报告中同时展示多种指标、绘制残差图、并根据业务阈值自定义评分，以获得更完整的模型评估视角。

> **进阶路标**  
> - 想进一步提升模型对异常值的鲁棒性，可学习 **HuberRegressor、TweedieRegressor** 或 **损失函数的加权技巧**。  
> - 对于时序数据，推荐使用 **时间序列交叉验证**（如 `TimeSeriesSplit`）或 **滚动窗口评估**。  
> - 想在代码层面统一训练、验证、测试流程，可参考 **sklearn 的 `model_selection` 模块** 与 **mlflow、Weights & Biases** 等实验管理工具。

掌握以上概念与技巧后，你就能在真实项目中 **科学划分数据、可靠评估模型**，为后续的模型优化和部署奠定坚实基础。祝学习顺利！