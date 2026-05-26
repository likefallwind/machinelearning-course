## 问题定义与评估指标设计

机器学习项目的起点不是数据，而是问题。很多初学者容易犯的错误是直接下载一个数据集就开始训练模型，这样做往往导致方向错误或事倍功半。 <!-- SLIDE_BREAK -->

### 从业务需求到 ML 问题

将业务需求转化为机器学习问题需要完成三个步骤：**明确输入**、**定义输出**、**确定任务类型**。

以一个典型的用户流失预测场景为例。业务需求可能是“减少客户流失”，但这个表述无法直接用于建模。我们需要将其转化为具体的机器学习问题：

**业务需求 → 机器学习问题**

- 输入：用户的历史行为数据（购买记录、浏览记录、客服交互等）
- 输出：用户在未来30天内是否会流失（流失定义：30天内无任何登录行为）
- 任务类型：二分类问题 <!-- SLIDE_BREAK -->

### 标签定义的关键条件

在这个转化过程中，特别需要注意**标签的定义**。标签定义必须满足两个条件：**可观测性**和**无数据泄漏**。

**可观测性**：我们能够在训练时获得真实的标签。例如，如果我们用“用户最终是否取消订阅”作为标签，但这个信息在用户实际取消订阅之前是无法获得的，这就违反了可观测性原则。

**无数据泄漏**：标签不能包含与预测时不可用的信息。例如，如果我们用“用户最终是否取消订阅”作为标签，但用户取消订阅的时间点正好是我们要预测的时间点之后，就会产生数据泄漏。 <!-- SLIDE_BREAK -->

### 评估指标的选择策略

评估指标应该与业务目标对齐，不同任务类型对应不同的指标体系。

对于二分类问题，常用的评估指标包括：

- **准确率（Accuracy）**：适用于类别均衡的场景，但类别不平衡时会产生误导
- **精确率（Precision）**：适用于“宁可错杀、不可放过”的场景，如垃圾邮件检测
- **召回率（Recall）**：适用于“宁可放过、不可错杀”的场景，如疾病筛查
- **F1 分数**：精确率和召回率的调和平均，适用于两者需要平衡的场景
- **AUC-ROC**：不依赖于分类阈值，能够评估模型在不同阈值下的整体表现 <!-- SLIDE_BREAK -->

### 回归问题评估指标与综合考量

对于回归问题，常用的评估指标包括：

- **MAE（平均绝对误差）**：对异常值稳健，但不可微，优化困难
- **MSE（均方误差）**：可微，但受异常值影响大
- **RMSE（均方根误差）**：与 MSE 单位一致，更易解释
- **R²**：表示模型对目标变量方差的解释程度，取值范围 0~1

**易错点提示**：在实际项目中，不要只使用单一指标。即使选择了 AUC 作为主要指标，也要同时关注 KS 值、Lift 值等业务相关指标，因为业务决策往往需要多维度考量。 <!-- SLIDE_BREAK -->

## 数据探索与预处理全流程

数据质量决定模型上限，数据预处理占整个项目工作量的 60% 以上。掌握系统化的数据处理方法至关重要。 <!-- SLIDE_BREAK -->

### 探索性数据分析（EDA）

EDA 不是简单的数据看一眼，而是一套结构化的分析流程。

**缺失值分析**：首先统计每个特征的缺失比例。对于缺失比例超过 50% 的特征，需要谨慎评估其价值；对于缺失比例在 5%-50% 之间的特征，需要根据业务逻辑选择合适的填充策略。

```python
import pandas as pd
import numpy as np

# 查看缺失值情况
missing_info = df.isnull().sum()
missing_pct = (missing_info / len(df)) * 100
missing_df = pd.DataFrame({
    '缺失数量': missing_info,
    '缺失比例(%)': missing_pct
}).sort_values('缺失比例(%)', ascending=False)
```

**分布分析**：通过直方图和 QQ 图判断数值特征是否符合正态分布，通过条形图了解类别特征的分布。分布异常往往暗示数据质量问题，如某些值被错误编码。 <!-- SLIDE_BREAK -->

### 相关性分析与数据质量

**相关性分析**：计算特征之间的相关系数矩阵，识别高度相关的特征对。高度相关的特征（|r| > 0.9）可能导致多重共线性问题，在线性模型中需要处理。

```python
import seaborn as sns
import matplotlib.pyplot as plt

# 相关性热力图
corr_matrix = df.corr()
plt.figure(figsize=(12, 8))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm')
plt.title('特征相关性矩阵')
plt.tight_layout()
```

**易错点提示**：分布异常往往暗示数据质量问题。如果发现某个数值特征的分布严重偏离正态分布，不要急于删除或修改数据，应该首先排查数据录入环节是否存在错误。 <!-- SLIDE_BREAK -->

### 预处理的核心方法

**数值特征处理**是数据预处理的重要组成部分，主要包括以下三个方面：

**缺失值填充**：中位数填充适合有异常值的数据，均值填充适合近似正态分布的数据。

**标准化**：StandardScaler（Z-score 标准化）适合大多数场景；MinMaxScaler 适合有明确边界的情况。

**异常值处理**：可以通过 IQR 方法（四分位距）或 Z-score 方法识别异常值。

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
df['feature_normalized'] = scaler.fit_transform(df[['feature']])
``` <!-- SLIDE_BREAK -->

### 类别特征处理方法

**类别特征处理**主要包含三种编码方式，适用于不同的业务场景：

**标签编码（Label Encoding）**：适用于类别间存在顺序关系的特征，如教育程度（小学/中学/大学）。

**独热编码（One-Hot Encoding）**：适用于类别间无顺序关系且类别数量不太多的特征。

**目标编码（Target Encoding）**：适用于高基数的类别特征，但需要使用交叉验证防止过拟合。

```python
from sklearn.preprocessing import OneHotEncoder

encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
encoded_features = encoder.fit_transform(df[['category_feature']])
```

**易错点提示**：在训练集和测试集上分别进行 fit_transform 是常见错误。正确的做法是只在训练集上 fit_transform，然后用相同的 transformer 在测试集上 transform。这是因为测试集应该模拟“未见过的数据”，我们不能让模型提前“看到”测试集的分布信息。 <!-- SLIDE_BREAK -->

### 进阶特征工程

**进阶路标**：特征工程还有很多高级技巧，值得进一步学习和探索：

**分箱（Binning）**：将连续变量转换为离散变量，可以捕获非线性关系。

**特征交叉**：通过组合多个特征创建新特征，帮助模型捕捉特征间的交互作用。

**时序特征提取**：对于时间序列数据，可以提取趋势、季节性等时序特征。

建议学习 `category_encoders` 库（支持多种高级编码方式）和 `tsfresh` 库（专注于时序特征自动提取）。 <!-- SLIDE_BREAK -->

## 模型训练、评估与持久化

模型训练不是一蹴而就的过程，而是需要迭代优化。系统化的训练和评估流程能够帮助你找到最优模型配置。 <!-- SLIDE_BREAK -->

### 模型选择与调优策略

面对众多算法，正确的做法是**"先广度、后深度"**。

首先用默认参数快速比较多个算法的表现，筛选出 2-3 个表现较好的算法，然后进行细致的超参数调优。这种策略可以帮助你在有限的时间内找到最合适的模型。

```python
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC

# 定义候选模型
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Random Forest': RandomForestClassifier(n_estimators=100),
    'Gradient Boosting': GradientBoostingClassifier(),
    'SVM': SVC(kernel='rbf')
}

# 快速比较
results = {}
for name, model in models.items():
    scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')
    results[name] = {
        'mean': scores.mean(),
        'std': scores.std()
    }
    print(f"{name}: AUC = {scores.mean():.4f} (+/- {scores.std():.4f})")
``` <!-- SLIDE_BREAK -->

### 超参数调优核心工具

**超参数调优**的核心工具是 GridSearchCV 和 RandomizedSearchCV：

**GridSearchCV**：适合参数空间较小的情况，会穷举所有参数组合，确保找到全局最优解。

**RandomizedSearchCV**：适合参数空间较大的情况，通过随机采样找到近似最优解，效率更高。

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [3, 5, 7, None],
    'min_samples_split': [2, 5, 10],
    'learning_rate': [0.01, 0.05, 0.1]
}

grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring='roc_auc',
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train, y_train)
print(f"最佳参数: {grid_search.best_params_}")
print(f"最佳分数: {grid_search.best_score_:.4f}")
```

**易错点提示**：超参数调优时使用的评分指标需要与项目评估指标一致。如果业务上关注召回率，就不要用 AUC 作为调优目标。另外，交叉验证的折数（cv 参数）不宜过小，否则评估结果不稳定。 <!-- SLIDE_BREAK -->

### 模型持久化与部署

训练好的模型需要持久化以便后续使用。sklearn 提供了 `joblib` 和 `pickle` 两种序列化方式，推荐使用 `joblib`，它在处理大型 numpy 数组时效率更高。

```python
import joblib

# 保存模型
joblib.dump(best_model, 'model/random_forest_model.joblib')

# 保存数据预处理器（同样重要）
joblib.dump(scaler, 'model/scaler.joblib')
joblib.dump(encoder, 'model/encoder.joblib')
```

**易错点提示**：保存模型时一定要同时保存预处理器和模型本身。只保存模型而丢失预处理器会导致部署时无法正确处理新数据。另外，定期用新数据验证模型表现，如果性能明显下降，说明数据分布已经发生变化，需要重新训练。 <!-- SLIDE_BREAK -->

### 完整预测流程

加载和使用模型的完整流程：

```python
# 加载模型和预处理器
model = joblib.load('model/random_forest_model.joblib')
scaler = joblib.load('model/scaler.joblib')
encoder = joblib.load('model/encoder.joblib')

# 对新数据进行预测
def predict_new_data(new_data):
    # 先预处理
    new_data_scaled = scaler.transform(new_data[['numerical_feature']])
    new_data_encoded = encoder.transform(new_data[['category_feature']])
    
    # 合并特征
    X_new = np.hstack([new_data_scaled, new_data_encoded])
    
    # 预测
    return model.predict(X_new)
```

### 进阶学习路标

**进阶路标**：模型部署涉及 Flask/FastAPI 服务化、Docker 容器化、模型版本管理（MLflow）等内容，建议参考《Machine Learning Engineering》或相关在线课程深入学习。掌握这些技能可以帮助你将机器学习模型真正落地到生产环境中。