## scikit-learn 统一 API 设计

### 概念解释

scikit-learn 之所以成为 Python 机器学习的首选库，核心在于其统一的 API 设计哲学。无论你使用线性回归、决策树还是支持向量机，核心方法调用保持一致：所有模型都实现 `fit()` 方法用于训练，`predict()` 方法用于预测转换器如 StandardScaler 实现 `fit()` 和 `transform()` 方法，而估计器则提供 `fit()` 和 `predict()` 接口。转换器还提供 `fit_transform()` 作为 `fit()` 后跟 `transform()` 的便捷写法。

这种设计让你掌握一个模型的用法后，可以无缝切换到其他模型，因为接口完全一致。学习成本大幅降低，代码可读性和可维护性显著提升。

<!-- SLIDE_BREAK -->

### 示例

```python
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

# 两个模型使用完全相同的 API
model1 = LogisticRegression()
model1.fit(X_train, y_train)
predictions1 = model1.predict(X_test)

model2 = DecisionTreeClassifier()
model2.fit(X_train, y_train)
predictions2 = model2.predict(X_test)
```

从逻辑回归切换到决策树，只需更换类名，其余代码保持不变。

<!-- SLIDE_BREAK -->

### 易错点

**混淆 transform 和 fit_transform**：初学者常在验证集或测试集上使用 `fit_transform()`，这会导致数据泄露——验证集的统计信息被纳入模型。正确做法是训练集用 `fit_transform()`，验证集和测试集只用 `transform()`。示例：

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)      # 只在训练集上 fit
X_val_scaled = scaler.transform(X_val)              # 用训练集的统计量
X_test_scaled = scaler.transform(X_test)            # 用训练集的统计量
```

---

## 数据预处理工具

### 概念解释

真实数据很少是干净的，需要预处理。scikit-learn 提供了丰富的转换器来处理数值和类别特征。数值特征常用的有 StandardScaler（标准化到均值0方差1）和 MinMaxScaler（归一化到指定范围，默认[0,1]）。类别特征需要使用 OneHotEncoder 或 OrdinalEncoder 进行编码。

预处理的核心原则是：**转换器的参数只能从训练集学习**，确保验证集和测试集模拟真实场景。

<!-- SLIDE_BREAK -->

### 示例

```python
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
import numpy as np

# 数值特征标准化
scaler = StandardScaler()
X_train_num = scaler.fit_transform(train_data[['age', 'income']])
X_test_num = scaler.transform(test_data[['age', 'income']])

# 归一化示例
minmax = MinMaxScaler()
X_train_normalized = minmax.fit_transform(X_train)

# 类别特征独热编码
encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
X_train_cat = encoder.fit_transform(train_data[['category']])
X_test_cat = encoder.transform(test_data[['category']])
```

<!-- SLIDE_BREAK -->

### 易错点

**忽视 handle_unknown 参数**：使用 OneHotEncoder 时，若测试集包含训练集未出现的类别，默认会报错。应设置 `handle_unknown='ignore'` 来避免。

**对数值和类别特征混淆处理**：初学者有时对数值特征使用 OneHotEncoder，导致维度爆炸；或对类别特征使用 StandardScaler，产生无意义的均值方差。处理前需明确特征类型。

**缺失值处理被忽视**：scikit-learn 的 SimpleImputer 可处理缺失值，但默认不自动处理。未处理的 NaN 会导致大多数模型报错。

---

## Pipeline 与 GridSearchCV

### 概念解释

Pipeline 是 scikit-learn 最重要的抽象之一，它将多个处理步骤串联成一个可调用的整体。每个步骤是 (名称, 转换器/估计器) 的元组，数据依次通过各转换器，最后一个步骤可以是转换器或估计器。Pipeline 本身实现了 `fit()` 和 `predict()` 接口，内部自动完成所有转换步骤的链式调用。

GridSearchCV 则提供自动化超参数搜索。它接受一个估计器（可以是 Pipeline）和参数网格，对每组参数进行交叉验证，最终返回最优参数组合和对应的模型。

两者结合使用是最佳实践：Pipeline 保证预处理和模型的一致性，GridSearchCV 保证超参数的自动化优选。

<!-- SLIDE_BREAK -->

### 示例

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV

# 构建 Pipeline
pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('svm', SVC())
])

# 定义参数网格，注意参数名称格式：步骤名__参数名
param_grid = {
    'svm__C': [0.1, 1, 10],
    'svm__kernel': ['linear', 'rbf'],
    'svm__gamma': ['scale', 'auto']
}

# GridSearchCV 自动搜索最优参数
grid_search = GridSearchCV(
    pipe,
    param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

# 查看最优参数和得分
print(f"最优参数: {grid_search.best_params_}")
print(f"最优交叉验证得分: {grid_search.best_score_:.3f}")

# 在测试集上评估
test_score = grid_search.score(X_test, y_test)
print(f"测试集准确率: {test_score:.3f}")
```

<!-- SLIDE_BREAK -->

### 易错点

**参数名称格式错误**：在 GridSearchCV 中为 Pipeline 内步骤指定参数时，必须使用 `步骤名__参数名` 格式（两个下划线）。写成 `svm.C` 或 `C` 都是错误的。

**混淆 best_estimator 和 best_params_**：`best_params_` 返回最优参数字典，`best_estimator_` 返回训练好的完整 Pipeline（包含最优参数）。预测时使用 `best_estimator_` 而非原始 Pipeline。

**训练集和测试集混淆**：GridSearchCV 内部通过交叉验证选择最优参数，但最终返回的 `best_estimator_` 已在全部训练数据上重新 fit。使用时直接调用 `predict()` 即可，无需手动重新 fit。

---

## 进阶学习路径

以上内容覆盖了 scikit-learn 最核心的 API 范式。进阶方向包括：使用 ColumnTransformer 对不同类型的列分别做预处理，实现更灵活的特征工程；使用 make_pipeline 自动生成 Pipeline，省去命名步骤的麻烦；探索更多高级模型如 XGBoost、LightGBM 的 sklearn 兼容接口；学习自定义转换器和估计器，将领域知识封装为可复用组件。