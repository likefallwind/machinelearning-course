## 11.1 特征工程的重要性

### 概念解释

特征工程是机器学习中决定模型表现上限的关键环节。即使算法选择得当，原始数据未经适当处理，模型也难以发挥最佳性能。特征工程包括数据清洗、特征变换、特征构造和特征选择四个核心环节。本课程聚焦前三个环节中的最常见问题：缺失值处理、类别特征编码，以及特征选择策略。

数据预处理是特征工程的第一道关口。真实数据几乎不可避免地存在缺失值、异常值和噪声。特征变换则负责将原始数据转换为模型更容易理解的形态。举个例子，类别特征"血型"对人类有意义，但大多数算法无法直接处理"A型"这样的字符串，需要转换为数字形式。

<!-- SLIDE_BREAK -->

### 示例

```python
import pandas as pd
import numpy as np

# 查看数据集的缺失情况
df = pd.read_csv('data.csv')
missing_info = df.isnull().sum()
print(missing_info[missing_info > 0])  # 输出有缺失的列
```

### 易错点

一个常见误区是忽视缺失值的存在。当缺失比例较小时（如5%以内），均值填充通常可行；但当缺失比例超过30%时，应考虑删除该特征或使用更复杂的插补方法。另一个误区是认为所有特征都同等重要，实际上特征工程的目标是保留信息量最大的特征，剔除冗余和噪声特征。

<!-- SLIDE_BREAK -->

## 11.2 缺失值处理

### 概念解释

缺失值处理需要根据缺失模式和数据分布来选择策略。缺失模式分为三种：完全随机缺失（MCAR）、随机缺失（MAR）和非随机缺失（MNAR）。不同模式需要不同的处理思路。

**均值填充**适用于数值型特征且数据分布接近正态分布的情况。优点是简单快速，缺点是可能低估数据的方差。对于右偏分布的数值特征，中位数填充更稳健。

**常值填充**（如用0填充）适用于缺失值本身有明确业务含义的场景。比如"还款日期"为空可能代表未还款，用0或特定标记值更合理。

**删除策略**包括删除行（样本）或删除列（特征）。当缺失比例极高或缺失行在其他特征上也有重要信息时，删除特征可能是更好的选择。

<!-- SLIDE_BREAK -->

### 示例

```python
from sklearn.impute import SimpleImputer

# 策略一：均值填充
mean_imputer = SimpleImputer(strategy='mean')
df['age_filled'] = mean_imputer.fit_transform(df[['age']])

# 策略二：中位数填充
median_imputer = SimpleImputer(strategy='median')
df['income_filled'] = median_imputer.fit_transform(df[['income']])

# 策略三：常值填充
constant_imputer = SimpleImputer(strategy='constant', fill_value=0)
df['score_filled'] = constant_imputer.fit_transform(df[['score']])
```

<!-- SLIDE_BREAK -->

### 易错点

新手容易犯的错误是简单删除所有含缺失值的行，这会浪费大量数据。另一个常见错误是不区分数值型和类别型特征的填充策略。对于类别特征，均值填充不适用，应使用众数（最频繁值）填充或单独创建一个"缺失"类别来表示。

```python
# 类别特征使用众数填充
from sklearn.impute import SimpleImputer

cat_imputer = SimpleImputer(strategy='most_frequent')
df['city_filled'] = cat_imputer.fit_transform(df[['city']])
```

进阶提示：对于复杂的缺失模式，可以考虑使用 KNNImputer 或迭代插补（IterativeImputer）来考虑特征间的相关性。sklearn.impute 模块提供了这些高级方法。

<!-- SLIDE_BREAK -->

## 11.3 类别特征编码

### 概念解释

类别特征分为有序类别和无序类别，处理方式截然不同。

**标签编码（Label Encoding）** 将类别映射为整数0、1、2...。这种方法保留了有序关系，适用于类别本身存在天然顺序的场景。比如"学历"用标签编码很合适：小学=0，初中=1，高中=2，大学=3，硕士=4，博士=5——模型可以学到学历越高某些指标越高的规律。

**独热编码（One-Hot Encoding）** 为每个类别创建独立的二进制列。适用于无序类别，比如"城市"（北京、上海、广州、深圳之间没有顺序关系）。独热编码避免了模型错误假设类别间存在数值大小关系。

选择依据可以总结为：**类别有序用标签编码，类别无序用独热编码**。如果不确定，宁可选择独热编码，虽然会引入更多特征，但风险更小。

<!-- SLIDE_BREAK -->

### 示例

```python
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

# 标签编码示例：学历（有序）
education_map = {'小学': 0, '初中': 1, '高中': 2, '大学': 3, '硕士': 4, '博士': 5}
df['education_encoded'] = df['education'].map(education_map)

# 或使用 LabelEncoder（会自动分配整数编码）
le = LabelEncoder()
df['education_encoded'] = le.fit_transform(df['education'])

# 独热编码示例：城市（无序）
ohe = OneHotEncoder(sparse_output=False)
cities_encoded = ohe.fit_transform(df[['city']])

# 转换为 DataFrame 并合并
cities_df = pd.DataFrame(cities_encoded, columns=ohe.get_feature_names_out(['city']))
df = pd.concat([df, cities_df], axis=1)
```

<!-- SLIDE_BREAK -->

### 易错点

一个严重错误是对所有类别特征无脑使用标签编码。这会让算法错误地学习到"北京=0，上海=1，广州=2"中存在某种递增关系。另一个错误是独热编码时产生过多特征（类别数量巨大时），这会导致维度灾难和过拟合。遇到高基数类别（如邮政编码、用户ID），可以考虑频率编码或目标编码等降维技巧。

进阶提示：目标编码（Target Encoding）利用目标变量信息进行编码，效果好但有泄露风险，需要使用交叉验证或留出法来安全实现。

<!-- SLIDE_BREAK -->

## 11.4 特征选择与变换

### 概念解释

特征选择是控制模型复杂度、提升泛化能力的关键技术。特征选择策略分为三类：

**过滤式（Filter）**：基于统计指标筛选特征，与模型无关。常用指标包括相关系数、卡方检验、互信息等。优点是计算快、通用性强；缺点是忽略了特征与模型间的交互。比如，使用相关系数过滤掉与目标变量相关性低于0.1的特征。

**包裹式（Wrapper）**：用模型性能评估特征子集的好坏。典型方法是递归特征消除（RFE），逐步剔除贡献最小的特征。优点是针对性强；缺点是计算量大、容易过拟合。

**嵌入式（Embedded）**：在模型训练过程中自动完成特征选择，如L1正则化（Lasso）会将不重要特征的系数压缩为零，树模型（如随机森林）的特征重要性评分天然实现了特征筛选。优点是结合了过滤式和包裹式的优点，是实际应用中最为推荐的方式。

**多项式特征扩展**是另一种特征变换技术，通过组合现有特征创建新特征，捕捉非线性关系。比如，将特征x扩展为x²、x³、xy等项，可以帮助线性模型拟合曲线关系。

<!-- SLIDE_BREAK -->

### 示例

```python
from sklearn.feature_selection import SelectKBest, f_regression, RFE
from sklearn.linear_model import Lasso
from sklearn.ensemble import RandomForestRegressor

# 过滤式：选择与目标变量相关性最高的K个特征
selector = SelectKBest(f_regression, k=5)
X_selected = selector.fit_transform(X, y)
selected_features = feature_names[selector.get_support()]

# 包裹式：递归特征消除
model = RandomForestRegressor(n_estimators=100, random_state=42)
rfe = RFE(estimator=model, n_features_to_select=5)
rfe.fit(X, y)
selected_features = feature_names[rfe.get_support()]

# 嵌入式：Lasso 自动特征选择
lasso = Lasso(alpha=0.1)
lasso.fit(X, y)
selected_features = feature_names[lasso.coef_ != 0]

# 多项式特征扩展
from sklearn.preprocessing import PolynomialFeatures
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X[['feature1', 'feature2']])
```

<!-- SLIDE_BREAK -->

### 易错点

过滤式选择容易忽略特征间的组合效应——两个单独看来不重要的特征，组合后可能很有价值。包裹式选择的风险是过拟合和对特定模型的选择偏见，R²最高的特征子集未必在新数据上表现好。嵌入式方法虽然强大，但L1正则化的特征选择结果对超参数alpha敏感，需要调优。

一个实践建议：先用过滤式快速剔除明显无关的特征（大幅减少计算量），再用嵌入式方法进行精细筛选。多项式特征扩展会指数级增加特征数量，使用前务必考虑原始特征的维度。

进阶提示：boruta 算法是一种更鲁棒的包裹式特征选择方法，通过多轮迭代和随机对照来确认特征重要性，适合与随机森林等模型配合使用。

<!-- SLIDE_BREAK -->

## 总结

特征工程是连接原始数据与机器学习模型的桥梁。本课程覆盖了三个最核心的工程化问题：缺失值处理需要根据数据类型和分布选择合适的填充策略；类别特征编码要区分有序和无序类别选择标签编码或独热编码；特征选择则需要在过滤式、包裹式和嵌入式三种策略中权衡计算成本与选择精度。掌握这些基础技术，将为后续学习更高级的特征工程方法（如特征交叉、自动特征工程）奠定坚实基础。