# 导入必要的库
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score

if __name__ == '__main__':
    # TASK 1: 数据加载与划分
    print("=" * 50)
    print("Task 1: 数据加载与划分")
    print("=" * 50)
    # 使用 load_iris() 加载数据
    iris = load_iris()
    X = iris.data
    y = iris.target
    # 使用 train_test_split() 划分训练集和测试集，测试集占 20%，random_state=42
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"训练集样本数: {X_train.shape[0]}, 测试集样本数: {X_test.shape[0]}")

    # TASK 2: 数据预处理 - 正确使用 StandardScaler
    print("\n" + "=" * 50)
    print("Task 2: 数据预处理 - 正确使用 StandardScaler")
    print("=" * 50)
    # 创建 StandardScaler 对象
    scaler = StandardScaler()
    # 对训练集使用 fit_transform() 进行标准化
    X_train_scaled = scaler.fit_transform(X_train)
    # 对测试集使用 transform() 进行标准化（使用训练集的均值和标准差）
    X_test_scaled = scaler.transform(X_test)
    print("数据预处理完成。")

    # TASK 3: 构建 Pipeline 串联预处理与模型
    print("\n" + "=" * 50)
    print("Task 3: 构建 Pipeline 串联预处理与模型")
    print("=" * 50)
    # 创建 Pipeline，包含 ('scaler', StandardScaler()) 和 ('classifier', LogisticRegression())
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(max_iter=200, random_state=42))
    ])
    # 使用 Pipeline 的 fit() 方法训练模型（使用原始训练数据）
    pipeline.fit(X_train, y_train)
    print("Pipeline 训练完成。")

    # TASK 4: GridSearchCV 自动超参数搜索
    print("\n" + "=" * 50)
    print("Task 4: GridSearchCV 自动超参数搜索")
    print("=" * 50)
    # 定义参数网格，键名为 'classifier__C' 和 'classifier__max_iter'
    param_grid = {
        'classifier__C': [0.01, 0.1, 1, 10, 100],
        'classifier__max_iter': [100, 200, 300]
    }
    # 创建 GridSearchCV 对象，设置 cv=5
    grid_search = GridSearchCV(pipeline, param_grid, cv=5, n_jobs=-1)
    # 使用 GridSearchCV 的 fit() 方法搜索最优参数
    grid_search.fit(X_train, y_train)
    print(f"最佳参数: {grid_search.best_params_}")
    print(f"最佳交叉验证得分: {grid_search.best_score_:.4f}")

    # 使用最佳模型在测试集上进行预测
    print("\n" + "=" * 50)
    print("模型评估")
    print("=" * 50)
    # 使用最佳模型在测试集上进行预测并输出准确率
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"测试集准确率: {accuracy:.4f}")