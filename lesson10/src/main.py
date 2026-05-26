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
    # TODO: 使用 load_iris() 加载数据
    # TODO: 使用 train_test_split() 划分训练集和测试集，测试集占 20%，random_state=42
    print("数据加载与划分完成。")

    # TASK 2: 数据预处理 - 正确使用 StandardScaler
    print("\n" + "=" * 50)
    print("Task 2: 数据预处理 - 正确使用 StandardScaler")
    print("=" * 50)
    # TODO: 创建 StandardScaler 对象
    # TODO: 对训练集使用 fit_transform() 进行标准化
    # TODO: 对测试集使用 transform() 进行标准化（使用训练集的均值和标准差）
    print("数据预处理完成。")

    # TASK 3: 构建 Pipeline 串联预处理与模型
    print("\n" + "=" * 50)
    print("Task 3: 构建 Pipeline 串联预处理与模型")
    print("=" * 50)
    # TODO: 创建 Pipeline，包含 ('scaler', StandardScaler()) 和 ('classifier', LogisticRegression())
    # TODO: 使用 Pipeline 的 fit() 方法训练模型（使用原始训练数据）
    print("Pipeline 训练完成。")

    # TASK 4: GridSearchCV 自动超参数搜索
    print("\n" + "=" * 50)
    print("Task 4: GridSearchCV 自动超参数搜索")
    print("=" * 50)
    # TODO: 定义参数网格，键名为 'classifier__C' 和 'classifier__max_iter'
    # TODO: 创建 GridSearchCV 对象，设置 cv=5
    # TODO: 使用 GridSearchCV 的 fit() 方法搜索最优参数
    print("超参数搜索完成。")

    # 使用最佳模型在测试集上进行预测
    print("\n" + "=" * 50)
    print("模型评估")
    print("=" * 50)
    # TODO: 使用最佳模型在测试集上进行预测并输出准确率
    print("测试集准确率: 0.0000")