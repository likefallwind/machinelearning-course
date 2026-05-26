"""
端到端房价预测项目
项目目标：基于历史房屋数据，建立房价预测模型，帮助评估师快速估算房屋售价
业务目标：模型预测误差控制在15%以内
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os

# 数据路径
DATA_PATH = "housing_data.csv"
MODEL_PATH = "best_model.pkl"


def load_data(file_path=DATA_PATH):
    """
    加载数据集
    
    Args:
        file_path: 数据文件路径
        
    Returns:
        DataFrame: 加载的房屋数据
    """
    # TODO: Task 1 - 使用pd.read_csv()加载数据
    pass


def explore_data(df):
    """
    数据探索：了解数据基本情况
    
    Args:
        df: 房屋数据DataFrame
        
    Returns:
        dict: 包含数据探索结果的字典
    """
    print("=" * 50)
    print("Task 1: 问题定义与数据探索")
    print("=" * 50)
    
    # TODO: Task 1 - 打印数据基本信息（形状、列名）
    pass
    
    # TODO: Task 1 - 使用isnull().sum()统计缺失值
    pass
    
    # TODO: Task 1 - 使用describe()查看数值特征分布
    pass
    
    return {"shape": df.shape, "columns": list(df.columns)}


def preprocess_data(df):
    """
    数据预处理与特征工程
    
    Args:
        df: 原始房屋数据DataFrame
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test, scaler)
    """
    print("\n" + "=" * 50)
    print("Task 2: 数据预处理与特征工程")
    print("=" * 50)
    
    # TODO: Task 2 - 分离特征和标签（假设最后一列是目标变量）
    pass
    
    # TODO: Task 2 - 处理数值特征的缺失值（中位数填充）
    pass
    
    # TODO: Task 2 - 使用train_test_split划分训练集和测试集
    pass
    
    # TODO: Task 2 - 特征标准化
    pass
    
    return X_train, X_test, y_train, y_test, scaler


def train_and_evaluate(X_train, X_test, y_train, y_test):
    """
    模型选择与超参数调优
    
    Args:
        X_train: 训练特征
        X_test: 测试特征
        y_train: 训练标签
        y_test: 测试标签
        
    Returns:
        dict: 包含训练结果的字典，包括最佳模型和评估指标
    """
    print("\n" + "=" * 50)
    print("Task 3: 模型选择与超参数调优")
    print("=" * 50)
    
    results = {}
    
    # TODO: Task 3 - 定义模型字典，包含至少3种模型
    # 提示：LinearRegression、RandomForestRegressor、GradientBoostingRegressor
    models = {}
    
    for name, model in models.items():
        print(f"\n训练模型: {name}")
        
        # TODO: Task 3 - 模型训练
        pass
        
        # TODO: Task 3 - 模型预测
        pass
        
        # TODO: Task 3 - 计算评估指标（RMSE和R²）
        pass
        
        # TODO: Task 3 - 存储结果
        pass
    
    # TODO: Task 3 - 使用GridSearchCV进行超参数调优（可选，针对最佳模型）
    pass
    
    return results


def save_and_predict(model, scaler, sample_data):
    """
    模型部署与持久化
    
    Args:
        model: 训练好的模型
        scaler: 数据标准化器
        sample_data: 用于预测的样本数据
    """
    print("\n" + "=" * 50)
    print("Task 4: 模型部署与持久化")
    print("=" * 50)
    
    # TODO: Task 4 - 使用joblib.dump()保存模型和标准化器
    pass
    
    # TODO: Task 4 - 使用joblib.load()加载模型和标准化器
    pass
    
    # TODO: Task 4 - 对新数据进行预测
    pass
    
    return predictions


def main():
    """
    主函数：执行端到端房价预测流程
    """
    print("端到端房价预测项目启动！")
    print("-" * 50)
    
    # Step 1: 加载数据
    df = load_data()
    
    # Step 2: 数据探索
    explore_data(df)
    
    # Step 3: 数据预处理
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df)
    
    # Step 4: 模型训练与评估
    results = train_and_evaluate(X_train, X_test, y_train, y_test)
    
    # Step 5: 获取最佳模型并保存
    if results:
        best_model_name = min(results, key=lambda x: results[x]['rmse'])
        best_model = results[best_model_name]['model']
        print(f"\n最佳模型: {best_model_name}")
        print(f"最佳RMSE: {results[best_model_name]['rmse']:.4f}")
        print(f"最佳R²: {results[best_model_name]['r2']:.4f}")
        
        # Step 6: 模型持久化与预测
        # 创建样本数据用于测试预测功能
        sample = X_test[:5]
        predictions = save_and_predict(best_model, scaler, sample)
        print(f"\n预测结果: {predictions}")


if __name__ == "__main__":
    main()