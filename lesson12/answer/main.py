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
    # Task 1 - 使用pd.read_csv()加载数据
    try:
        df = pd.read_csv(file_path)
        print(f"成功加载数据，共 {len(df)} 条记录")
        return df
    except FileNotFoundError:
        print(f"文件 {file_path} 未找到，使用示例数据")
        # 生成示例数据用于演示
        np.random.seed(42)
        n_samples = 500
        data = {
            'square_feet': np.random.randint(500, 5000, n_samples),
            'bedrooms': np.random.randint(1, 6, n_samples),
            'bathrooms': np.random.randint(1, 4, n_samples),
            'year_built': np.random.randint(1950, 2023, n_samples),
            'garage_spaces': np.random.randint(0, 4, n_samples),
            'lot_size': np.random.randint(1000, 20000, n_samples),
            'neighborhood_quality': np.random.randint(1, 11, n_samples),
            'price': np.random.randint(50000, 500000, n_samples)
        }
        df = pd.DataFrame(data)
        return df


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
    
    # Task 1 - 打印数据基本信息（形状、列名）
    print(f"\n数据集形状: {df.shape}")
    print(f"数据列名: {list(df.columns)}")
    
    # Task 1 - 使用isnull().sum()统计缺失值
    missing_values = df.isnull().sum()
    print(f"\n缺失值统计:")
    print(missing_values[missing_values > 0] if missing_values.sum() > 0 else "无缺失值")
    
    # Task 1 - 使用describe()查看数值特征分布
    print(f"\n数值特征统计信息:")
    print(df.describe())
    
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
    
    # Task 2 - 分离特征和标签（假设最后一列是目标变量）
    X = df.iloc[:, :-1]  # 所有特征列
    y = df.iloc[:, -1]   # 目标变量（价格）
    print(f"特征数量: {X.shape[1]}")
    print(f"样本数量: {X.shape[0]}")
    
    # Task 2 - 处理数值特征的缺失值（中位数填充）
    for col in X.columns:
        if X[col].isnull().sum() > 0:
            median_val = X[col].median()
            X[col].fillna(median_val, inplace=True)
            print(f"  已用中位数 {median_val} 填充 {col} 的缺失值")
    print("数值特征缺失值处理完成")
    
    # Task 2 - 使用train_test_split划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"训练集大小: {len(X_train)}")
    print(f"测试集大小: {len(X_test)}")
    
    # Task 2 - 特征标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("特征标准化完成")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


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
    
    # Task 3 - 定义模型字典，包含至少3种模型
    models = {
        'LinearRegression': LinearRegression(),
        'RandomForestRegressor': RandomForestRegressor(random_state=42),
        'GradientBoostingRegressor': GradientBoostingRegressor(random_state=42)
    }
    
    for name, model in models.items():
        print(f"\n训练模型: {name}")
        
        # Task 3 - 模型训练
        model.fit(X_train, y_train)
        
        # Task 3 - 模型预测
        y_pred = model.predict(X_test)
        
        # Task 3 - 计算评估指标（RMSE和R²）
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        # Task 3 - 存储结果
        results[name] = {
            'model': model,
            'rmse': rmse,
            'r2': r2,
            'predictions': y_pred
        }
        print(f"  RMSE: {rmse:.4f}")
        print(f"  R²: {r2:.4f}")
    
    # Task 3 - 使用GridSearchCV进行超参数调优（针对随机森林）
    print("\n对RandomForestRegressor进行超参数调优...")
    param_grid = {
        'n_estimators': [50, 100, 150],
        'max_depth': [5, 10, 15],
        'min_samples_split': [2, 5]
    }
    
    rf_model = RandomForestRegressor(random_state=42)
    grid_search = GridSearchCV(
        rf_model, param_grid, cv=5, scoring='neg_mean_squared_error', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_params = grid_search.best_params_
    best_model = grid_search.best_estimator_
    y_pred_best = best_model.predict(X_test)
    best_rmse = np.sqrt(mean_squared_error(y_test, y_pred_best))
    best_r2 = r2_score(y_test, y_pred_best)
    
    results['RandomForestRegressor_Tuned'] = {
        'model': best_model,
        'rmse': best_rmse,
        'r2': best_r2,
        'predictions': y_pred_best,
        'best_params': best_params
    }
    
    print(f"最佳参数: {best_params}")
    print(f"调优后RMSE: {best_rmse:.4f}")
    print(f"调优后R²: {best_r2:.4f}")
    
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
    
    # Task 4 - 使用joblib.dump()保存模型和标准化器
    model_artifacts = {
        'model': model,
        'scaler': scaler
    }
    joblib.dump(model_artifacts, MODEL_PATH)
    print(f"模型已保存到: {MODEL_PATH}")
    
    # Task 4 - 使用joblib.load()加载模型和标准化器
    loaded_artifacts = joblib.load(MODEL_PATH)
    loaded_model = loaded_artifacts['model']
    loaded_scaler = loaded_artifacts['scaler']
    print("模型加载成功")
    
    # Task 4 - 对新数据进行预测
    predictions = loaded_model.predict(sample_data)
    print(f"对新数据的预测完成，共 {len(predictions)} 条预测结果")
    print(f"预测值: {predictions}")
    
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