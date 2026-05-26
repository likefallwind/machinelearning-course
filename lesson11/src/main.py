# -*- coding: utf-8 -*-
"""
特征工程实战：清洗数据，释放模型潜能
机器学习基础：从理论到实战 - 第11课

本文件是脚手架文件，包含特征工程完整流程的函数骨架。
学生需要根据 TODO 提示完成各个函数的实现。
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')


def generate_sample_data(n_samples=500):
    """
    生成模拟的患者体检数据集
    
    Returns:
        DataFrame: 包含患者体检数据的数据框
    """
    np.random.seed(42)
    
    # 创建模拟数据
    data = {
        'patient_id': range(1, n_samples + 1),
        'age': np.random.randint(18, 80, n_samples),
        'gender': np.random.choice(['男', '女'], n_samples),
        'height': np.random.normal(165, 10, n_samples),
        'weight': np.random.normal(65, 15, n_samples),
        'blood_pressure': np.random.normal(120, 20, n_samples),
        'heart_rate': np.random.normal(75, 10, n_samples),
        'education': np.random.choice(['高中以下', '高中', '本科', '硕士', '博士'], n_samples),
        'blood_type': np.random.choice(['A', 'B', 'AB', 'O'], n_samples),
        'city': np.random.choice(['北京', '上海', '广州', '深圳', '杭州'], n_samples),
        'smoking': np.random.choice(['是', '否'], n_samples),
        'exercise_frequency': np.random.choice(['从不', '偶尔', '经常', '每天'], n_samples),
        'health_score': np.random.randint(0, 101, n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # 引入缺失值（模拟真实场景）
    # age 5% 缺失
    age_missing_idx = np.random.choice(df.index, int(n_samples * 0.05), replace=False)
    df.loc[age_missing_idx, 'age'] = np.nan
    
    # blood_pressure 15% 缺失
    bp_missing_idx = np.random.choice(df.index, int(n_samples * 0.15), replace=False)
    df.loc[bp_missing_idx, 'blood_pressure'] = np.nan
    
    # heart_rate 35% 缺失（考虑删除）
    hr_missing_idx = np.random.choice(df.index, int(n_samples * 0.35), replace=False)
    df.loc[hr_missing_idx, 'heart_rate'] = np.nan
    
    # city 10% 缺失
    city_missing_idx = np.random.choice(df.index, int(n_samples * 0.10), replace=False)
    df.loc[city_missing_idx, 'city'] = np.nan
    
    # exercise_frequency 5% 缺失
    ef_missing_idx = np.random.choice(df.index, int(n_samples * 0.05), replace=False)
    df.loc[ef_missing_idx, 'exercise_frequency'] = np.nan
    
    # 创建目标变量：健康评分是否 >= 60（1=健康，0=不健康）
    df['healthy'] = (df['health_score'] >= 60).astype(int)
    
    return df


def handle_missing_values(df):
    """
    Task 1: 缺失值分析与策略选择
    
    分析数据的缺失情况，根据缺失比例和特征类型，选择合适的填充策略。
    
    策略选择规则：
    - 缺失比例 > 30%：考虑删除该特征
    - 数值型特征：分布接近正态用均值，右偏分布用中位数
    - 类别型特征：用众数或创建"缺失"类别
    
    Args:
        df: 原始数据框
        
    Returns:
        DataFrame: 处理缺失值后的数据框
    """
    df = df.copy()
    
    # TODO: 计算每列的缺失数量和缺失比例
    # 提示：使用 df.isnull().sum() 和 df.isnull().mean()
    
    # TODO: 对数值型特征进行处理
    # 1. 判断数值型特征（age, height, weight, blood_pressure, heart_rate）
    # 2. 根据分布选择均值或中位数填充
    # 3. 缺失比例 > 30% 的特征考虑删除
    
    # TODO: 对类别型特征进行处理
    # 1. 判断类别型特征（gender, education, blood_type, city, smoking, exercise_frequency）
    # 2. 用众数填充或标记为"缺失"
    
    # TODO: 更新 df 并返回
    
    raise NotImplementedError("handle_missing_values 函数需要实现")


def encode_categorical_features(df):
    """
    Task 2: 类别特征编码
    
    根据类别特征的特点，选择合适的编码方式：
    - 有序类别（学历、职称等）用标签编码，保留顺序关系
    - 无序类别（血型、城市等）用独热编码，避免引入虚假的数值关系
    
    Args:
        df: 处理缺失值后的数据框
        
    Returns:
        DataFrame: 编码后的数据框
    """
    df = df.copy()
    
    # TODO: 定义有序类别及其顺序映射
    # education: 高中以下 < 高中 < 本科 < 硕士 < 博士
    
    # TODO: 对有序类别使用标签编码（保留顺序）
    # 提示：使用 LabelEncoder 并自定义映射
    
    # TODO: 对无序类别使用独热编码
    # 提示：使用 pd.get_dummies 或 OneHotEncoder
    # 无序类别示例：gender, blood_type, city, smoking
    
    # TODO: 返回编码后的数据框
    
    raise NotImplementedError("encode_categorical_features 函数需要实现")


def select_features(X, y):
    """
    Task 3: 特征选择实战
    
    使用三种特征选择策略：
    - 过滤式：计算特征与目标变量的相关性（相关系数、卡方检验）
    - 包裹式：使用前向/后向逐步选择（RFE）
    - 嵌入式：训练带 L1 正则的模型，让模型自动稀疏化（LassoCV）
    
    Args:
        X: 特征矩阵
        y: 目标变量
        
    Returns:
        DataFrame: 包含三种方法选择的特征及其交集
    """
    
    # TODO: 实现过滤式特征选择
    # 提示：使用 SelectKBest + f_classif，卡方检验
    # 设定 k 为原始特征数的 50%~80%
    
    # TODO: 实现包裹式特征选择
    # 提示：使用 RFE (Recursive Feature Elimination)
    # 选择相同数量的特征
    
    # TODO: 实现嵌入式特征选择
    # 提示：使用 LassoCV 或带 L1 正则的 LogisticRegression
    # 选择系数不为零的特征
    
    # TODO: 找出三种方法的交集
    
    # TODO: 返回选中的特征列表
    
    raise NotImplementedError("select_features 函数需要实现")


def build_pipeline():
    """
    Task 4: Pipeline 整合
    
    将数据预处理和特征选择封装为 Pipeline
    
    Returns:
        Pipeline: 配置好的 scikit-learn Pipeline
    """
    
    # TODO: 创建并返回一个 Pipeline
    # Pipeline 应包含：StandardScaler、特征选择、LogisticRegression
    # 特征选择可使用 SelectKBest
    
    raise NotImplementedError("build_pipeline 函数需要实现")


def evaluate_model(X, y):
    """
    Task 4: 模型效果对比
    
    在原始数据与特征工程后的数据上训练模型，对比效果
    
    Args:
        X: 特征矩阵
        y: 目标变量
    """
    
    # TODO: 划分训练集和测试集
    # X_train, X_test, y_train, y_test = train_test_split(...)
    
    # TODO: 在原始数据上训练模型并评估
    
    # TODO: 使用 Pipeline 进行特征工程后训练并评估
    
    # TODO: 对比准确率，展示特征工程的价值
    
    raise NotImplementedError("evaluate_model 函数需要实现")


def main():
    """
    主函数：运行特征工程完整流程
    """
    print("=" * 60)
    print("特征工程实战：清洗数据，释放模型潜能")
    print("=" * 60)
    
    # 生成模拟数据
    print("\n[Step 0] 生成模拟患者体检数据集...")
    df = generate_sample_data(n_samples=500)
    print(f"数据集形状: {df.shape}")
    print(f"\n数据集前5行:")
    print(df.head())
    
    # Task 1: 缺失值处理
    print("\n" + "=" * 60)
    print("[Task 1] 缺失值分析与策略选择")
    print("=" * 60)
    df_cleaned = handle_missing_values(df)
    
    # Task 2: 类别特征编码
    print("\n" + "=" * 60)
    print("[Task 2] 类别特征编码")
    print("=" * 60)
    df_encoded = encode_categorical_features(df_cleaned)
    
    # 准备特征和目标变量
    X = df_encoded.drop(['patient_id', 'health_score', 'healthy'], axis=1)
    y = df_encoded['healthy']
    
    print(f"\n特征矩阵形状: {X.shape}")
    print(f"特征列表: {list(X.columns)}")
    
    # Task 3: 特征选择
    print("\n" + "=" * 60)
    print("[Task 3] 特征选择实战")
    print("=" * 60)
    selected_features = select_features(X, y)
    
    # Task 4: Pipeline 整合与效果对比
    print("\n" + "=" * 60)
    print("[Task 4] Pipeline 整合与效果对比")
    print("=" * 60)
    evaluate_model(X, y)
    
    print("\n" + "=" * 60)
    print("特征工程流程完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()