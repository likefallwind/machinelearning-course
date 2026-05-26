# -*- coding: utf-8 -*-
"""
房价预测：数据划分与模型评估实战
机器学习基础：从理论到实战 - 第 2 课

本文件是脚手架文件，包含数据加载、固定划分、交叉验证、指标计算的函数框架。
关键逻辑处标注了 # TODO 或 # TASK，学生需要补全这些部分。
"""

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split, KFold
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings

# 忽略 sklearn 警告
warnings.filterwarnings('ignore')


def load_boston_data():
    """
    加载波士顿房价数据集
    
    Returns:
        X: 特征矩阵 (n_samples, n_features)
        y: 目标变量 (n_samples,)
        feature_names: 特征名称列表
    """
    print("=" * 60)
    print("Task 1: 加载并探索数据")
    print("=" * 60)
    
    # TODO: 使用 fetch_openml 获取波士顿房价数据集
    # 注意：scikit-learn 1.2+ 中 load_boston 已废弃
    # 提示：dataset_id = 'boston'
    boston = fetch_openml(name='boston', version=1, as_frame=True, parser='auto')
    
    # 获取特征和目标变量
    X = boston.data
    y = boston.target
    
    # 处理可能的数据类型问题
    if hasattr(X, 'values'):
        X = X.values
    if hasattr(y, 'values'):
        y = y.values
    
    # 确保 y 是数值类型
    y = y.astype(float)
    
    feature_names = list(boston.feature_names)
    
    print(f"数据集形状: {X.shape}")
    print(f"特征数量: {len(feature_names)}")
    print(f"样本数量: {len(y)}")
    print(f"特征名称: {feature_names}")
    print(f"目标变量(房价)统计:")
    print(f"  - 均值: {np.mean(y):.2f}")
    print(f"  - 标准差: {np.std(y):.2f}")
    print(f"  - 最小值: {np.min(y):.2f}")
    print(f"  - 最大值: {np.max(y):.2f}")
    print()
    
    return X, y, feature_names


def split_data_holdout(X, y, test_size=0.15, val_size=0.15, random_state=42):
    """
    固定划分数据集为训练集、验证集、测试集
    
    Args:
        X: 特征矩阵
        y: 目标变量
        test_size: 测试集比例
        val_size: 验证集比例
        random_state: 随机种子，保证可复现性
    
    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
    print("=" * 60)
    print("Task 2: 固定划分 (Hold-out)")
    print("=" * 60)
    
    # TODO: 实现两步划分
    # 第一步：从全部数据中划分出测试集
    # 提示：使用 train_test_split，test_ratio = test_size
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # 第二步：从剩余数据中划分出验证集
    # 注意：剩余数据中验证集的比例应该是 val_size / (1 - test_size)
    # 提示：重新计算 val_ratio = val_size / (1 - test_size)
    val_ratio = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_ratio, random_state=random_state
    )
    
    # 打印划分结果统计
    print(f"划分比例: 训练集 {len(y_train)/len(y)*100:.1f}%, "
          f"验证集 {len(y_val)/len(y)*100:.1f}%, "
          f"测试集 {len(y_test)/len(y)*100:.1f}%")
    print(f"训练集大小: {len(y_train)}")
    print(f"验证集大小: {len(y_val)}")
    print(f"测试集大小: {len(y_test)}")
    print()
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def k_fold_cross_validation(X, y, model_factory=LinearRegression, k=5, random_state=42):
    """
    K 折交叉验证
    
    Args:
        X: 特征矩阵
        y: 目标变量
        model_factory: 模型工厂函数，用于创建模型实例
        k: 折数
        random_state: 随机种子
    
    Returns:
        dict: 包含每折指标和统计量的字典
              {'fold_scores': [(mse, r2), ...], 
               'mean_mse': float, 'std_mse': float,
               'mean_r2': float, 'std_r2': float}
    """
    print("=" * 60)
    print(f"Task 3: K 折交叉验证 (K={k})")
    print("=" * 60)
    
    # TODO: 实现 K 折交叉验证逻辑
    # 1. 创建 KFold 对象
    kfold = KFold(n_splits=k, shuffle=True, random_state=random_state)
    
    # 2. 用于存储每折的结果
    fold_scores = []
    mse_scores = []
    r2_scores = []
    
    # 3. 遍历每一折
    for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(X)):
        # 划分训练集和验证集
        X_train_fold = X[train_idx]
        X_val_fold = X[val_idx]
        y_train_fold = y[train_idx]
        y_val_fold = y[val_idx]
        
        # 创建模型并训练
        model = model_factory()
        model.fit(X_train_fold, y_train_fold)
        
        # 预测
        y_pred_fold = model.predict(X_val_fold)
        
        # 计算指标
        mse = mean_squared_error(y_val_fold, y_pred_fold)
        r2 = r2_score(y_val_fold, y_pred_fold)
        
        fold_scores.append((mse, r2))
        mse_scores.append(mse)
        r2_scores.append(r2)
        
        print(f"  Fold {fold_idx + 1}: MSE = {mse:.4f}, R² = {r2:.4f}")
    
    # 计算均值和标准差
    mean_mse = np.mean(mse_scores)
    std_mse = np.std(mse_scores)
    mean_r2 = np.mean(r2_scores)
    std_r2 = np.std(r2_scores)
    
    print(f"\n交叉验证统计:")
    print(f"  MSE: {mean_mse:.4f} ± {std_mse:.4f}")
    print(f"  R²:  {mean_r2:.4f} ± {std_r2:.4f}")
    print()
    
    return {
        'fold_scores': fold_scores,
        'mean_mse': mean_mse,
        'std_mse': std_mse,
        'mean_r2': mean_r2,
        'std_r2': std_r2
    }


def evaluate_regression(y_true, y_pred):
    """
    计算回归评估指标
    
    Args:
        y_true: 真实值
        y_pred: 预测值
    
    Returns:
        dict: 包含各项指标的字典 {'mse': float, 'rmse': float, 'mae': float, 'r2': float}
    """
    print("=" * 60)
    print("Task 4: 回归评估指标")
    print("=" * 60)
    
    # TODO: 计算四个评估指标
    # 1. MSE (Mean Squared Error) - 均方误差
    #    公式: MSE = (1/n) * Σ(y_true - y_pred)²
    mse = mean_squared_error(y_true, y_pred)
    
    # 2. RMSE (Root Mean Squared Error) - 均方根误差
    #    公式: RMSE = √MSE
    rmse = np.sqrt(mse)
    
    # 3. MAE (Mean Absolute Error) - 平均绝对误差
    #    公式: MAE = (1/n) * Σ|y_true - y_pred|
    mae = mean_absolute_error(y_true, y_pred)
    
    # 4. R² (R-squared) - 决定系数
    #    公式: R² = 1 - Σ(y_true - y_pred)² / Σ(y_true - y_mean)²
    r2 = r2_score(y_true, y_pred)
    
    print(f"评估结果:")
    print(f"  MSE  (均方误差):   {mse:.4f}")
    print(f"  RMSE (均方根误差): {rmse:.4f}")
    print(f"  MAE  (平均绝对误差): {mae:.4f}")
    print(f"  R²   (决定系数):   {r2:.4f}")
    print()
    
    # 业务解释
    print("指标业务含义:")
    print(f"  - MSE/RMSE: 误差平方的平均值，单位是房价的平方，通常使用 RMSE 更直观")
    print(f"    RMSE = {rmse:.2f} 表示预测房价与实际房价平均相差约 ${rmse*1000:.0f}")
    print(f"  - MAE: 误差绝对值的平均，表示预测偏差的平均程度")
    print(f"    MAE = {mae:.2f} 表示预测房价平均偏离实际约 ${mae*1000:.0f}")
    print(f"  - R²: 模型对目标变量方差的解释程度，取值范围 [-∞, 1]")
    print(f"    R² = {r2:.4f} 表示模型解释了 {r2*100:.2f}% 的房价变异")
    print()
    
    return {'mse': mse, 'rmse': rmse, 'mae': mae, 'r2': r2}


def compare_strategies(X, y, random_state=42):
    """
    对比固定划分与交叉验证两种策略
    
    Args:
        X: 特征矩阵
        y: 目标变量
        random_state: 随机种子
    """
    print("=" * 60)
    print("对比分析: 固定划分 vs 交叉验证")
    print("=" * 60)
    
    # 使用固定划分训练模型
    X_train, X_val, X_test, y_train, y_val, y_test = split_data_holdout(
        X, y, test_size=0.15, val_size=0.15, random_state=random_state
    )
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # 在验证集上评估
    y_val_pred = model.predict(X_val)
    holdout_metrics = evaluate_regression(y_val, y_val_pred)
    
    # 使用交叉验证
    cv_results = k_fold_cross_validation(X, y, model_factory=LinearRegression, k=5, random_state=random_state)
    
    # 对比结果
    print("=" * 60)
    print("两种策略对比")
    print("=" * 60)
    print(f"{'指标':<12} {'固定划分(验证集)':<20} {'5折交叉验证(均值±标准差)':<25}")
    print("-" * 60)
    print(f"{'MSE':<12} {holdout_metrics['mse']:<20.4f} {cv_results['mean_mse']:.4f} ± {cv_results['std_mse']:.4f}")
    print(f"{'RMSE':<12} {holdout_metrics['rmse']:<20.4f} {np.sqrt(cv_results['mean_mse']):.4f}")
    print(f"{'MAE':<12} {holdout_metrics['mae']:<20.4f} {'N/A':<25}")
    print(f"{'R²':<12} {holdout_metrics['r2']:<20.4f} {cv_results['mean_r2']:.4f} ± {cv_results['std_r2']:.4f}")
    print()
    
    # 最终在测试集上的评估
    print("=" * 60)
    print("最终模型评估: 测试集")
    print("=" * 60)
    y_test_pred = model.predict(X_test)
    test_metrics = evaluate_regression(y_test, y_test_pred)


def main():
    """
    主函数：运行完整的房价预测数据划分与评估流程
    """
    print("\n" + "=" * 60)
    print("房价预测: 数据划分与模型评估实战")
    print("机器学习基础：从理论到实战 - 第 2 课")
    print("=" * 60 + "\n")
    
    # 1. 加载数据
    X, y, feature_names = load_boston_data()
    
    # 2. 固定划分与交叉验证对比
    compare_strategies(X, y, random_state=42)
    
    print("=" * 60)
    print("项目完成!")
    print("=" * 60)
    print("\n总结:")
    print("1. 固定划分 (Hold-out): 简单快速，适合大数据集，但评估结果可能不稳定")
    print("2. 交叉验证 (Cross-validation): 评估更稳定，充分利用数据，但计算成本较高")
    print("3. 选择策略时需要根据数据量和计算资源权衡")


if __name__ == '__main__':
    main()