# -*- coding: utf-8 -*-
"""
测试文件：验证 answer/main.py 中的参考实现

测试内容：
1. 数据加载功能
2. 固定划分函数
3. K 折交叉验证函数
4. 回归评估指标计算
"""

import pytest
import numpy as np
import sys
import os

# 将项目根目录添加到 Python 路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'answer'))

from main import (
    load_boston_data,
    split_data_holdout,
    k_fold_cross_validation,
    evaluate_regression
)


class TestLoadBostonData:
    """测试数据加载功能"""
    
    def test_load_data_returns_correct_types(self):
        """测试返回正确的类型"""
        X, y, feature_names = load_boston_data()
        
        assert isinstance(X, np.ndarray), "X 应该是 numpy 数组"
        assert isinstance(y, np.ndarray), "y 应该是 numpy 数组"
        assert isinstance(feature_names, list), "feature_names 应该是列表"
    
    def test_load_data_shape(self):
        """测试数据形状正确"""
        X, y, feature_names = load_boston_data()
        
        # 波士顿房价数据集应该有 506 个样本
        assert len(y) == 506, f"期望 506 个样本，实际 {len(y)} 个"
        
        # 特征数量应该是 13
        assert X.shape[1] == 13, f"期望 13 个特征，实际 {X.shape[1]} 个"
        
        # 特征名称数量应该与特征数匹配
        assert len(feature_names) == 13, f"期望 13 个特征名，实际 {len(feature_names)} 个"
    
    def test_target_variable_valid(self):
        """测试目标变量有效"""
        X, y, feature_names = load_boston_data()
        
        # 目标变量不应包含 NaN
        assert not np.any(np.isnan(y)), "目标变量包含 NaN 值"
        
        # 目标变量应该全为正数
        assert np.all(y > 0), "目标变量应全为正数"


class TestSplitDataHoldout:
    """测试固定划分函数"""
    
    def test_split_returns_correct_number_of_arrays(self):
        """测试返回正确数量的数组"""
        X, y, _ = load_boston_data()
        
        result = split_data_holdout(X, y, test_size=0.15, val_size=0.15, random_state=42)
        
        assert len(result) == 6, f"期望返回 6 个数组，实际返回 {len(result)} 个"
    
    def test_split_ratios(self):
        """测试划分比例正确"""
        X, y, _ = load_boston_data()
        
        X_train, X_val, X_test, y_train, y_val, y_test = split_data_holdout(
            X, y, test_size=0.15, val_size=0.15, random_state=42
        )
        
        total_samples = len(y)
        train_ratio = len(y_train) / total_samples
        val_ratio = len(y_val) / total_samples
        test_ratio = len(y_test) / total_samples
        
        # 允许 5% 的误差
        assert abs(train_ratio - 0.70) < 0.05, f"训练集比例 {train_ratio:.2f} 不接近 0.70"
        assert abs(val_ratio - 0.15) < 0.05, f"验证集比例 {val_ratio:.2f} 不接近 0.15"
        assert abs(test_ratio - 0.15) < 0.05, f"测试集比例 {test_ratio:.2f} 不接近 0.15"
    
    def test_split_reproducibility(self):
        """测试划分结果可复现"""
        X, y, _ = load_boston_data()
        
        result1 = split_data_holdout(X, y, test_size=0.15, val_size=0.15, random_state=42)
        result2 = split_data_holdout(X, y, test_size=0.15, val_size=0.15, random_state=42)
        
        for arr1, arr2 in zip(result1, result2):
            assert np.allclose(arr1, arr2), "相同 random_state 应产生相同划分"
    
    def test_split_data_no_overlap(self):
        """测试划分后的数据没有重叠"""
        X, y, _ = load_boston_data()
        
        X_train, X_val, X_test, y_train, y_val, y_test = split_data_holdout(
            X, y, test_size=0.15, val_size=0.15, random_state=42
        )
        
        # 检查 X_train 与 X_val, X_test 没有重叠
        assert len(np.intersect1d(np.arange(len(X)), np.arange(len(X_val)))) == 0, \
            "验证集与训练集索引重叠"
        assert len(np.intersect1d(np.arange(len(X)), np.arange(len(X_test)))) == 0, \
            "测试集与训练集索引重叠"


class TestKFoldCrossValidation:
    """测试 K 折交叉验证函数"""
    
    def test_kfold_returns_dict(self):
        """测试返回字典类型"""
        X, y, _ = load_boston_data()
        
        result = k_fold_cross_validation(X, y, k=5, random_state=42)
        
        assert isinstance(result, dict), "结果应该是字典类型"
    
    def test_kfold_contains_required_keys(self):
        """测试字典包含必需的键"""
        X, y, _ = load_boston_data()
        
        result = k_fold_cross_validation(X, y, k=5, random_state=42)
        
        required_keys = ['fold_scores', 'mean_mse', 'std_mse', 'mean_r2', 'std_r2']
        for key in required_keys:
            assert key in result, f"结果字典缺少键 '{key}'"
    
    def test_kfold_fold_count(self):
        """测试折数正确"""
        X, y, _ = load_boston_data()
        
        k = 5
        result = k_fold_cross_validation(X, y, k=k, random_state=42)
        
        assert len(result['fold_scores']) == k, \
            f"期望 {k} 折，实际 {len(result['fold_scores'])} 折"
    
    def test_kfold_mse_positive(self):
        """测试 MSE 为正数"""
        X, y, _ = load_boston_data()
        
        result = k_fold_cross_validation(X, y, k=5, random_state=42)
        
        assert result['mean_mse'] > 0, "MSE 应该为正数"
        for mse, r2 in result['fold_scores']:
            assert mse >= 0, "每折的 MSE 应该非负"
    
    def test_kfold_r2_range(self):
        """测试 R² 在合理范围内"""
        X, y, _ = load_boston_data()
        
        result = k_fold_cross_validation(X, y, k=5, random_state=42)
        
        assert result['mean_r2'] <= 1, "R² 不应超过 1"
        for mse, r2 in result['fold_scores']:
            assert r2 <= 1, "每折的 R² 不应超过 1"
    
    def test_kfold_std_reasonable(self):
        """测试标准差合理"""
        X, y, _ = load_boston_data()
        
        result = k_fold_cross_validation(X, y, k=5, random_state=42)
        
        # 标准差应该是非负的
        assert result['std_mse'] >= 0, "MSE 的标准差应为非负"
        assert result['std_r2'] >= 0, "R² 的标准差应为非负"
        
        # 标准差不应大于均值（对于 MSE）
        assert result['std_mse'] <= result['mean_mse'], \
            "MSE 的标准差不应大于均值"


class TestEvaluateRegression:
    """测试回归评估指标计算"""
    
    def test_evaluate_returns_dict(self):
        """测试返回字典类型"""
        y_true = np.array([3.0, -0.5, 2.0, 7.0])
        y_pred = np.array([2.5, 0.0, 2.0, 8.0])
        
        result = evaluate_regression(y_true, y_pred)
        
        assert isinstance(result, dict), "结果应该是字典类型"
    
    def test_evaluate_contains_required_keys(self):
        """测试字典包含所有指标"""
        y_true = np.array([3.0, -0.5, 2.0, 7.0])
        y_pred = np.array([2.5, 0.0, 2.0, 8.0])
        
        result = evaluate_regression(y_true, y_pred)
        
        required_keys = ['mse', 'rmse', 'mae', 'r2']
        for key in required_keys:
            assert key in result, f"结果字典缺少键 '{key}'"
    
    def test_mse_calculation(self):
        """测试 MSE 计算正确"""
        y_true = np.array([2.0, 4.0, 6.0])
        y_pred = np.array([1.0, 5.0, 5.0])
        
        result = evaluate_regression(y_true, y_pred)
        
        # MSE = [(2-1)² + (4-5)² + (6-5)²] / 3 = [1 + 1 + 1] / 3 = 1
        expected_mse = 1.0
        assert abs(result['mse'] - expected_mse) < 1e-6, \
            f"MSE 计算错误: 期望 {expected_mse}, 实际 {result['mse']}"
    
    def test_rmse_calculation(self):
        """测试 RMSE 计算正确"""
        y_true = np.array([2.0, 4.0, 6.0])
        y_pred = np.array([1.0, 5.0, 5.0])
        
        result = evaluate_regression(y_true, y_pred)
        
        # RMSE = sqrt(1.0) = 1.0
        expected_rmse = 1.0
        assert abs(result['rmse'] - expected_rmse) < 1e-6, \
            f"RMSE 计算错误: 期望 {expected_rmse}, 实际 {result['rmse']}"
    
    def test_mae_calculation(self):
        """测试 MAE 计算正确"""
        y_true = np.array([2.0, 4.0, 6.0])
        y_pred = np.array([1.0, 5.0, 5.0])
        
        result = evaluate_regression(y_true, y_pred)
        
        # MAE = (|2-1| + |4-5| + |6-5|) / 3 = (1 + 1 + 1) / 3 = 1
        expected_mae = 1.0
        assert abs(result['mae'] - expected_mae) < 1e-6, \
            f"MAE 计算错误: 期望 {expected_mae}, 实际 {result['mae']}"
    
    def test_r2_perfect_prediction(self):
        """测试完美预测时 R² = 1"""
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        
        result = evaluate_regression(y_true, y_pred)
        
        assert abs(result['r2'] - 1.0) < 1e-6, \
            f"完美预测时 R² 应为 1，实际 {result['r2']}"
    
    def test_r2_worst_prediction(self):
        """测试最差预测时 R² = 0（预测为均值）"""
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([3.0, 3.0, 3.0, 3.0, 3.0])  # 预测为均值
        
        result = evaluate_regression(y_true, y_pred)
        
        assert abs(result['r2'] - 0.0) < 1e-6, \
            f"预测为均值时 R² 应为 0，实际 {result['r2']}"
    
    def test_rmse_is_sqrt_of_mse(self):
        """测试 RMSE 是 MSE 的平方根"""
        np.random.seed(42)
        y_true = np.random.randn(100)
        y_pred = y_true + np.random.randn(100) * 0.5
        
        result = evaluate_regression(y_true, y_pred)
        
        expected_rmse = np.sqrt(result['mse'])
        assert abs(result['rmse'] - expected_rmse) < 1e-6, \
            "RMSE 应该是 MSE 的平方根"


class TestIntegration:
    """集成测试：测试完整流程"""
    
    def test_full_pipeline(self):
        """测试完整的数据处理流程"""
        # 1. 加载数据
        X, y, feature_names = load_boston_data()
        
        # 2. 固定划分
        X_train, X_val, X_test, y_train, y_val, y_test = split_data_holdout(
            X, y, test_size=0.15, val_size=0.15, random_state=42
        )
        
        # 3. K 折交叉验证
        cv_result = k_fold_cross_validation(X, y, k=5, random_state=42)
        
        # 4. 评估指标
        y_val_pred = np.mean(y_train) * np.ones_like(y_val)  # 简单基准预测
        metrics = evaluate_regression(y_val, y_val_pred)
        
        # 验证基本属性
        assert len(cv_result['fold_scores']) == 5
        assert 'mse' in metrics
        assert 'rmse' in metrics
        assert 'mae' in metrics
        assert 'r2' in metrics


if __name__ == '__main__':
    pytest.main([__file__, '-v'])