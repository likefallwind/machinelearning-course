"""
逻辑回归从零实现 - 测试文件
测试 answer 模块中的参考实现是否正确
"""

import numpy as np
import pytest
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from answer.main import (
    sigmoid,
    binary_cross_entropy,
    LogisticRegression,
    visualize_decision_boundary
)


class TestSigmoid:
    """测试 Sigmoid 函数"""
    
    def test_sigmoid_zero(self):
        """测试 sigmoid(0) 应该接近 0.5"""
        result = sigmoid(0)
        assert abs(result - 0.5) < 1e-6, f"Expected 0.5, got {result}"
    
    def test_sigmoid_positive_large(self):
        """测试 sigmoid(10) 应该接近 1"""
        result = sigmoid(10)
        assert result > 0.9999, f"Expected close to 1, got {result}"
    
    def test_sigmoid_negative_large(self):
        """测试 sigmoid(-10) 应该接近 0"""
        result = sigmoid(-10)
        assert result < 0.0001, f"Expected close to 0, got {result}"
    
    def test_sigmoid_array(self):
        """测试 Sigmoid 函数能够处理数组输入"""
        z = np.array([-2, 0, 2])
        result = sigmoid(z)
        assert result.shape == (3,), "Output shape mismatch"
        assert 0 < result[1] < 1, "Middle value should be between 0 and 1"
        assert result[2] > result[1] > result[0], "Should be monotonically increasing"
    
    def test_sigmoid_boundaries(self):
        """测试 Sigmoid 函数输出在 (0, 1) 范围内"""
        z_test = np.array([-100, 100, 0, 1, -1])
        result = sigmoid(z_test)
        assert np.all(result > 0), "All outputs should be > 0"
        assert np.all(result < 1), "All outputs should be < 1"


class TestBinaryCrossEntropy:
    """测试二元交叉熵损失函数"""
    
    def test_bce_perfect_prediction(self):
        """测试完美预测时损失应该为 0"""
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0.001, 0.999, 0.001, 0.999])  # 接近真实值
        loss = binary_cross_entropy(y_true, y_pred)
        assert loss < 0.01, f"Expected loss close to 0, got {loss}"
    
    def test_bce_uniform_prediction(self):
        """测试所有预测为 0.5 时的损失"""
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0.5, 0.5, 0.5, 0.5])
        loss = binary_cross_entropy(y_true, y_pred)
        expected = -np.mean([np.log(0.5), np.log(0.5), np.log(0.5), np.log(0.5)])
        assert abs(loss - expected) < 1e-6, f"Expected {expected}, got {loss}"
    
    def test_bce_array_input(self):
        """测试函数能处理数组输入"""
        y_true = np.array([0, 1, 0, 1, 1, 0])
        y_pred = np.array([0.1, 0.9, 0.2, 0.8, 0.7, 0.3])
        loss = binary_cross_entropy(y_true, y_pred)
        assert isinstance(loss, (float, np.floating)), "Loss should be a scalar"
        assert loss >= 0, "Loss should be non-negative"


class TestLogisticRegression:
    """测试逻辑回归模型类"""
    
    def test_init(self):
        """测试模型初始化"""
        model = LogisticRegression()
        assert model.weights is None, "Weights should be None before training"
        assert model.bias is None, "Bias should be None before training"
    
    def test_fit_basic(self):
        """测试模型基本训练功能"""
        # 创建简单的线性可分数据
        X = np.array([[1, 2], [2, 1], [3, 4], [4, 3], [5, 6], [6, 5]])
        y = np.array([0, 0, 0, 1, 1, 1])
        
        model = LogisticRegression()
        model.fit(X, y, lr=0.1, epochs=1000)
        
        # 检查参数已初始化
        assert model.weights is not None, "Weights should be initialized after training"
        assert model.bias is not None, "Bias should be initialized after training"
        assert len(model.weights) == 2, "Weights length should match feature count"
    
    def test_predict_proba(self):
        """测试概率预测功能"""
        X = np.array([[1, 2], [2, 1], [3, 4], [4, 3]])
        y = np.array([0, 0, 1, 1])
        
        model = LogisticRegression()
        model.fit(X, y, lr=0.1, epochs=500)
        
        proba = model.predict_proba(X)
        assert proba.shape == (4,), "Output shape should match input samples"
        assert np.all(proba >= 0) and np.all(proba <= 1), "Probabilities should be in [0, 1]"
    
    def test_predict_class(self):
        """测试类别预测功能"""
        X = np.array([[1, 2], [2, 1], [3, 4], [4, 3]])
        y = np.array([0, 0, 1, 1])
        
        model = LogisticRegression()
        model.fit(X, y, lr=0.1, epochs=500)
        
        predictions = model.predict(X)
        assert predictions.shape == (4,), "Output shape should match input samples"
        assert np.all(np.isin(predictions, [0, 1])), "Predictions should be 0 or 1"
    
    def test_get_params(self):
        """测试获取模型参数功能"""
        model = LogisticRegression()
        X = np.array([[1, 2], [2, 1], [3, 4], [4, 3]])
        y = np.array([0, 0, 1, 1])
        
        model.fit(X, y, lr=0.1, epochs=500)
        params = model.get_params()
        
        assert 'weights' in params, "Params should contain 'weights'"
        assert 'bias' in params, "Params should contain 'bias'"
        assert params['weights'] is not None, "Weights should not be None"
        assert params['bias'] is not None, "Bias should not be None"


class TestIntegration:
    """集成测试：完整的训练流程"""
    
    def test_training_converges(self):
        """测试训练过程损失下降"""
        np.random.seed(42)
        
        # 生成两个类别的数据
        mean_class0 = np.array([1, 1])
        cov_class0 = np.array([[0.5, 0], [0, 0.5]])
        X_class0 = np.random.multivariate_normal(mean_class0, cov_class0, 20)
        y_class0 = np.zeros(20)
        
        mean_class1 = np.array([4, 4])
        cov_class1 = np.array([[0.5, 0], [0, 0.5]])
        X_class1 = np.random.multivariate_normal(mean_class1, cov_class1, 20)
        y_class1 = np.ones(20)
        
        X = np.vstack([X_class0, X_class1])
        y = np.hstack([y_class0, y_class1])
        
        model = LogisticRegression()
        
        # 训练并收集损失
        losses = []
        for i in range(100):
            model.fit(X, y, lr=0.1, epochs=1)
            proba = model.predict_proba(X)
            loss = binary_cross_entropy(y, proba)
            losses.append(loss)
        
        # 检查损失是否下降
        initial_loss = losses[0]
        final_loss = losses[-1]
        assert final_loss < initial_loss, "Loss should decrease during training"
    
    def test_accuracy_threshold(self):
        """测试训练后模型准确率达到要求（>80%）"""
        np.random.seed(42)
        
        # 生成数据
        mean_class0 = np.array([1, 1])
        cov_class0 = np.array([[0.5, 0], [0, 0.5]])
        X_class0 = np.random.multivariate_normal(mean_class0, cov_class0, 30)
        y_class0 = np.zeros(30)
        
        mean_class1 = np.array([4, 4])
        cov_class1 = np.array([[0.5, 0], [0, 0.5]])
        X_class1 = np.random.multivariate_normal(mean_class1, cov_class1, 30)
        y_class1 = np.ones(30)
        
        X = np.vstack([X_class0, X_class1])
        y = np.hstack([y_class0, y_class1])
        
        # 训练模型
        model = LogisticRegression()
        model.fit(X, y, lr=0.1, epochs=1000)
        
        # 计算准确率
        predictions = model.predict(X)
        accuracy = np.mean(predictions == y)
        
        assert accuracy > 0.80, f"Expected accuracy > 80%, got {accuracy * 100:.2f}%"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])