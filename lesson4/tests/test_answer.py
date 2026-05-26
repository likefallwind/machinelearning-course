"""
线性回归项目测试文件
验证 answer/main.py 中的参考实现是否正确

运行方式: pytest tests/test_answer.py -v
"""

import pytest
import numpy as np
import sys
import os

# 将项目根目录添加到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# 导入参考实现
from answer.main import hypothesis, mse_loss, normal_equation, gradient_descent


class TestHypothesis:
    """测试假设函数"""
    
    def test_basic_prediction(self):
        """测试基本预测功能"""
        X = np.array([[1, 2], [1, 3], [1, 4]])
        theta = np.array([1.0, 2.0])
        y_pred = hypothesis(X, theta)
        expected = np.array([5.0, 7.0, 9.0])
        np.testing.assert_array_almost_equal(y_pred, expected)
    
    def test_with_bias_column(self):
        """测试包含偏置列的特征矩阵"""
        X = np.array([[1, 2, 3], [1, 4, 5]])
        theta = np.array([1.0, 2.0, 3.0])
        y_pred = hypothesis(X, theta)
        expected = np.array([14.0, 26.0])
        np.testing.assert_array_almost_equal(y_pred, expected)
    
    def test_output_shape(self):
        """测试输出形状正确性"""
        m = 50
        n = 3
        X = np.random.randn(m, n)
        theta = np.random.randn(n)
        y_pred = hypothesis(X, theta)
        assert y_pred.shape == (m,), f"期望形状 ({m},), 得到 {y_pred.shape}"


class TestMseLoss:
    """测试均方误差损失函数"""
    
    def test_perfect_prediction(self):
        """测试完美预测情况"""
        X = np.array([[1, 2], [1, 3]])
        y = np.array([5.0, 7.0])
        theta = np.array([1.0, 2.0])
        loss = mse_loss(X, y, theta)
        assert loss == 0.0, f"完美预测损失应为0，得到 {loss}"
    
    def test_loss_value(self):
        """测试损失计算值"""
        X = np.array([[1, 1], [1, 2], [1, 3]])
        y = np.array([3.0, 5.0, 7.0])
        theta = np.array([1.0, 2.0])
        loss = mse_loss(X, y, theta)
        # 预测值为 [3, 5, 7]，与真实值完全一致
        assert loss == 0.0
    
    def test_nonzero_loss(self):
        """测试非零损失情况"""
        X = np.array([[1, 2], [1, 3]])
        y = np.array([5.0, 7.0])
        theta = np.array([0.0, 1.0])  # 错误预测
        loss = mse_loss(X, y, theta)
        # 预测值为 [2, 3]，误差为 [3, 4]
        # MSE = (1/4) * (9 + 16) = 6.25
        assert abs(loss - 6.25) < 1e-6, f"期望损失6.25，得到 {loss}"
    
    def test_loss_is_scalar(self):
        """测试损失是标量"""
        X = np.random.randn(100, 5)
        y = np.random.randn(100)
        theta = np.random.randn(5)
        loss = mse_loss(X, y, theta)
        assert np.isscalar(loss) or loss.ndim == 0, f"损失应为标量，得到形状 {loss.shape if hasattr(loss, 'shape') else type(loss)}"


class TestNormalEquation:
    """测试正规方程求解"""
    
    def test_simple_case(self):
        """测试简单情况"""
        X = np.array([[1, 1], [1, 2], [1, 3]])
        y = np.array([3.0, 5.0, 7.0])
        theta = normal_equation(X, y)
        # 真实参数为 w=2, b=1
        np.testing.assert_array_almost_equal(theta, [1.0, 2.0], decimal=5)
    
    def test_random_data(self):
        """测试随机数据"""
        np.random.seed(42)
        m, n = 50, 3
        X = np.random.randn(m, n)
        true_theta = np.random.randn(n)
        y = X @ true_theta + np.random.randn(m) * 0.1
        
        theta = normal_equation(X, y)
        
        # 验证参数接近真实值
        np.testing.assert_array_almost_equal(theta, true_theta, decimal=1)
    
    def test_solution_minimizes_loss(self):
        """测试解能使损失最小化"""
        np.random.seed(123)
        X = np.random.randn(100, 5)
        y = np.random.randn(100)
        
        theta = normal_equation(X, y)
        loss = mse_loss(X, y, theta)
        
        # 与随机初始参数比较
        random_theta = np.random.randn(5)
        random_loss = mse_loss(X, y, random_theta)
        
        assert loss < random_loss, "正规方程解的损失应小于随机参数"
    
    def test_output_shape(self):
        """测试输出形状正确性"""
        X = np.random.randn(50, 5)
        y = np.random.randn(50)
        theta = normal_equation(X, y)
        assert theta.shape == (5,), f"期望形状 (5,), 得到 {theta.shape}"


class TestGradientDescent:
    """测试梯度下降算法"""
    
    def test_convergence(self):
        """测试收敛性"""
        np.random.seed(42)
        m = 100
        X = np.random.randn(m, 3)
        y = np.random.randn(m)
        
        theta_init = np.zeros(3)
        theta, loss_history = gradient_descent(X, y, alpha=0.1, max_iter=100)
        
        # 检查损失是否递减
        assert len(loss_history) > 0
        # 初始损失应大于最终损失
        assert loss_history[0] > loss_history[-1], "损失应该递减"
    
    def test_finds_reasonable_solution(self):
        """测试能找到合理解"""
        np.random.seed(42)
        m = 50
        n = 3
        X = np.random.randn(m, n)
        y = np.random.randn(m)
        
        theta, loss_history = gradient_descent(X, y, alpha=0.1, max_iter=500)
        
        loss = mse_loss(X, y, theta)
        
        # 与随机参数比较
        random_theta = np.random.randn(n)
        random_loss = mse_loss(X, y, random_theta)
        
        assert loss < random_loss, "梯度下降解的损失应小于随机参数"
    
    def test_output_format(self):
        """测试输出格式"""
        X = np.random.randn(50, 3)
        y = np.random.randn(50)
        
        theta, loss_history = gradient_descent(X, y)
        
        assert theta.shape == (3,), f"theta形状应为(3,), 得到 {theta.shape}"
        assert isinstance(loss_history, list), "loss_history应为list"
        assert len(loss_history) > 0, "loss_history不应为空"
    
    def test_learning_rate_effect(self):
        """测试学习率对收敛的影响"""
        np.random.seed(42)
        X = np.random.randn(100, 2)
        y = np.random.randn(100)
        
        # 较小的学习率
        theta_small, losses_small = gradient_descent(X, y, alpha=0.01, max_iter=200)
        
        # 较大的学习率
        theta_large, losses_large = gradient_descent(X, y, alpha=0.5, max_iter=200)
        
        # 检查两者都收敛（最终损失较小）
        assert losses_small[-1] < losses_small[0]
        assert losses_large[-1] < losses_large[0]
    
    def test_max_iter_respected(self):
        """测试最大迭代次数限制"""
        X = np.random.randn(50, 3)
        y = np.random.randn(50)
        
        max_iter = 50
        theta, loss_history = gradient_descent(X, y, alpha=0.1, max_iter=max_iter)
        
        # 迭代次数不应超过max_iter（除非提前收敛）
        assert len(loss_history) <= max_iter, f"迭代次数{len(loss_history)}超过最大次数{max_iter}"


class TestIntegration:
    """集成测试：验证完整流程"""
    
    def test_comparison_with_normal_equation(self):
        """测试梯度下降与正规方程结果对比"""
        np.random.seed(42)
        m = 100
        X = np.random.randn(m, 4)
        y = np.random.randn(m)
        
        # 正规方程解
        theta_normal = normal_equation(X, y)
        loss_normal = mse_loss(X, y, theta_normal)
        
        # 梯度下降解
        theta_gd, _ = gradient_descent(X, y, alpha=0.1, max_iter=1000)
        loss_gd = mse_loss(X, y, theta_gd)
        
        # 梯度下降解的损失应该接近正规方程解
        # 由于是凸函数，最终应该接近
        assert loss_gd < loss_normal * 1.1 or loss_gd < loss_normal + 0.1, \
            f"梯度下降损失{loss_gd}远大于正规方程损失{loss_normal}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])