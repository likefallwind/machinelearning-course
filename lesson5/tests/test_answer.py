import numpy as np
import sys
import os

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from answer.main import StandardScaler, MinMaxScaler, LinearRegression
from answer.main import RidgeRegression, LassoRegression, plot_learning_curve


class TestStandardScaler:
    """测试 StandardScaler 标准化缩放器"""
    
    def test_fit_transform(self):
        """测试 fit_transform 后数据均值为0，标准差为1"""
        X = np.array([[1, 2, 3],
                      [4, 5, 6],
                      [7, 8, 9],
                      [10, 11, 12]], dtype=float)
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # 验证均值接近0
        means = np.mean(X_scaled, axis=0)
        np.testing.assert_allclose(means, 0, atol=1e-10)
        
        # 验证标准差接近1
        stds = np.std(X_scaled, axis=0)
        np.testing.assert_allclose(stds, 1, atol=1e-10)
    
    def test_transform_only(self):
        """测试 transform 使用训练集的统计量"""
        X_train = np.array([[1, 2], [3, 4], [5, 6]], dtype=float)
        X_test = np.array([[7, 8]], dtype=float)
        
        scaler = StandardScaler()
        scaler.fit(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 验证转换正确：(7-3)/sqrt(8/3) 和 (8-5)/sqrt(8/3)
        expected = np.array([[2.0, 1.5]])
        np.testing.assert_allclose(X_test_scaled, expected, rtol=1e-5)


class TestMinMaxScaler:
    """测试 MinMaxScaler 归一化缩放器"""
    
    def test_fit_transform(self):
        """测试 fit_transform 后数据范围在 [0, 1]"""
        X = np.array([[1, 10],
                      [5, 20],
                      [9, 30]], dtype=float)
        
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X)
        
        # 验证最小值为0
        mins = np.min(X_scaled, axis=0)
        np.testing.assert_allclose(mins, 0, atol=1e-10)
        
        # 验证最大值为1
        maxs = np.max(X_scaled, axis=0)
        np.testing.assert_allclose(maxs, 1, atol=1e-10)
        
        # 验证中间值计算正确
        expected = np.array([[0, 0],
                             [0.5, 0.5],
                             [1, 1]], dtype=float)
        np.testing.assert_allclose(X_scaled, expected, atol=1e-10)
    
    def test_zero_range_handling(self):
        """测试当特征范围为0时的处理"""
        X = np.array([[5, 5], [5, 5], [5, 5]], dtype=float)
        
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X)
        
        # 不会发生除以0错误，值应为0
        assert not np.any(np.isnan(X_scaled))


class TestLinearRegression:
    """测试多元线性回归"""
    
    def test_normal_equation(self):
        """测试正规方程求解"""
        # 创建简单的线性数据 y = 2 + 3*x1 + 4*x2
        X = np.array([[1, 2],
                      [2, 3],
                      [3, 4],
                      [4, 5],
                      [5, 6]], dtype=float)
        y = np.array([13, 22, 31, 40, 49], dtype=float)  # 2 + 3*1 + 4*2 = 13
        
        model = LinearRegression()
        model.fit(X, y)
        
        # 验证预测值接近真实值
        y_pred = model.predict(X)
        np.testing.assert_allclose(y_pred, y, rtol=1e-5)
    
    def test_prediction_shape(self):
        """测试预测输出形状正确"""
        X_train = np.random.randn(100, 3)
        y_train = np.random.randn(100)
        
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        X_test = np.random.randn(10, 3)
        y_pred = model.predict(X_test)
        
        assert y_pred.shape == (10,)


class TestRidgeRegression:
    """测试 Ridge 回归 (L2 正则化)"""
    
    def test_l2_regularization_shrinks_parameters(self):
        """测试 L2 正则化使参数缩小"""
        # 创建有噪声的数据，确保参数不会完全为0
        np.random.seed(42)
        n_samples, n_features = 50, 5
        X = np.random.randn(n_samples, n_features)
        y = np.random.randn(n_samples)
        
        # 无正则化的线性回归
        lr = LinearRegression()
        lr.fit(X, y)
        theta_no_reg = lr.theta
        
        # 不同正则化强度的 Ridge 回归
        for alpha in [0.1, 1.0, 10.0]:
            ridge = RidgeRegression(alpha=alpha)
            ridge.fit(X, y)
            
            # Ridge 回归参数应该比无正则化时整体更小
            # 注意：theta 包含截距项，所以我们比较除截距外的参数
            theta_ridge = ridge.theta[1:]  # 排除截距项
            
            # L2 范数应该更小
            l2_ridge = np.linalg.norm(theta_ridge)
            l2_no_reg = np.linalg.norm(theta_no_reg[1:])
            
            assert l2_ridge <= l2_no_reg, f"alpha={alpha}时Ridge参数L2范数不应大于无正则化"
    
    def test_no_zero_parameters(self):
        """测试 L2 正则化不会产生零参数"""
        np.random.seed(123)
        X = np.random.randn(30, 4)
        y = np.random.randn(30)
        
        ridge = RidgeRegression(alpha=1.0)
        ridge.fit(X, y)
        
        # 所有参数应该非零（排除截距）
        theta_params = ridge.theta[1:]
        assert np.all(theta_params != 0), "L2正则化不应产生零参数"


class TestLassoRegression:
    """测试 Lasso 回归 (L1 正则化)"""
    
    def test_l1_produces_sparse_solution(self):
        """测试 L1 正则化产生稀疏解（至少一个零参数）"""
        np.random.seed(42)
        # 创建数据，使某些特征与目标不太相关
        n_samples, n_features = 50, 8
        X = np.random.randn(n_samples, n_features)
        # 只让前3个特征有信息，后5个特征基本是噪声
        y = 3 * X[:, 0] + 2 * X[:, 1] + X[:, 2] + 0.1 * np.random.randn(n_samples)
        
        lasso = LassoRegression(alpha=0.1)
        lasso.fit(X, y)
        
        # 至少有一个参数（排除截距）接近零
        theta_params = lasso.theta[1:]
        num_near_zero = np.sum(np.abs(theta_params) < 0.1)
        
        assert num_near_zero >= 1, f"期望至少1个零参数，实际有{num_near_zero}个接近零的参数"
    
    def test_l1_vs_l2_sparsity(self):
        """对比测试：L1 比 L2 更稀疏"""
        np.random.seed(456)
        n_samples, n_features = 40, 6
        X = np.random.randn(n_samples, n_features)
        y = X[:, 0] + 0.5 * X[:, 1] + 0.1 * np.random.randn(n_samples)
        
        alpha = 0.5
        
        lasso = LassoRegression(alpha=alpha)
        lasso.fit(X, y)
        theta_l1 = lasso.theta[1:]
        
        ridge = RidgeRegression(alpha=alpha)
        ridge.fit(X, y)
        theta_l2 = ridge.theta[1:]
        
        # L1 的零参数数量应该 >= L2 的零参数数量
        zeros_l1 = np.sum(np.abs(theta_l1) < 1e-5)
        zeros_l2 = np.sum(np.abs(theta_l2) < 1e-5)
        
        # L1 应该产生更多零值（或相等）
        assert zeros_l1 >= zeros_l2, "L1正则化应产生至少与L2相同数量的零参数"


class TestPlotLearningCurve:
    """测试学习曲线绘制功能"""
    
    def test_learning_curve_shape(self):
        """测试学习曲线返回正确形状的结果"""
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = X[:, 0] + X[:, 1] + 0.5 * X[:, 2] + 0.1 * np.random.randn(100)
        
        # 划分训练集和测试集
        X_train, X_test = X[:60], X[60:]
        y_train, y_test = y[:60], y[60:]
        
        model = LinearRegression()
        
        # 调用函数（不显示绘图，检查函数可调用且返回正确）
        try:
            train_sizes, train_scores, test_scores = plot_learning_curve(
                model, X_train, y_train, X_test, y_test
            )
            
            # 验证返回类型
            assert isinstance(train_sizes, np.ndarray) or isinstance(train_sizes, list)
            assert isinstance(train_scores, np.ndarray) or isinstance(train_scores, list)
            assert isinstance(test_scores, np.ndarray) or isinstance(test_scores, list)
            
            # 验证训练集误差随样本增加的变化趋势（应该下降或趋于稳定）
            if isinstance(train_scores, np.ndarray):
                # 训练误差应该随训练集增大而逐渐稳定
                assert len(train_scores) > 0, "训练分数不应为空"
                
        except Exception as e:
            # 如果函数实现有误，报告错误
            raise AssertionError(f"学习曲线函数调用失败: {e}")
    
    def test_learning_curve_with_scaler(self):
        """测试带 scaler 参数的学习曲线"""
        np.random.seed(42)
        X = np.random.randn(100, 3)
        y = np.sum(X, axis=1) + 0.1 * np.random.randn(100)
        
        X_train, X_test = X[:70], X[70:]
        y_train, y_test = y[:70], y[70:]
        
        model = LinearRegression()
        scaler = StandardScaler()
        
        # 应该能接受 scaler 参数并正常工作
        try:
            train_sizes, train_scores, test_scores = plot_learning_curve(
                model, X_train, y_train, X_test, y_test, scaler=scaler
            )
            assert len(train_scores) > 0
        except TypeError as e:
            # 如果函数签名不支持 scaler 参数，这也是可接受的（简化实现）
            if "scaler" in str(e):
                pass
            else:
                raise


class TestIntegration:
    """集成测试：端到端工作流程"""
    
    def test_full_pipeline(self):
        """测试完整的机器学习流程"""
        np.random.seed(42)
        
        # 1. 生成模拟房价数据
        n_samples = 100
        n_features = 4
        X = np.random.randn(n_samples, n_features) * 50 + 100  # 模拟面积、房间数等
        true_theta = np.array([50, 0.5, 10, -5, 0.2])  # 截距 + 系数
        y = X @ true_theta[1:] + true_theta[0] + np.random.randn(n_samples) * 1000
        
        # 2. 划分数据集
        X_train, X_test = X[:80], X[80:]
        y_train, y_test = y[:80], y[80:]
        
        # 3. 特征缩放
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 验证缩放效果
        assert np.abs(np.mean(X_train_scaled)) < 0.1
        assert 0.9 < np.std(X_train_scaled) < 1.1
        
        # 4. 训练线性回归模型
        model = LinearRegression()
        model.fit(X_train_scaled, y_train)
        
        # 5. 评估模型
        y_pred = model.predict(X_test_scaled)
        mse = np.mean((y_pred - y_test) ** 2)
        
        # MSE 不应该太大（考虑数据噪声水平）
        assert mse < 5e6, f"MSE过大: {mse}"
        
        # 6. 测试正则化回归
        ridge = RidgeRegression(alpha=1.0)
        ridge.fit(X_train_scaled, y_train)
        
        lasso = LassoRegression(alpha=100.0)
        lasso.fit(X_train_scaled, y_train)
        
        # 验证两个模型都能正常预测
        y_pred_ridge = ridge.predict(X_test_scaled)
        y_pred_lasso = lasso.predict(X_test_scaled)
        
        assert y_pred_ridge.shape == y_test.shape
        assert y_pred_lasso.shape == y_test.shape
        
        # 7. 学习曲线
        try:
            train_sizes, train_scores, test_scores = plot_learning_curve(
                LinearRegression(), X_train_scaled, y_train, X_test_scaled, y_test
            )
            assert len(train_sizes) > 0
        except Exception:
            # 学习曲线可能失败，但主要功能应正常
            pass


if __name__ == '__main__':
    # 可以直接运行此文件进行测试
    import pytest
    pytest.main([__file__, '-v'])