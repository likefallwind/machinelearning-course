"""
线性回归：从假设函数到梯度下降
课程《机器学习基础：从理论到实战》第4课

参考实现：补全所有 TODO 部分
"""

import numpy as np
import matplotlib.pyplot as plt


def hypothesis(X, theta):
    """
    计算线性假设函数 f(X) = X @ theta
    
    参数:
        X: 特征矩阵，shape (m, n) 或 (m, n+1) 如果已包含偏置列
        theta: 参数向量，shape (n+1,) 或 (n,) 包含 w 和 b
    
    返回:
        y_pred: 预测值向量，shape (m,)
    """
    # 使用矩阵乘法一次性计算所有样本的预测值
    return X @ theta


def mse_loss(X, y, theta):
    """
    计算均方误差损失 J(θ) = (1/2m) * ||Xθ - y||^2
    
    参数:
        X: 特征矩阵，shape (m, n)
        y: 真实标签，shape (m,)
        theta: 参数向量，shape (n,)
    
    返回:
        loss: 标量损失值
    """
    m = len(y)
    # 计算预测值与真实值之间的误差
    error = X @ theta - y
    # 使用向量范数计算均方误差，系数 1/2 用于简化梯度计算
    loss = (1 / (2 * m)) * np.sum(error ** 2)
    return loss


def normal_equation(X, y):
    """
    使用正规方程求解线性回归最优参数 θ = (XᵀX)⁻¹Xᵀy
    
    参数:
        X: 特征矩阵，shape (m, n)
        y: 真实标签，shape (m,)
    
    返回:
        theta: 最优参数向量，shape (n,)
    """
    # 使用最小二乘法求解，处理可能奇异的 XᵀX 矩阵
    theta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    return theta


def gradient_descent(X, y, alpha=0.01, max_iter=1000, tol=1e-6):
    """
    使用梯度下降法求解线性回归参数
    
    参数:
        X: 特征矩阵，shape (m, n)
        y: 真实标签，shape (m,)
        alpha: 学习率
        max_iter: 最大迭代次数
        tol: 收敛阈值（损失变化小于此值时停止）
    
    返回:
        theta: 最优参数向量，shape (n,)
        loss_history: 损失历史记录，list
    """
    m, n = X.shape
    theta = np.zeros(n)
    loss_history = []
    
    for i in range(max_iter):
        # 计算当前预测值
        predictions = hypothesis(X, theta)
        
        # 计算当前损失并记录
        loss = mse_loss(X, y, theta)
        loss_history.append(loss)
        
        # 计算梯度 ∇J(θ) = (1/m) * X.T @ (Xθ - y)
        gradient = (1 / m) * (X.T @ (predictions - y))
        
        # 更新参数 θ = θ - alpha * gradient
        theta = theta - alpha * gradient
        
        # 检查收敛条件：损失变化小于阈值
        if i > 0 and abs(loss_history[-1] - loss_history[-2]) < tol:
            break
    
    return theta, loss_history


def plot_learning_curve(loss_history, title="学习曲线"):
    """
    绘制学习曲线
    
    参数:
        loss_history: 损失历史记录
        title: 图表标题
    """
    plt.figure(figsize=(10, 6))
    plt.plot(loss_history)
    plt.xlabel('迭代次数')
    plt.ylabel('损失 (MSE)')
    plt.title(title)
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    print("=" * 60)
    print("线性回归：从假设函数到梯度下降")
    print("=" * 60)
    
    # 生成示例数据
    print("\n[1] 生成示例数据...")
    np.random.seed(42)
    m = 100  # 样本数量
    X = np.random.randn(m, 2)  # 2个特征
    true_w = np.array([2.5, -1.3])
    true_b = 3.0
    y = X @ true_w + true_b + np.random.randn(m) * 0.5  # 添加噪声
    
    print(f"样本数量: {m}")
    print(f"特征维度: {X.shape[1]}")
    print(f"真实参数: w = {true_w}, b = {true_b}")
    
    # 准备特征矩阵（添加偏置列）
    X_with_bias = np.c_[np.ones((m, 1)), X]
    print(f"特征矩阵形状（含偏置列）: {X_with_bias.shape}")
    
    # Task 1: 测试假设函数
    print("\n[2] Task 1: 测试假设函数...")
    test_theta = np.array([1.0, 2.0, -1.0])
    y_pred = hypothesis(X_with_bias, test_theta)
    print(f"测试参数 θ = {test_theta}")
    print(f"预测结果 shape: {y_pred.shape}")
    print(f"预测结果前5个值: {y_pred[:5]}")
    
    # Task 2: 测试 MSE 损失
    print("\n[3] Task 2: 测试 MSE 损失...")
    loss = mse_loss(X_with_bias, y, test_theta)
    print(f"使用参数 θ = {test_theta}")
    print(f"MSE 损失值: {loss:.6f}")
    
    # Task 3: 正规方程求解
    print("\n[4] Task 3: 正规方程求解...")
    theta_normal = normal_equation(X_with_bias, y)
    print(f"正规方程求解的参数 θ:")
    print(f"  w = {theta_normal[1:]}")
    print(f"  b = {theta_normal[0]}")
    loss_normal = mse_loss(X_with_bias, y, theta_normal)
    print(f"对应的 MSE 损失: {loss_normal:.6f}")
    
    # Task 4: 梯度下降
    print("\n[5] Task 4: 梯度下降...")
    alpha = 0.1  # 学习率
    max_iter = 1000  # 最大迭代次数
    
    theta_init = np.zeros(3)
    theta_gd, loss_history = gradient_descent(X_with_bias, y, alpha, max_iter)
    print(f"梯度下降的参数 θ:")
    print(f"  w = {theta_gd[1:]}")
    print(f"  b = {theta_gd[0]}")
    print(f"对应的 MSE 损失: {loss_history[-1]:.6f}")
    print(f"迭代次数: {len(loss_history)}")
    
    # 绘制学习曲线
    plot_learning_curve(loss_history, "梯度下降学习曲线")
    
    # 对比两种方法
    print("\n[6] 方法对比:")
    print("-" * 60)
    print(f"{'方法':<15} {'MSE损失':<15} {'参数 w1':<12} {'参数 w2':<12}")
    print("-" * 60)
    print(f"{'正规方程':<15} {loss_normal:<15.6f} {theta_normal[1]:<12.6f} {theta_normal[2]:<12.6f}")
    print(f"{'梯度下降':<15} {loss_history[-1]:<15.6f} {theta_gd[1]:<12.6f} {theta_gd[2]:<12.6f}")
    print("-" * 60)
    
    print("\n[完成] 所有任务测试完成！")