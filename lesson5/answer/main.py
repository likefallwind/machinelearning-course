import numpy as np
import matplotlib.pyplot as plt


# =====================
# Task 1: 特征缩放
# =====================

class StandardScaler:
    """
    标准化缩放器
    将特征转换为均值为0，标准差为1的分布
    
    公式：x_scaled = (x - mean) / std
    """
    
    def fit(self, X):
        """
        计算训练集的均值和标准差
        
        参数：
            X: ndarray, shape (n_samples, n_features)
        """
        # 计算每个特征的均值，保存在 self.mean 中
        self.mean = np.mean(X, axis=0)
        
        # 计算每个特征的标准差，保存在 self.std 中
        # 注意：如果标准差为0，需要处理以避免除以零
        self.std = np.std(X, axis=0)
        
        # 防止除以0的情况
        self.std[self.std == 0] = 1.0
        
        return self
    
    def transform(self, X):
        """
        应用标准化转换
        
        参数：
            X: ndarray, shape (n_samples, n_features)
        
        返回：
            X_scaled: 标准化后的数据
        """
        # 实现标准化转换公式：(X - mean) / std
        X_scaled = (X - self.mean) / self.std
        return X_scaled
    
    def fit_transform(self, X):
        """
        先 fit 再 transform
        
        参数：
            X: ndarray, shape (n_samples, n_features)
        
        返回：
            X_scaled: 标准化后的数据
        """
        return self.fit(X).transform(X)


class MinMaxScaler:
    """
    归一化缩放器
    将特征缩放到 [0, 1] 区间
    
    公式：x_scaled = (x - x_min) / (x_max - x_min)
    """
    
    def fit(self, X):
        """
        计算训练集的最小值和最大值
        
        参数：
            X: ndarray, shape (n_samples, n_features)
        """
        # 计算每个特征的最小值，保存在 self.min_val 中
        self.min_val = np.min(X, axis=0)
        
        # 计算每个特征的最大值，保存在 self.max_val 中
        self.max_val = np.max(X, axis=0)
        
        return self
    
    def transform(self, X):
        """
        应用归一化转换
        
        参数：
            X: ndarray, shape (n_samples, n_features)
        
        返回：
            X_scaled: 归一化后的数据
        """
        # 实现归一化转换公式：(X - min) / (max - min)
        # 注意：处理 max == min 的情况避免除以零
        val_range = self.max_val - self.min_val
        val_range[val_range == 0] = 1.0
        X_scaled = (X - self.min_val) / val_range
        return X_scaled
    
    def fit_transform(self, X):
        """
        先 fit 再 transform
        
        参数：
            X: ndarray, shape (n_samples, n_features)
        
        返回：
            X_scaled: 归一化后的数据
        """
        return self.fit(X).transform(X)


# =====================
# Task 2: 多元线性回归
# =====================

class LinearRegression:
    """
    多元线性回归 - 正规方程求解
    
    使用正规方程 θ = (X^T X)^{-1} X^T y 求解参数
    
    Attributes:
        theta: 模型参数，包含截距项
    """
    
    def __init__(self):
        """初始化模型"""
        self.theta = None  # 模型参数
    
    def fit(self, X, y):
        """
        使用正规方程拟合模型
        
        参数：
            X: ndarray, shape (n_samples, n_features)
            y: ndarray, shape (n_samples,)
        
        返回：
            self
        """
        n_samples = X.shape[0]
        
        # 在 X 前添加一列全 1 作为截距项
        # 使用 np.c_ 或 np.concatenate
        X_b = np.c_[np.ones((n_samples, 1)), X]  # shape: (n_samples, n_features + 1)
        
        # 使用正规方程计算参数
        # θ = (X^T X)^{-1} X^T y
        # 使用 np.linalg.pinv 计算伪逆，避免矩阵奇异问题
        XtX = X_b.T @ X_b
        Xty = X_b.T @ y
        self.theta = np.linalg.pinv(XtX) @ Xty
        
        return self
    
    def predict(self, X):
        """
        使用模型进行预测
        
        参数：
            X: ndarray, shape (n_samples, n_features)
        
        返回：
            y_pred: 预测值，shape (n_samples,)
        """
        n_samples = X.shape[0]
        
        # 在 X 前添加一列全 1
        X_b = np.c_[np.ones((n_samples, 1)), X]
        
        # 计算预测值：y = X_b @ theta
        y_pred = X_b @ self.theta
        return y_pred


# =====================
# Task 3: 学习曲线
# =====================

def plot_learning_curve(model, X_train, y_train, X_test, y_test, scaler=None):
    """
    绘制学习曲线
    
    学习曲线展示模型在不同训练集大小下的训练集和测试集表现，
    用于诊断过拟合和欠拟合问题。
    
    参数：
        model: 模型实例，需要有 fit 和 predict 方法
        X_train: 训练特征，shape (n_samples, n_features)
        y_train: 训练标签，shape (n_samples,)
        X_test: 测试特征，shape (n_samples, n_features)
        y_test: 测试标签，shape (n_samples,)
        scaler: 可选的标准化器，用于对数据进行预处理
    
    返回：
        train_errors: 训练集误差列表
        test_errors: 测试集误差列表
    """
    # 计算不同训练集大小
    n_samples = X_train.shape[0]
    train_sizes = np.linspace(10, n_samples, 10, dtype=int)
    
    train_errors = []
    test_errors = []
    
    for size in train_sizes:
        # 随机采样训练数据
        indices = np.random.choice(n_samples, size=size, replace=False)
        X_sub = X_train[indices]
        y_sub = y_train[indices]
        
        # 如果提供了标准化器，先进行拟合和转换
        if scaler is not None:
            X_sub_scaled = scaler.fit_transform(X_sub)
            X_test_scaled = scaler.transform(X_test)
        else:
            X_sub_scaled = X_sub
            X_test_scaled = X_test
        
        # 训练模型
        model_clone = type(model)()
        model_clone.fit(X_sub_scaled, y_sub)
        
        # 预测并计算MSE
        y_train_pred = model_clone.predict(X_sub_scaled)
        y_test_pred = model_clone.predict(X_test_scaled)
        
        train_mse = np.mean((y_train_pred - y_sub) ** 2)
        test_mse = np.mean((y_test_pred - y_test) ** 2)
        
        train_errors.append(train_mse)
        test_errors.append(test_mse)
    
    # 绘制学习曲线
    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes, train_errors, 'o-', label='训练集误差', color='blue')
    plt.plot(train_sizes, test_errors, 'o-', label='测试集误差', color='red')
    
    plt.xlabel('训练样本数')
    plt.ylabel('均方误差 (MSE)')
    plt.title('学习曲线 - 诊断过拟合与欠拟合')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('learning_curve.png', dpi=150)
    plt.show()
    
    return train_errors, test_errors


# =====================
# Task 4: L1 与 L2 正则化
# =====================

class RidgeRegression:
    """
    Ridge回归 (L2正则化)
    
    使用带L2正则化的正规方程求解：
    θ = (X^T X + λI)^{-1} X^T y
    
    L2正则化通过惩罚参数的平方和，使参数整体缩小但不为零，
    得到更平滑的解。
    
    Attributes:
        alpha: 正则化强度参数
        theta: 模型参数，包含截距项
    """
    
    def __init__(self, alpha=1.0):
        """
        初始化Ridge回归模型
        
        参数：
            alpha: 正则化强度，默认1.0，值越大正则化越强
        """
        self.alpha = alpha
        self.theta = None
    
    def fit(self, X, y):
        """
        使用带L2正则化的正规方程拟合模型
        
        参数：
            X: ndarray, shape (n_samples, n_features)
            y: ndarray, shape (n_samples,)
        
        返回：
            self
        """
        n_samples, n_features = X.shape
        
        # 在 X 前添加一列全 1 作为截距项
        X_b = np.c_[np.ones((n_samples, 1)), X]  # shape: (n_samples, n_features + 1)
        
        # 创建正则化矩阵：对角矩阵，截距项对应位置为0（不惩罚截距）
        n_params = n_features + 1
        reg_matrix = np.eye(n_params)
        reg_matrix[0, 0] = 0  # 不对截距项进行正则化
        
        # 带L2正则化的正规方程：(X^T X + λI)^{-1} X^T y
        XtX = X_b.T @ X_b
        Xty = X_b.T @ y
        
        # 添加L2正则化项
        XtX_reg = XtX + self.alpha * reg_matrix
        
        # 使用伪逆求解
        self.theta = np.linalg.pinv(XtX_reg) @ Xty
        
        return self
    
    def predict(self, X):
        """
        使用模型进行预测
        
        参数：
            X: ndarray, shape (n_samples, n_features)
        
        返回：
            y_pred: 预测值，shape (n_samples,)
        """
        n_samples = X.shape[0]
        
        # 在 X 前添加一列全 1
        X_b = np.c_[np.ones((n_samples, 1)), X]
        
        # 计算预测值
        y_pred = X_b @ self.theta
        return y_pred


class LassoRegression:
    """
    Lasso回归 (L1正则化)
    
    使用坐标下降法求解带L1正则化的线性回归：
    min ||Xw - y||²/2n + λ||w||₁
    
    L1正则化会驱使某些参数精确为零，产生稀疏解，
    可用于特征选择。
    
    Attributes:
        alpha: 正则化强度参数
        theta: 模型参数，包含截距项
        max_iter: 最大迭代次数
        tol: 收敛阈值
    """
    
    def __init__(self, alpha=1.0, max_iter=1000, tol=1e-4):
        """
        初始化Lasso回归模型
        
        参数：
            alpha: 正则化强度，默认1.0，值越大正则化越强
            max_iter: 最大迭代次数
            tol: 收敛阈值
        """
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.theta = None
    
    def _soft_threshold(self, x, threshold):
        """
        软阈值算子（Shrinkage operator）
        
        用于L1正则化的近端算子：
        prox_λ(x) = sign(x) * max(|x| - λ, 0)
        
        参数：
            x: 输入值
            threshold: 阈值 λ
        
        返回：
            软阈值后的值
        """
        return np.sign(x) * np.maximum(np.abs(x) - threshold, 0)
    
    def fit(self, X, y):
        """
        使用坐标下降法拟合Lasso模型
        
        参数：
            X: ndarray, shape (n_samples, n_features)
            y: ndarray, shape (n_samples,)
        
        返回：
            self
        """
        n_samples, n_features = X.shape
        
        # 数据标准化（对L1正则化很重要）
        X_mean = np.mean(X, axis=0)
        X_std = np.std(X, axis=0)
        X_std[X_std == 0] = 1.0
        
        X_norm = (X - X_mean) / X_std
        y_mean = np.mean(y)
        y_norm = y - y_mean
        
        # 初始化参数
        theta = np.zeros(n_features)
        
        # 计算 X^T X 的对角元素（用于坐标下降）
        X_cols_norm_sq = np.sum(X_norm ** 2, axis=0)
        
        # 坐标下降法
        for iteration in range(self.max_iter):
            theta_old = theta.copy()
            
            for j in range(n_features):
                # 计算残差中与当前特征相关的部分
                residual = y_norm - X_norm @ theta + X_norm[:, j] * theta[j]
                
                # 计算无正则化时的更新
                rho_j = np.sum(X_norm[:, j] * residual)
                
                # 应用软阈值算子
                # 阈值 = n_samples * alpha / X_cols_norm_sq[j]
                threshold = n_samples * self.alpha / X_cols_norm_sq[j]
                theta[j] = self._soft_threshold(rho_j / n_samples, threshold)
            
            # 检查收敛
            if np.max(np.abs(theta - theta_old)) < self.tol:
                break
        
        # 将标准化空间的参数转换回原始空间
        # theta_orig = theta / X_std
        # intercept = y_mean - X_mean @ theta_orig
        self.theta = np.zeros(n_features + 1)
        self.theta[0] = y_mean - np.sum(theta * X_mean / X_std)  # 截距
        self.theta[1:] = theta / X_std  # 特征参数
        
        return self
    
    def predict(self, X):
        """
        使用模型进行预测
        
        参数：
            X: ndarray, shape (n_samples, n_features)
        
        返回：
            y_pred: 预测值，shape (n_samples,)
        """
        n_samples = X.shape[0]
        
        # 在 X 前添加一列全 1
        X_b = np.c_[np.ones((n_samples, 1)), X]
        
        # 计算预测值
        y_pred = X_b @ self.theta
        return y_pred


def compare_regularization(X, y, alpha=1.0):
    """
    对比L1和L2正则化的效果
    
    参数：
        X: 特征矩阵，shape (n_samples, n_features)
        y: 标签向量，shape (n_samples,)
        alpha: 正则化强度
    
    返回：
        ridge_theta: Ridge回归的参数
        lasso_theta: Lasso回归的参数
    """
    # 标准化特征（正则化方法对特征尺度敏感）
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 创建模型
    ridge = RidgeRegression(alpha=alpha)
    lasso = LassoRegression(alpha=alpha, max_iter=1000)
    
    # 拟合模型
    ridge.fit(X_scaled, y)
    lasso.fit(X_scaled, y)
    
    # 提取特征参数（不含截距）
    ridge_theta = ridge.theta[1:]
    lasso_theta = lasso.theta[1:]
    
    # 绘制参数对比图
    plt.figure(figsize=(12, 5))
    
    # 参数对比柱状图
    plt.subplot(1, 2, 1)
    x_pos = np.arange(len(ridge_theta))
    width = 0.35
    
    plt.bar(x_pos - width/2, ridge_theta, width, label='Ridge (L2)', alpha=0.8)
    plt.bar(x_pos + width/2, lasso_theta, width, label='Lasso (L1)', alpha=0.8)
    
    plt.xlabel('特征索引')
    plt.ylabel('参数值')
    plt.title(f'正则化参数对比 (alpha={alpha})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    
    # L1参数分布直方图
    plt.subplot(1, 2, 2)
    plt.hist(ridge_theta, bins=20, alpha=0.6, label='Ridge (L2)', color='blue')
    plt.hist(lasso_theta, bins=20, alpha=0.6, label='Lasso (L1)', color='orange')
    
    plt.xlabel('参数值')
    plt.ylabel('频数')
    plt.title('参数分布对比')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axvline(x=0, color='k', linestyle='--', linewidth=0.5)
    
    plt.tight_layout()
    plt.savefig('regularization_comparison.png', dpi=150)
    plt.show()
    
    # 打印统计信息
    print(f"Ridge (L2) 正则化:")
    print(f"  - 参数均值: {np.mean(ridge_theta):.4f}")
    print(f"  - 参数L2范数: {np.linalg.norm(ridge_theta):.4f}")
    print(f"  - 非零参数数: {np.sum(np.abs(ridge_theta) > 1e-6)}")
    
    print(f"\nLasso (L1) 正则化:")
    print(f"  - 参数均值: {np.mean(lasso_theta):.4f}")
    print(f"  - 参数L1范数: {np.linalg.norm(lasso_theta, 1):.4f}")
    print(f"  - 非零参数数: {np.sum(np.abs(lasso_theta) > 1e-6)}")
    
    print(f"\n被Lasso压为零的特征索引: {np.where(np.abs(lasso_theta) < 1e-6)[0].tolist()}")
    
    return ridge_theta, lasso_theta


def demo_gradient_descent_scaling(X, y, n_iterations=100):
    """
    演示特征缩放对梯度下降收敛速度的影响
    
    参数：
        X: 特征矩阵
        y: 标签向量
        n_iterations: 迭代次数
    """
    def gradient_descent(X, y, theta, learning_rate, n_iterations):
        """简单的批量梯度下降"""
        m = len(y)
        costs = []
        
        for _ in range(n_iterations):
            predictions = X @ theta
            errors = predictions - y
            gradient = (1/m) * (X.T @ errors)
            theta = theta - learning_rate * gradient
            cost = (1/(2*m)) * np.sum(errors ** 2)
            costs.append(cost)
        
        return theta, costs
    
    # 未缩放的数据
    X_unscaled = X.copy()
    y_scaled = (y - np.mean(y)) / np.std(y)  # 只标准化y
    
    # 标准化缩放
    scaler_std = StandardScaler()
    X_std_scaled = scaler_std.fit_transform(X)
    
    # 归一化缩放
    scaler_minmax = MinMaxScaler()
    X_minmax_scaled = scaler_minmax.fit_transform(X)
    
    # 学习率设置
    lr_unscaled = 0.0001
    lr_scaled = 0.1
    
    # 初始化参数
    theta_unscaled = np.zeros(X_unscaled.shape[1])
    theta_std = np.zeros(X_std_scaled.shape[1])
    theta_minmax = np.zeros(X_minmax_scaled.shape[1])
    
    # 运行梯度下降
    _, costs_unscaled = gradient_descent(X_unscaled, y_scaled, theta_unscaled, lr_unscaled, n_iterations)
    _, costs_std = gradient_descent(X_std_scaled, y_scaled, theta_std, lr_scaled, n_iterations)
    _, costs_minmax = gradient_descent(X_minmax_scaled, y_scaled, theta_minmax, lr_scaled, n_iterations)
    
    # 绘制收敛曲线
    plt.figure(figsize=(10, 6))
    plt.plot(costs_unscaled, label='未缩放', linewidth=2)
    plt.plot(costs_std, label='标准化 (StandardScaler)', linewidth=2)
    plt.plot(costs_minmax, label='归一化 (MinMaxScaler)', linewidth=2)
    
    plt.xlabel('迭代次数')
    plt.ylabel('损失函数值')
    plt.title('特征缩放对梯度下降收敛速度的影响')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('gradient_descent_scaling.png', dpi=150)
    plt.show()


if __name__ == '__main__':
    # 生成模拟房价数据集
    np.random.seed(42)
    n_samples = 200
    n_features = 5
    
    # 生成特征：面积、房间数、房龄、距离地铁距离、绿化率
    X = np.random.randn(n_samples, n_features) * 50 + 100
    X[:, 0] = np.abs(X[:, 0]) * 100 + 50  # 面积：50-300平米
    X[:, 1] = np.abs(X[:, 1]) * 2 + 1    # 房间数：1-8个
    X[:, 2] = np.abs(X[:, 2]) * 30 + 5   # 房龄：5-65年
    X[:, 3] = np.abs(X[:, 3]) * 5        # 距离地铁：0-10公里
    X[:, 4] = np.abs(X[:, 4]) * 0.5      # 绿化率：0-100%
    
    # 生成真实价格（万元）：基本价格 + 各特征贡献 + 噪声
    true_weights = np.array([0.5, 15, -0.8, -5, 30])  # 每平米价格增量
    intercept = 30  # 基本价格
    noise = np.random.randn(n_samples) * 5  # 随机噪声
    y = intercept + X @ true_weights + noise
    
    print("=" * 60)
    print("房价预测实战演示")
    print("=" * 60)
    
    # 划分训练集和测试集
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 1. 特征缩放演示
    print("\n【Task 1: 特征缩放】")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"  原始数据均值范围: [{np.mean(X_train, axis=0).min():.2f}, {np.mean(X_train, axis=0).max():.2f}]")
    print(f"  缩放后数据均值范围: [{np.mean(X_train_scaled, axis=0).min():.2f}, {np.mean(X_train_scaled, axis=0).max():.2f}]")
    print(f"  缩放后数据标准差范围: [{np.std(X_train_scaled, axis=0).min():.2f}, {np.std(X_train_scaled, axis=0).max():.2f}]")
    
    # 梯度下降收敛速度对比
    print("\n  梯度下降收敛速度对比...")
    demo_gradient_descent_scaling(X_train, y_train, n_iterations=100)
    
    # 2. 多元线性回归
    print("\n【Task 2: 多元线性回归】")
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)
    
    y_train_pred = model.predict(X_train_scaled)
    y_test_pred = model.predict(X_test_scaled)
    
    train_mse = np.mean((y_train_pred - y_train) ** 2)
    test_mse = np.mean((y_test_pred - y_test) ** 2)
    train_r2 = 1 - train_mse / np.var(y_train)
    test_r2 = 1 - test_mse / np.var(y_test)
    
    print(f"  训练集 MSE: {train_mse:.2f}, R²: {train_r2:.4f}")
    print(f"  测试集 MSE: {test_mse:.2f}, R²: {test_r2:.4f}")
    print(f"  模型参数（截距+特征权重）: {model.theta}")
    
    # 3. 学习曲线
    print("\n【Task 3: 学习曲线】")
    print("  绘制学习曲线中...")
    model_for_curve = LinearRegression()
    scaler_for_curve = StandardScaler()
    plot_learning_curve(model_for_curve, X_train, y_train, X_test, y_test, scaler_for_curve)
    
    # 4. L1与L2正则化对比
    print("\n【Task 4: L1与L2正则化】")
    print("  对比不同正则化强度的效果...")
    compare_regularization(X_train, y_train, alpha=10.0)
    
    print("\n" + "=" * 60)
    print("演示完成！生成的学习曲线和参数对比图已保存。")
    print("=" * 60)