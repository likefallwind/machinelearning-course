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
        # TODO: 计算每个特征的均值，保存在 self.mean 中
        self.mean = np.mean(X, axis=0)
        
        # TODO: 计算每个特征的标准差，保存在 self.std 中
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
        # TODO: 实现标准化转换公式：(X - mean) / std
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
        # TODO: 计算每个特征的最小值，保存在 self.min_val 中
        self.min_val = np.min(X, axis=0)
        
        # TODO: 计算每个特征的最大值，保存在 self.max_val 中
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
        # TODO: 实现归一化转换公式：(X - min) / (max - min)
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
        
        # TODO: 在 X 前添加一列全 1 作为截距项
        # 提示：使用 np.c_ 或 np.concatenate
        X_b = np.c_[np.ones((n_samples, 1)), X]  # shape: (n_samples, n_features + 1)
        
        # TODO: 使用正规方程计算参数
        # θ = (X^T X)^{-1} X^T y
        # 提示：使用 np.linalg.pinv 计算伪逆，避免矩阵奇异问题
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
        
        # TODO: 在 X 前添加一列全 1
        X_b = np.c_[np.ones((n_samples, 1)), X]
        
        # TODO: 计算预测值：y = X_b @ theta
        y_pred = X_b @ self.theta
        return y_pred


# =====================
# Task 3: 学习曲线
# =====================

def plot_learning_curve(model, X_train, y_train, X_test, y_test, scaler=None):
    """
    绘制学习曲线
    
    学习曲线展示了训练集和验证集的性能随训练样本数量的变化。
    可用于诊断过拟合（高方差）和欠拟合（高偏差）问题。
    
    学习曲线分析：
    - 如果训练误差和测试误差差距很大 -> 高方差（过拟合）
    - 如果训练误差和测试误差都很高 -> 高偏差（欠拟合）
    - 随着样本增加，两条曲线收敛 -> 模型泛化能力提升
    
    参数：
        model: 回归模型（需支持 fit 和 predict 方法）
        X_train: 训练特征，shape (n_samples, n_features)
        y_train: 训练标签，shape (n_samples,)
        X_test: 测试特征，shape (n_samples, n_features)
        y_test: 测试标签，shape (n_samples,)
        scaler: 可选的缩放器，用于对数据进行标准化/归一化
    
    返回：
        fig: matplotlib 图形对象
    """
    n_train = X_train.shape[0]
    
    # TODO: 定义不同的训练样本数量用于绘制学习曲线
    # 提示：使用 np.linspace 从小到大生成多个样本数量
    train_sizes = np.unique(np.linspace(10, n_train, 15).astype(int))
    
    train_scores = []  # 存储不同样本数下的训练 MSE
    test_scores = []   # 存储不同样本数下的测试 MSE
    
    for size in train_sizes:
        # TODO: 取前 size 个样本作为子训练集
        X_sub = X_train[:size]
        y_sub = y_train[:size]
        
        # 如果提供了缩放器，则在子训练集上 fit 并 transform
        if scaler is not None:
            X_sub_processed = scaler.fit_transform(X_sub)
            # 测试集用同一个 scaler transform
            X_test_processed = scaler.transform(X_test)
        else:
            X_sub_processed = X_sub
            X_test_processed = X_test
        
        # 克隆模型以避免状态污染
        from copy import deepcopy
        model_clone = deepcopy(model)
        
        # 在子训练集上训练
        model_clone.fit(X_sub_processed, y_sub)
        
        # 计算训练集和测试集的 MSE
        y_train_pred = model_clone.predict(X_sub_processed)
        y_test_pred = model_clone.predict(X_test_processed)
        
        # TODO: 计算均方误差 MSE
        # MSE = (1/n) * sum((y_pred - y_true)^2)
        train_mse = np.mean((y_train_pred - y_sub) ** 2)
        test_mse = np.mean((y_test_pred - y_test) ** 2)
        
        train_scores.append(train_mse)
        test_scores.append(test_mse)
    
    # 绘制学习曲线
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(train_sizes, train_scores, 'b-', label='训练集 MSE', 
            linewidth=2, marker='o', markersize=6)
    ax.plot(train_sizes, test_scores, 'r-', label='测试集 MSE', 
            linewidth=2, marker='s', markersize=6)
    
    ax.set_xlabel('训练样本数量', fontsize=12)
    ax.set_ylabel('MSE（均方误差）', fontsize=12)
    ax.set_title('学习曲线 - 诊断偏差与方差', fontsize=14)
    ax.legend(loc='best', fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # 添加诊断信息
    final_train_mse = train_scores[-1]
    final_test_mse = test_scores[-1]
    gap = final_test_mse - final_train_mse
    
    diagnosis_text = f"Gap: {gap:.2f}\n"
    if gap > 50000:
        diagnosis_text += "状态: 高方差（过拟合）"
    elif final_train_mse > 50000:
        diagnosis_text += "状态: 高偏差（欠拟合）"
    else:
        diagnosis_text += "状态: 适中"
    
    ax.text(0.05, 0.95, diagnosis_text, transform=ax.transAxes, 
            fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    return fig


# =====================
# Task 4: L1 与 L2 正则化
# =====================

class RidgeRegression:
    """
    Ridge 回归（L2 正则化）
    
    目标函数：J(θ) = (1/2n) * ||Xθ - y||² + (λ/2) * ||θ||²
    
    闭式解：θ = (X^T X + λI)^{-1} X^T y
    
    L2 正则化特点：
    - 使参数整体缩小，但不会变为零
    - 产生平滑解
    - 适用于特征多但相关性强的场景
    
    Attributes:
        lambda_: 正则化系数
        theta: 模型参数
    """
    
    def __init__(self, lambda_=1.0):
        """
        初始化 Ridge 回归
        
        参数：
            lambda_: 正则化系数，值越大正则化越强，参数越小
        """
        self.lambda_ = lambda_
        self.theta = None
    
    def fit(self, X, y):
        """
        使用带正则化的正规方程拟合
        
        参数：
            X: ndarray, shape (n_samples, n_features)
            y: ndarray, shape (n_samples,)
        
        返回：
            self
        """
        n_samples = X.shape[0]
        
        # TODO: 在 X 前添加一列全 1 作为截距项
        X_b = np.c_[np.ones((n_samples, 1)), X]
        n_features = X_b.shape[1]
        
        # TODO: 构建正则化矩阵 λ * I
        # 注意：通常不对截距项（偏置）正则化，所以矩阵左上角元素为0
        regularization_matrix = self.lambda_ * np.eye(n_features)
        regularization_matrix[0, 0] = 0  # 偏置项不参与正则化
        
        # TODO: 使用带正则化的正规方程求解
        # θ = (X^T X + λI)^{-1} X^T y
        XtX = X_b.T @ X_b
        Xty = X_b.T @ y
        self.theta = np.linalg.pinv(XtX + regularization_matrix) @ Xty
        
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
        
        # TODO: 在 X 前添加一列全 1
        X_b = np.c_[np.ones((n_samples, 1)), X]
        
        # TODO: 计算预测值
        y_pred = X_b @ self.theta
        return y_pred


class LassoRegression:
    """
    Lasso 回归（L1 正则化）
    
    目标函数：J(θ) = (1/2n) * ||Xθ - y||² + λ * ||θ||₁
    
    L1 正则化特点：
    - 能够将某些参数压缩为严格等于 0
    - 产生稀疏解，具有特征选择作用
    - 适用于特征数量多但真正重要的特征较少的场景
    
    由于 L1 正则化项 |θ| 不可微，没有闭式解，需要使用迭代优化方法。
    这里使用坐标下降法（Coordinate Descent）求解。
    
    Attributes:
        lambda_: 正则化系数
        learning_rate: 梯度下降学习率（未使用）
        n_iterations: 迭代次数
        theta: 模型参数
    """
    
    def __init__(self, lambda_=1.0, learning_rate=0.01, n_iterations=1000):
        """
        初始化 Lasso 回归
        
        参数：
            lambda_: 正则化系数，值越大越容易产生稀疏解
            learning_rate: 学习率（用于梯度下降版本）
            n_iterations: 迭代次数
        """
        self.lambda_ = lambda_
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.theta = None
    
    def fit(self, X, y):
        """
        使用坐标下降法（Coordinate Descent）求解 Lasso
        
        参数：
            X: ndarray, shape (n_samples, n_features)
            y: ndarray, shape (n_samples,)
        
        返回：
            self
        """
        n_samples = X.shape[0]
        
        # TODO: 在 X 前添加一列全 1 作为截距项
        X_b = np.c_[np.ones((n_samples, 1)), X]
        n_features = X_b.shape[1]
        
        # 初始化参数为0
        self.theta = np.zeros(n_features)
        
        # 坐标下降迭代
        for iteration in range(self.n_iterations):
            for j in range(n_features):
                if j == 0:
                    # 截距项：没有正则化
                    # TODO: 计算残差并更新截距项
                    residual = y - X_b @ self.theta
                    self.theta[0] += (2 / n_samples) * np.sum(residual)
                else:
                    # 带 L1 正则化的坐标更新
                    # 计算当前特征的残差贡献
                    x_j = X_b[:, j]
                    residual = y - X_b @ self.theta + x_j * self.theta[j]
                    
                    # L1 正则化使用软阈值（Soft Thresholding）
                    # 对于坐标 j，更新规则为：
                    # ρ_j = x_j^T * residual
                    # θ_j = sign(ρ_j) * max(|ρ_j| - λ/2, 0) / (x_j^T x_j)
                    
                    # TODO: 计算 ρ_j = x_j^T * residual
                    rho_j = np.sum(x_j * residual)
                    
                    # TODO: 计算软阈值 threshold = λ/2
                    threshold = self.lambda_ / 2
                    
                    # TODO: 应用软阈值函数
                    # if ρ_j > λ/2: θ_j = (ρ_j - λ/2) / ||x_j||²
                    # elif ρ_j < -λ/2: θ_j = (ρ_j + λ/2) / ||x_j||²
                    # else: θ_j = 0
                    if rho_j > threshold:
                        self.theta[j] = (rho_j - threshold) / np.sum(x_j ** 2)
                    elif rho_j < -threshold:
                        self.theta[j] = (rho_j + threshold) / np.sum(x_j ** 2)
                    else:
                        self.theta[j] = 0
        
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
        
        # TODO: 在 X 前添加一列全 1
        X_b = np.c_[np.ones((n_samples, 1)), X]
        
        # TODO: 计算预测值
        y_pred = X_b @ self.theta
        return y_pred


# =================
# 演示代码
# =================

def demo():
    """
    演示所有功能的示例代码
    使用模拟的房价数据集
    """
    np.random.seed(42)
    
    # 生成模拟数据：面积、房间数、地段评分 -> 房价
    n_samples = 200
    
    # 特征：面积（平方米）、房间数、房龄（年）
    area = np.random.uniform(50, 200, n_samples)      # 面积：50-200平米
    rooms = np.random.randint(1, 6, n_samples)        # 房间数：1-5
    age = np.random.randint(0, 50, n_samples)         # 房龄：0-50年
    
    # 特征矩阵
    X = np.column_stack([area, rooms, age])
    
    # 房价 = 10000 * 面积 + 50000 * 房间数 - 2000 * 房龄 + 噪声
    y = (10000 * area + 50000 * rooms - 2000 * age + 
         np.random.normal(0, 30000, n_samples))
    
    # 划分训练集和测试集
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print("=" * 60)
    print("Task 1: 特征缩放演示")
    print("=" * 60)
    
    # 标准化缩放
    standard_scaler = StandardScaler()
    X_train_std = standard_scaler.fit_transform(X_train)
    X_test_std = standard_scaler.transform(X_test)
    
    print(f"标准化前 - 训练集均值: {X_train.mean(axis=0)}")
    print(f"标准化后 - 训练集均值: {X_train_std.mean(axis=0).round(6)}")
    print(f"标准化后 - 训练集标准差: {X_train_std.std(axis=0).round(6)}")
    
    # 归一化缩放
    minmax_scaler = MinMaxScaler()
    X_train_mm = minmax_scaler.fit_transform(X_train)
    X_test_mm = minmax_scaler.transform(X_test)
    
    print(f"\n归一化前 - 范围: [{X_train.min()}, {X_train.max()}]")
    print(f"归一化后 - 范围: [{X_train_mm.min().round(6)}, {X_train_mm.max().round(6)}]")
    
    print("\n" + "=" * 60)
    print("Task 2: 多元线性回归（正规方程）演示")
    print("=" * 60)
    
    # 使用标准化后的数据训练线性回归
    lr_model = LinearRegression()
    lr_model.fit(X_train_std, y_train)
    
    y_train_pred = lr_model.predict(X_train_std)
    y_test_pred = lr_model.predict(X_test_std)
    
    train_mse = np.mean((y_train_pred - y_train) ** 2)
    test_mse = np.mean((y_test_pred - y_test) ** 2)
    
    print(f"线性回归训练集 MSE: {train_mse:.2f}")
    print(f"线性回归测试集 MSE: {test_mse:.2f}")
    print(f"参数 (截距,