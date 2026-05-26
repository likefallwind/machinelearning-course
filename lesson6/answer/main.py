"""
逻辑回归从零实现
本文件包含逻辑回归的核心实现，是学生的练习文件。

功能：
- Sigmoid 激活函数
- 二元交叉熵损失函数
- 逻辑回归训练（梯度下降）
- 预测与决策边界可视化
"""

import numpy as np
import matplotlib.pyplot as plt


def sigmoid(z):
    """
    Sigmoid 激活函数
    将任意实数映射到 (0,1) 区间
    
    参数:
        z: 输入值（可以是标量、向量或矩阵）
    
    返回:
        将输入通过 Sigmoid 函数映射后的值
    """
    # 限制 z 的范围以避免数值溢出
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def binary_cross_entropy(y_true, y_pred):
    """
    二元交叉熵损失函数
    从最大似然估计角度推导，用于衡量预测概率与真实标签之间的差异
    
    参数:
        y_true: 真实标签（0 或 1）
        y_pred: 预测概率值（0 到 1 之间）
    
    返回:
        交叉熵损失值
    """
    # 防止 log(0) 的数值问题
    epsilon = 1e-15
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    # 计算二元交叉熵损失: -[y*log(pred) + (1-y)*log(1-pred)] / N
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


class LogisticRegression:
    """逻辑回归模型类"""
    
    def __init__(self):
        """初始化权重和偏置"""
        self.weights = None
        self.bias = None
    
    def fit(self, X, y, lr=0.1, epochs=1000, verbose=False):
        """
        使用梯度下降法训练逻辑回归模型
        
        参数:
            X: 特征矩阵，形状为 (n_samples, n_features)
            y: 真实标签，形状为 (n_samples,)
            lr: 学习率，默认 0.1
            epochs: 训练轮数，默认 1000
            verbose: 是否打印训练过程，默认 False
        
        返回:
            self: 返回训练后的模型实例
        """
        n_samples, n_features = X.shape
        
        # 初始化权重和偏置为零
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        # 梯度下降迭代训练
        for i in range(epochs):
            # 1. 计算线性输出
            linear_output = np.dot(X, self.weights) + self.bias
            
            # 2. 计算预测概率
            y_pred = sigmoid(linear_output)
            
            # 3. 计算梯度
            dw = (1 / n_samples) * np.dot(X.T, (y_pred - y))
            db = (1 / n_samples) * np.sum(y_pred - y)
            
            # 4. 更新参数
            self.weights -= lr * dw
            self.bias -= lr * db
            
            # 打印训练过程
            if verbose and i % 100 == 0:
                loss = binary_cross_entropy(y, y_pred)
                print(f"Epoch {i}/{epochs}, Loss: {loss:.4f}")
        
        return self
    
    def predict_proba(self, X):
        """
        预测样本属于正类的概率
        
        参数:
            X: 特征矩阵，形状为 (n_samples, n_features)
        
        返回:
            正类的预测概率，形状为 (n_samples,)
        """
        linear_output = np.dot(X, self.weights) + self.bias
        return sigmoid(linear_output)
    
    def predict(self, X, threshold=0.5):
        """
        预测样本的类别标签
        
        参数:
            X: 特征矩阵，形状为 (n_samples, n_features)
            threshold: 分类阈值，默认 0.5
        
        返回:
            预测的类别标签，形状为 (n_samples,)
        """
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)
    
    def get_params(self):
        """
        获取模型参数
        
        返回:
            dict: 包含 weights 和 bias 的字典
        """
        return {
            'weights': self.weights,
            'bias': self.bias
        }


def visualize_decision_boundary(X, y, model):
    """
    可视化训练数据和决策边界
    
    参数:
        X: 特征矩阵，形状为 (n_samples, 2)，只支持二维特征
        y: 真实标签，形状为 (n_samples,)
        model: 训练好的逻辑回归模型
    """
    # 设置支持中文
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 创建网格点
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                         np.linspace(y_min, y_max, 200))
    
    # 对网格点进行预测
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    Z = model.predict(grid_points)
    Z = Z.reshape(xx.shape)
    
    # 绘制决策区域和边界
    plt.figure(figsize=(10, 8))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.RdYlBu)
    plt.contour(xx, yy, Z, colors='k', linewidths=0.5, linestyles='--')
    
    # 绘制数据点
    colors = ['#FF6B6B', '#4ECDC4']
    markers = ['o', 's']
    for idx, label in enumerate(np.unique(y)):
        plt.scatter(X[y == label, 0], X[y == label, 1],
                   c=colors[idx], marker=markers[idx],
                   edgecolors='k', s=50, label=f'Class {label}')
    
    plt.xlabel('特征 1')
    plt.ylabel('特征 2')
    plt.title('逻辑回归决策边界')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def main():
    """主函数：演示逻辑回归的训练和可视化"""
    # 设置随机种子以保证结果可复现
    np.random.seed(42)
    
    # 生成两个类别的数据
    # 类别 0: 均值在 (1, 1)，标准差 0.5，20个样本
    mean_class0 = np.array([1, 1])
    cov_class0 = np.array([[0.5, 0], [0, 0.5]])
    X_class0 = np.random.multivariate_normal(mean_class0, cov_class0, 20)
    y_class0 = np.zeros(20)
    
    # 类别 1: 均值在 (4, 4)，标准差 0.5，20个样本
    mean_class1 = np.array([4, 4])
    cov_class1 = np.array([[0.5, 0], [0, 0.5]])
    X_class1 = np.random.multivariate_normal(mean_class1, cov_class1, 20)
    y_class1 = np.ones(20)
    
    # 合并数据
    X = np.vstack([X_class0, X_class1])
    y = np.hstack([y_class0, y_class1])
    
    print("=" * 50)
    print("逻辑回归从零实现演示")
    print("=" * 50)
    
    # 创建并训练模型
    model = LogisticRegression()
    model.fit(X, y, lr=0.1, epochs=1000, verbose=True)
    
    # 打印模型参数
    params = model.get_params()
    print(f"\n训练后的权重: {params['weights']}")
    print(f"训练后的偏置: {params['bias']:.4f}")
    
    # 计算训练集准确率
    y_pred = model.predict(X)
    accuracy = np.mean(y_pred == y)
    print(f"\n训练集准确率: {accuracy * 100:.2f}%")
    
    # 可视化决策边界
    visualize_decision_boundary(X, y, model)


if __name__ == "__main__":
    main()