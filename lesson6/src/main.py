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
    # TODO: 实现 Sigmoid 函数
    # 提示: sigma(z) = 1 / (1 + exp(-z))
    # 注意处理大数值避免溢出
    pass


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
    # TODO: 实现交叉熵损失函数
    # 提示: -[y*log(pred) + (1-y)*log(1-pred)] 的平均值
    pass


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
        
        # TODO: 初始化权重和偏置
        # 提示: 权重可以初始化为较小的随机值或零，偏置初始化为 0
        
        # TODO: 梯度下降迭代训练
        # 提示:
        # 1. 计算线性输出: z = X @ weights + bias
        # 2. 计算预测概率: y_pred = sigmoid(z)
        # 3. 计算梯度:
        #    - 权重的梯度: dw = (1/n) * X.T @ (y_pred - y)
        #    - 偏置的梯度: db = (1/n) * sum(y_pred - y)
        # 4. 更新参数:
        #    - weights = weights - lr * dw
        #    - bias = bias - lr * db
        
        return self
    
    def predict_proba(self, X):
        """
        预测样本属于正类的概率
        
        参数:
            X: 特征矩阵，形状为 (n_samples, n_features)
        
        返回:
            正类的预测概率，形状为 (n_samples,)
        """
        # TODO: 实现概率预测
        pass
    
    def predict(self, X, threshold=0.5):
        """
        预测样本的类别标签
        
        参数:
            X: 特征矩阵，形状为 (n_samples, n_features)
            threshold: 分类阈值，默认 0.5
        
        返回:
            预测的类别标签，形状为 (n_samples,)
        """
        # TODO: 实现类别预测
        # 提示: 概率 >= threshold 预测为 1，否则预测为 0
        pass
    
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
    
    # TODO: 实现决策边界可视化
    # 提示:
    # 1. 创建网格点覆盖所有数据点范围
    # 2. 对网格中每个点预测类别
    # 3. 使用 contourf 绘制决策区域，使用 scatter 绘制数据点
    
    plt.xlabel('特征 1')
    plt.ylabel('特征 2')
    plt.title('逻辑回归决策边界')
    plt.legend()
    plt.show()


def main():
    """主函数：演示逻辑回归的训练和可视化"""
    # 设置随机种子以保证结果可复现
    np.random.seed(42)
    
    # TODO: 生成模拟数据
    # 提示: 生成两个类别的二维数据点
    # - 类别 0: 集中在左下区域
    # - 类别 1: 集中在右上区域
    
    
    print("=" * 50)
    print("逻辑回归从零实现演示")
    print("=" * 50)
    
    # TODO: 创建逻辑回归模型并训练
    # 提示: 使用 fit 方法训练模型
    
    
    # TODO: 计算并打印训练集准确率
    # 提示: 使用 predict 方法预测，然后计算准确率
    
    
    # TODO: 可视化决策边界
    # 提示: 调用 visualize_decision_boundary 函数


if __name__ == "__main__":
    main()