import numpy as np

# TASK 1: 信息熵与基尼系数计算
def calculate_entropy(labels):
    """
    计算给定数据集的信息熵。
    参数: labels - 类别计数列表，如 [6, 4] 表示两个类别分别有6个和4个样本
    返回: 熵值（浮点数）
    """
    # TODO: 实现信息熵计算
    # 信息熵公式: H(D) = -sum(p_k * log2(p_k))
    # 注意处理 p_k=0 的情况（数学上定义为0）
    pass

def calculate_gini(labels):
    """
    计算给定数据集的基尼系数。
    参数: labels - 类别计数列表，如 [6, 4]
    返回: 基尼系数（浮点数）
    """
    # TODO: 实现基尼系数计算
    # 基尼系数公式: Gini(D) = 1 - sum(p_k^2)
    pass

# TASK 2: 信息增益计算
def calculate_information_gain(dataset, feature_idx):
    """
    根据某特征划分后的信息增益。
    参数: dataset - 数据集列表，每个元素是一个样本（列表），最后一列为标签
          feature_idx - 用于分裂的特征索引（相对于样本列表，不包括标签）
    返回: 信息增益（浮点数）
    """
    # TODO: 实现信息增益计算
    # 信息增益 = 划分前的熵 - 各子集加权平均熵
    # 加权系数使用子集样本数占比
    pass

# TASK 3: 特征选择与递归分裂
def select_best_feature(dataset):
    """
    选择最优分裂特征。
    参数: dataset - 数据集列表，每个元素是一个样本（列表），最后一列为标签
    返回: 最优特征索引（整数）
    """
    # TODO: 实现特征选择
    # 遍历所有特征，计算每个特征的信息增益，选择增益最大的特征
    pass

def build_tree(data, labels, depth=0, max_depth=10, min_samples_split=2):
    """
    递归构建决策树。
    参数: data - 特征矩阵（不包含标签），列表的列表
          labels - 标签列表
          depth - 当前深度
          max_depth - 最大深度
          min_samples_split - 分裂所需的最小样本数
    返回: 决策树（字典结构）
    """
    # TODO: 实现决策树构建
    # 递归终止条件：所有样本属于同一类，或没有更多特征可分裂，或达到最大深度，或样本数少于阈值
    # 预剪枝：在分裂前检查子集样本数是否少于阈值
    pass

# TASK 4: 预剪枝与后剪枝
def post_prune(tree, data, labels):
    """
    后剪枝决策树。
    参数: tree - 决策树
          data - 验证数据特征
          labels - 验证数据标签
    返回: 剪枝后的决策树
    """
    # TODO: 实现后剪枝
    # 从完全生长的树自底向上评估，如果剪枝后验证集准确率不下降则剪枝
    pass

# TASK 5: 集成学习初探
def predict(tree, sample):
    """
    对单个样本进行预测。
    参数: tree - 决策树
          sample - 样本特征（列表）
    返回: 预测标签
    """
    # TODO: 实现预测
    pass

def bagging_predict(trees, sample):
    """
    多个决策树的多数投票预测。
    参数: trees - 决策树列表
          sample - 样本特征
    返回: 预测标签
    """
    # TODO: 实现Bagging预测
    # 用多数投票决定最终预测
    pass

if __name__ == "__main__":
    # 简单测试
    # 示例数据：数据集包含3个特征，最后一列是标签
    dataset = [
        [0, 0, 0, 0],
        [0, 0, 1, 0],
        [0, 1, 0, 1],
        [0, 1, 1, 1],
        [1, 0, 0, 0],
        [1, 0, 1, 0],
        [1, 1, 0, 1],
        [1, 1, 1, 1],
    ]
    print("数据集:", dataset)
    print("计算熵:", calculate_entropy([4, 4]))
    print("计算基尼系数:", calculate_gini([4, 4]))
    print("按特征0划分的信息增益:", calculate_information_gain(dataset, 0))
    print("最优特征:", select_best_feature(dataset))