import numpy as np
from collections import Counter

# TASK 1: 信息熵与基尼系数计算
def calculate_entropy(labels):
    """
    计算给定数据集的信息熵。
    参数: labels - 类别计数列表，如 [6, 4] 表示两个类别分别有6个和4个样本
    返回: 熵值（浮点数）
    """
    # 计算总样本数
    total = sum(labels)
    if total == 0:
        return 0.0
    
    entropy = 0.0
    for count in labels:
        if count == 0:
            continue
        p = count / total
        entropy -= p * np.log2(p)
    return entropy

def calculate_gini(labels):
    """
    计算给定数据集的基尼系数。
    参数: labels - 类别计数列表，如 [6, 4]
    返回: 基尼系数（浮点数）
    """
    total = sum(labels)
    if total == 0:
        return 0.0
    
    gini = 1.0
    for count in labels:
        p = count / total
        gini -= p ** 2
    return gini

# TASK 2: 信息增益计算
def calculate_information_gain(dataset, feature_idx):
    """
    根据某特征划分后的信息增益。
    参数: dataset - 数据集列表，每个元素是一个样本（列表），最后一列为标签
          feature_idx - 用于分裂的特征索引（相对于样本列表，不包括标签）
    返回: 信息增益（浮点数）
    """
    # 计算划分前的熵
    labels = [sample[-1] for sample in dataset]
    label_counts = Counter(labels)
    entropy_before = calculate_entropy(list(label_counts.values()))
    
    # 按特征值分组
    total_samples = len(dataset)
    weighted_entropy_after = 0.0
    
    # 获取该特征的所有可能取值
    feature_values = set(sample[feature_idx] for sample in dataset)
    
    for value in feature_values:
        # 筛选该特征值对应的子集
        sub_dataset = [sample for sample in dataset if sample[feature_idx] == value]
        sub_labels = [sample[-1] for sample in sub_dataset]
        sub_counts = Counter(sub_labels)
        sub_entropy = calculate_entropy(list(sub_counts.values()))
        weight = len(sub_dataset) / total_samples
        weighted_entropy_after += weight * sub_entropy
    
    # 信息增益
    information_gain = entropy_before - weighted_entropy_after
    return information_gain

# TASK 3: 特征选择与递归分裂
def select_best_feature(dataset):
    """
    选择最优分裂特征。
    参数: dataset - 数据集列表，每个元素是一个样本（列表），最后一列为标签
    返回: 最优特征索引（整数）
    """
    num_features = len(dataset[0]) - 1  # 减去标签列
    best_feature = -1
    best_gain = -1
    
    for feature_idx in range(num_features):
        gain = calculate_information_gain(dataset, feature_idx)
        if gain > best_gain:
            best_gain = gain
            best_feature = feature_idx
    
    return best_feature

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
    # 将数据与标签合并为dataset格式
    dataset = [row + [label] for row, label in zip(data, labels)]
    
    # 递归终止条件
    label_counts = Counter(labels)
    if len(label_counts) == 1:
        return {"label": labels[0]}
    
    if len(data) < min_samples_split or depth >= max_depth or len(data[0]) == 0:
        # 返回多数类作为叶节点
        most_common_label = label_counts.most_common(1)[0][0]
        return {"label": most_common_label}
    
    # 选择最优特征
    best_feat = select_best_feature(dataset)
    if best_feat == -1:
        most_common_label = label_counts.most_common(1)[0][0]
        return {"label": most_common_label}
    
    # 创建树节点
    tree = {"feature": best_feat, "branches": {}}
    
    # 按特征值分裂
    feature_values = set(sample[best_feat] for sample in data)
    for value in feature_values:
        # 筛选子集
        sub_data = [data[i] for i in range(len(data)) if data[i][best_feat] == value]
        sub_labels = [labels[i] for i in range(len(data)) if data[i][best_feat] == value]
        
        # 预剪枝：检查子集样本数
        if len(sub_data) < min_samples_split:
            sub_label_counts = Counter(sub_labels)
            tree["branches"][value] = {"label": sub_label_counts.most_common(1)[0][0]}
        else:
            # 移除已用特征（如果需要处理多分裂）
            # 这里简单处理，不移除特征，支持多分裂
            tree["branches"][value] = build_tree(sub_data, sub_labels, depth + 1, max_depth, min_samples_split)
    
    return tree

# TASK 4: 预剪枝与后剪枝
def post_prune(tree, data, labels):
    """
    后剪枝决策树。
    参数: tree - 决策树
          data - 验证数据特征
          labels - 验证数据标签
    返回: 剪枝后的决策树
    """
    # 简化后剪枝实现：自底向上检查，如果剪枝后准确率不下降则剪枝
    def accuracy(tree, data, labels):
        if len(data) == 0:
            return 0.0
        predictions = [predict(tree, sample) for sample in data]
        correct = sum(p == l for p, l in zip(predictions, labels))
        return correct / len(data)
    
    # 如果是叶节点，直接返回
    if "label" in tree:
        return tree
    
    # 递归后剪枝子树
    pruned_tree = {"feature": tree["feature"], "branches": {}}
    for value, subtree in tree["branches"].items():
        # 筛选该分支对应的数据
        sub_data = [data[i] for i in range(len(data)) if data[i][tree["feature"]] == value]
        sub_labels = [labels[i] for i in range(len(data)) if data[i][tree["feature"]] == value]
        
        # 递归剪枝子树
        pruned_subtree = post_prune(subtree, sub_data, sub_labels)
        pruned_tree["branches"][value] = pruned_subtree
    
    # 尝试用多数类替代当前节点
    sub_data = data
    sub_labels = labels
    label_counts = Counter(sub_labels)
    majority_label = label_counts.most_common(1)[0][0]
    leaf_node = {"label": majority_label}
    
    # 比较准确率
    current_acc = accuracy(pruned_tree, data, labels)
    leaf_acc = accuracy(leaf_node, data, labels)
    
    if leaf_acc >= current_acc:
        return leaf_node
    return pruned_tree

# TASK 5: 集成学习初探
def predict(tree, sample):
    """
    对单个样本进行预测。
    参数: tree - 决策树
          sample - 样本特征（列表）
    返回: 预测标签
    """
    if "label" in tree:
        return tree["label"]
    else:
        feat_idx = tree["feature"]
        value = sample[feat_idx]
        # 如果特征值不在分支中，选择多数类（理论上不应发生）
        if value not in tree["branches"]:
            # 收集所有叶节点的标签并返回多数类
            def get_majority_label(subtree):
                if "label" in subtree:
                    return subtree["label"]
                for branch in subtree["branches"].values():
                    return get_majority_label(branch)
            return get_majority_label(tree)
        return predict(tree["branches"][value], sample)

def bagging_predict(trees, sample):
    """
    多个决策树的多数投票预测。
    参数: trees - 决策树列表
          sample - 样本特征
    返回: 预测标签
    """
    predictions = [predict(tree, sample) for tree in trees]
    # 多数投票
    vote_counts = Counter(predictions)
    return vote_counts.most_common(1)[0][0]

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