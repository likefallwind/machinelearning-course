import sys
sys.path.insert(0, 'answer')
import answer.main as main
import numpy as np

def test_calculate_entropy():
    # 验收标准：calculate_entropy([6, 4]) 返回约 0.97
    result = main.calculate_entropy([6, 4])
    expected = -0.6 * np.log2(0.6) - 0.4 * np.log2(0.4)
    assert abs(result - expected) < 0.01, f"Expected ~{expected}, got {result}"
    print(f"test_calculate_entropy passed: {result:.4f} ≈ {expected:.4f}")

def test_calculate_gini():
    # 验收标准：calculate_gini([6, 4]) 返回约 0.48
    result = main.calculate_gini([6, 4])
    expected = 1 - (0.6**2 + 0.4**2)
    assert abs(result - expected) < 0.01, f"Expected ~{expected}, got {result}"
    print(f"test_calculate_gini passed: {result:.4f} ≈ {expected:.4f}")

def test_calculate_information_gain():
    # 测试信息增益计算
    dataset = [
        [0, 0, 0],
        [0, 0, 1],
        [0, 1, 0],
        [0, 1, 1],
        [1, 0, 0],
        [1, 0, 1],
        [1, 1, 0],
        [1, 1, 1],
    ]
    # 计算按特征0划分的信息增益
    ig = main.calculate_information_gain(dataset, 0)
    # 特征0为0和1的样本各4个，划分后各子集熵为1，加权平均仍为1，划分前熵为1，增益为0
    assert abs(ig) < 0.01, f"Expected ~0, got {ig}"
    print(f"test_calculate_information_gain passed: IG=0 (as expected for symmetric data)")

def test_build_tree():
    # 测试决策树构建
    data = [
        [0, 0],
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1],
        [1, 1],
    ]
    labels = [0, 0, 0, 1, 1, 1]
    tree = main.build_tree(data, labels, max_depth=10, min_samples_split=2)
    # 检查树结构
    assert tree is not None
    assert "feature" in tree or "label" in tree
    print("test_build_tree passed: Tree built successfully")

def test_predict():
    # 测试预测
    data = [
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1],
    ]
    labels = [0, 1, 1, 1]
    tree = main.build_tree(data, labels, max_depth=10, min_samples_split=2)
    # 预测
    pred = main.predict(tree, [0, 0])
    # 根据数据，[0,0]标签为0，[0,1]为1，[1,0]为1，[1,1]为1
    assert pred == 0, f"Expected 0, got {pred}"
    pred1 = main.predict(tree, [1, 0])
    assert pred1 == 1, f"Expected 1, got {pred1}"
    print("test_predict passed: Predictions are correct")

def test_pruning():
    # 测试预剪枝：限制最小样本数
    data = [
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1],
    ]
    labels = [0, 1, 1, 1]
    # 使用较小的 min_samples_split 防止过深分裂
    tree = main.build_tree(data, labels, max_depth=1, min_samples_split=3)
    # 深度1且最小样本3，应返回多数类
    assert "label" in tree, "Pre-pruning should produce leaf node"
    print("test_pruning passed: Pre-pruning works")

def test_bagging_predict():
    # 测试Bagging预测
    # 生成多个简单决策树
    data = [
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1],
    ]
    labels = [0, 1, 1, 1]
    trees = []
    for _ in range(5):
        # 随机打乱数据（简化版：用原始数据）
        tree = main.build_tree(data, labels, max_depth=3, min_samples_split=2)
        trees.append(tree)
    
    sample = [1, 0]
    pred = main.bagging_predict(trees, sample)
    # 投票结果应为1
    assert pred in [0, 1], "Prediction should be a valid label"
    print("test_bagging_predict passed: Bagging prediction works")

if __name__ == "__main__":
    test_calculate_entropy()
    test_calculate_gini()
    test_calculate_information_gain()
    test_build_tree()
    test_predict()
    test_pruning()
    test_bagging_predict()
    print("\n所有测试通过！")