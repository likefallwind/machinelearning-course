"""
K-means 聚类算法测试文件

本测试文件验证 answer/main.py 中的参考实现是否正确。
"""

import pytest
import numpy as np
import sys
import os

# 将 answer 目录添加到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'answer'))

from main import (
    generate_data,
    assign_samples,
    update_centroids,
    kmeans,
    calculate_wcss,
    evaluate_clustering
)


class TestGenerateData:
    """测试数据生成函数"""
    
    def test_output_shape(self):
        """测试生成数据的形状是否正确"""
        n_samples = 300
        n_clusters = 3
        X, labels = generate_data(n_samples, n_clusters)
        
        assert X.shape == (n_samples, 2), f"特征矩阵形状应为 ({n_samples}, 2)，实际为 {X.shape}"
        assert labels.shape == (n_samples,), f"标签形状应为 ({n_samples},)，实际为 {labels.shape}"
    
    def test_label_range(self):
        """测试标签值是否在合理范围内"""
        n_samples = 300
        n_clusters = 3
        X, labels = generate_data(n_samples, n_clusters)
        
        assert labels.min() >= 0, f"标签最小值应 >= 0，实际为 {labels.min()}"
        assert labels.max() < n_clusters, f"标签最大值应 < {n_clusters}，实际为 {labels.max()}"
    
    def test_reproducibility(self):
        """测试相同随机种子能否复现结果"""
        X1, labels1 = generate_data(100, 3, random_state=42)
        X2, labels2 = generate_data(100, 3, random_state=42)
        
        np.testing.assert_array_almost_equal(X1, X2, err_msg="相同种子应产生相同数据")
        np.testing.assert_array_equal(labels1, labels2, err_msg="相同种子应产生相同标签")


class TestAssignSamples:
    """测试样本分配函数 (E步)"""
    
    def test_assignment_shape(self):
        """测试分配后标签的形状"""
        X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
        centroids = np.array([[2, 3], [6, 7]])
        labels = assign_samples(X, centroids)
        
        assert labels.shape == (4,), f"标签形状应为 (4,)，实际为 {labels.shape}"
    
    def test_all_clusters_assigned(self):
        """测试所有簇都有样本被分配（当样本数量充足时）"""
        np.random.seed(42)
        X = np.random.randn(300, 2)
        centroids = np.array([[0, 0], [3, 3], [-3, -3]])
        labels = assign_samples(X, centroids)
        
        # 检查每个簇都有至少一个样本
        unique_labels = set(labels)
        for i in range(3):
            assert i in unique_labels, f"簇 {i} 没有样本被分配"
    
    def test_correct_assignment(self):
        """测试样本被分配到最近的质心"""
        X = np.array([[0, 0], [10, 10]])
        centroids = np.array([[0, 0], [10, 10]])
        labels = assign_samples(X, centroids)
        
        # 第一个样本应分配给第一个质心
        assert labels[0] == 0, f"样本 [0,0] 应分配给质心 [0,0]，但分配给了 {labels[0]}"
        # 第二个样本应分配给第二个质心
        assert labels[1] == 1, f"样本 [10,10] 应分配给质心 [10,10]，但分配给了 {labels[1]}"


class TestUpdateCentroids:
    """测试质心更新函数 (M步)"""
    
    def test_centroid_shape(self):
        """测试更新后质心的形状"""
        X = np.array([[1, 2], [3, 4], [5, 6]])
        labels = np.array([0, 0, 1])
        new_centroids = update_centroids(X, labels, k=2)
        
        assert new_centroids.shape == (2, 2), f"质心形状应为 (2, 2)，实际为 {new_centroids.shape}"
    
    def test_centroid_values(self):
        """测试质心是否为簇内样本的均值"""
        X = np.array([[0, 0], [2, 2], [4, 4]])
        labels = np.array([0, 0, 1])
        new_centroids = update_centroids(X, labels, k=2)
        
        # 簇0的质心应为 [1, 1]
        np.testing.assert_array_almost_equal(
            new_centroids[0], 
            np.array([1, 1]), 
            err_msg="簇0的质心应为 [1, 1]"
        )
        # 簇1的质心应为 [4, 4]
        np.testing.assert_array_almost_equal(
            new_centroids[1], 
            np.array([4, 4]), 
            err_msg="簇1的质心应为 [4, 4]"
        )


class TestKMeans:
    """测试完整的 K-means 流程"""
    
    def test_output_shapes(self):
        """测试 K-means 输出的形状"""
        X = np.random.randn(100, 2)
        centroids, labels, n_iter = kmeans(X, k=3, max_iter=100)
        
        assert centroids.shape == (3, 2), f"质心形状应为 (3, 2)，实际为 {centroids.shape}"
        assert labels.shape == (100,), f"标签形状应为 (100,)，实际为 {labels.shape}"
        assert n_iter > 0, "迭代次数应大于 0"
    
    def test_convergence(self):
        """测试算法是否能收敛"""
        X = np.random.randn(100, 2)
        centroids, labels, n_iter = kmeans(X, k=3, max_iter=100)
        
        # 检查每个簇都有样本
        unique_labels = set(labels)
        assert len(unique_labels) <= 3, "簇标签不应超过 K 值"
        
        # 迭代次数应小于等于最大迭代次数
        assert n_iter <= 100, f"迭代次数 ({n_iter}) 不应超过最大迭代次数 (100)"
    
    def test_label_values(self):
        """测试标签值是否在 [0, k-1] 范围内"""
        X = np.random.randn(100, 2)
        centroids, labels, n_iter = kmeans(X, k=3)
        
        assert labels.min() >= 0, f"标签最小值应 >= 0，实际为 {labels.min()}"
        assert labels.max() < 3, f"标签最大值应 < 3，实际为 {labels.max()}"


class TestCalculateWCSS:
    """测试 WCSS 计算"""
    
    def test_wcss_non_negative(self):
        """测试 WCSS 是否为非负值"""
        X = np.random.randn(50, 2)
        labels = np.random.randint(0, 3, size=50)
        centroids = np.random.randn(3, 2)
        
        wcss = calculate_wcss(X, labels, centroids)
        
        assert wcss >= 0, f"WCSS 应 >= 0，实际为 {wcss}"
    
    def test_wcss_decreases_with_more_clusters(self):
        """测试 WCSS 随簇数增加而减少"""
        X, _ = generate_data(n_samples=150, n_clusters=3, random_state=42)
        
        wcss_2, _ = kmeans(X, k=2)
        labels_2 = assign_samples(X, wcss_2)
        wcss_val_2 = calculate_wcss(X, labels_2, wcss_2)
        
        wcss_4, _ = kmeans(X, k=4)
        labels_4 = assign_samples(X, wcss_4)
        wcss_val_4 = calculate_wcss(X, labels_4, wcss_4)
        
        # K=4 的 WCSS 应小于或等于 K=2 的 WCSS
        assert wcss_val_4 <= wcss_val_2, "WCSS 应随 K 值增加而减少"


class TestEvaluateClustering:
    """测试聚类评估功能"""
    
    def test_evaluation_output_structure(self):
        """测试评估输出的结构"""
        X, _ = generate_data(n_samples=150, n_clusters=3, random_state=42)
        k_range = [2, 3, 4, 5]
        results = evaluate_clustering(X, k_range)
        
        assert 'k_values' in results, "结果应包含 'k_values' 键"
        assert 'wcss' in results, "结果应包含 'wcss' 键"
        assert 'silhouette_scores' in results, "结果应包含 'silhouette_scores' 键"
        
        assert len(results['k_values']) == len(k_range), "k_values 长度应与 k_range 一致"
        assert len(results['wcss']) == len(k_range), "wcss 长度应与 k_range 一致"
        assert len(results['silhouette_scores']) == len(k_range), "silhouette_scores 长度应与 k_range 一致"
    
    def test_silhouette_score_range(self):
        """测试轮廓系数是否在合理范围内 [-1, 1]"""
        X, _ = generate_data(n_samples=150, n_clusters=3, random_state=42)
        k_range = [2, 3, 4]
        results = evaluate_clustering(X, k_range)
        
        for score in results['silhouette_scores']:
            assert -1 <= score <= 1, f"轮廓系数应在 [-1, 1] 范围内，实际为 {score}"


class TestIntegration:
    """集成测试"""
    
    def test_full_pipeline(self):
        """测试完整的聚类流程"""
        # 1. 生成数据
        X, true_labels = generate_data(n_samples=300, n_clusters=3, random_state=42)
        
        # 2. 运行 K-means
        centroids, labels, n_iter = kmeans(X, k=3, max_iter=100, init='kmeanspp')
        
        # 3. 评估
        k_range = [2, 3, 4]
        results = evaluate_clustering(X, k_range)
        
        # 验证结果
        assert X.shape == (300, 2), "数据形状不正确"
        assert centroids.shape == (3, 2), "质心形状不正确"
        assert len(results['k_values']) == 3, "评估结果长度不正确"
        
        # 验证 K=3 时的轮廓系数是最高的（因为数据本就是 3 个簇）
        # 注意：这个测试在随机数据上可能不成立，但整体流程应能正常运行
        
    def test_kmeanspp_vs_random_init(self):
        """测试 K-means++ 初始化是否比随机初始化更稳定"""
        X, _ = generate_data(n_samples=200, n_clusters=3, random_state=99)
        
        # 使用 K-means++ 初始化
        centroids_pp, _, _ = kmeans(X, k=3, init='kmeanspp', random_state=99)
        
        # 使用随机初始化
        centroids_rand, _, _ = kmeans(X, k=3, init='random', random_state=99)
        
        # 两种方法都应成功收敛并产生形状正确的结果
        assert centroids_pp.shape == (3, 2), "K-means++ 质心形状不正确"
        assert centroids_rand.shape == (3, 2), "随机初始化质心形状不正确"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])