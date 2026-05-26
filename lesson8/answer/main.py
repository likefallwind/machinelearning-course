"""
K-means 聚类算法实战 - 参考答案

本文件实现了 K-means 聚类算法的完整流程，包括：
- 数据生成
- E步（样本分配）
- M步（质心更新）
- K-means++ 初始化
- 肘部法和轮廓系数评估
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score


def generate_data(n_samples, n_clusters, random_state=42):
    """
    生成带 n_clusters 个簇的二维合成数据。

    参数:
        n_samples (int): 总样本数
        n_clusters (int): 簇的数量
        random_state (int): 随机种子

    返回:
        X (np.ndarray): 形状为 (n_samples, 2) 的特征矩阵
        true_labels (np.ndarray): 形状为 (n_samples,) 的真实标签（用于可视化）
    """
    np.random.seed(random_state)
    X = []
    labels = []
    
    # 定义每个簇的中心和标准差
    centers = {
        0: (2.0, 2.0),
        1: (8.0, 8.0),
        2: (5.0, 1.0)
    }
    stds = [0.5, 0.8, 0.6]
    
    samples_per_cluster = n_samples // n_clusters
    
    for i in range(n_clusters):
        # 生成该簇的样本
        center = centers[i]
        # 使用 np.random.normal 生成该簇的样本
        x1 = np.random.normal(center[0], stds[i], samples_per_cluster)
        x2 = np.random.normal(center[1], stds[i], samples_per_cluster)
        
        # 将样本添加到列表
        for j in range(samples_per_cluster):
            X.append([x1[j], x2[j]])
            labels.append(i)
    
    X = np.array(X)
    labels = np.array(labels)
    return X, labels


def assign_samples(X, centroids):
    """
    E步：根据当前质心分配样本到最近的簇。

    参数:
        X (np.ndarray): 形状为 (n_samples, 2) 的特征矩阵
        centroids (np.ndarray): 形状为 (k, 2) 的质心矩阵

    返回:
        labels (np.ndarray): 形状为 (n_samples,) 的簇标签
    """
    n_samples = X.shape[0]
    k = centroids.shape[0]
    labels = np.zeros(n_samples, dtype=int)
    
    for i in range(n_samples):
        # 计算样本 i 到所有质心的欧氏距离
        distances = np.zeros(k)
        for j in range(k):
            # 计算样本 X[i] 到质心 centroids[j] 的欧氏距离
            distances[j] = np.linalg.norm(X[i] - centroids[j])
        
        # 将样本分配给距离最近的质心
        labels[i] = np.argmin(distances)
    
    return labels


def update_centroids(X, labels, k):
    """
    M步：根据当前簇划分更新质心为簇内样本的均值。

    参数:
        X (np.ndarray): 形状为 (n_samples, 2) 的特征矩阵
        labels (np.ndarray): 形状为 (n_samples,) 的簇标签
        k (int): 簇的数量

    返回:
        new_centroids (np.ndarray): 形状为 (k, 2) 的新质心矩阵
    """
    n_features = X.shape[1]
    new_centroids = np.zeros((k, n_features))
    
    for i in range(k):
        # 找到属于簇 i 的所有样本
        cluster_mask = labels == i
        cluster_samples = X[cluster_mask]
        
        if len(cluster_samples) > 0:
            # 计算该簇样本的均值作为新质心
            new_centroids[i] = np.mean(cluster_samples, axis=0)
        else:
            # 如果簇为空，随机选择一个样本作为质心
            new_centroids[i] = X[np.random.randint(0, X.shape[0])]
    
    return new_centroids


def initialize_centroids_kmeanspp(X, k, random_state=42):
    """
    K-means++ 初始化策略：
    1. 随机选择一个样本作为第一个质心
    2. 对于每个剩余质心，选择距离现有质心最远的样本

    参数:
        X (np.ndarray): 形状为 (n_samples, 2) 的特征矩阵
        k (int): 簇的数量
        random_state (int): 随机种子

    返回:
        centroids (np.ndarray): 形状为 (k, 2) 的初始质心
    """
    np.random.seed(random_state)
    n_samples = X.shape[0]
    centroids = np.zeros((k, X.shape[1]))
    
    # 步骤1：随机选择第一个质心
    first_idx = np.random.randint(0, n_samples)
    centroids[0] = X[first_idx]
    
    # 步骤2：选择剩余 k-1 个质心
    for i in range(1, k):
        distances = np.zeros(n_samples)
        
        for j in range(n_samples):
            # 计算样本 j 到所有已选质心的最小距离
            min_dist = np.inf
            for c in range(i):
                dist = np.linalg.norm(X[j] - centroids[c])
                if dist < min_dist:
                    min_dist = dist
            distances[j] = min_dist
        
        # 选择距离最大的样本作为下一个质心
        centroids[i] = X[np.argmax(distances)]
    
    return centroids


def kmeans(X, k, max_iter=100, tol=1e-4, init='kmeanspp', random_state=42):
    """
    完整的 K-means 迭代流程。

    参数:
        X (np.ndarray): 形状为 (n_samples, 2) 的特征矩阵
        k (int): 簇的数量
        max_iter (int): 最大迭代次数
        tol (float): 收敛阈值（质心变化小于此值时停止）
        init (str): 初始化方式，'random' 或 'kmeanspp'
        random_state (int): 随机种子

    返回:
        centroids (np.ndarray): 最终质心
        labels (np.ndarray): 簇标签
        n_iter (int): 迭代次数
    """
    # 初始化质心
    if init == 'kmeanspp':
        centroids = initialize_centroids_kmeanspp(X, k, random_state)
    else:
        np.random.seed(random_state)
        indices = np.random.choice(X.shape[0], k, replace=False)
        centroids = X[indices]
    
    n_iter = 0
    for iteration in range(max_iter):
        # E步：分配样本到最近质心
        labels = assign_samples(X, centroids)
        
        # M步：更新质心
        new_centroids = update_centroids(X, labels, k)
        
        # 检查收敛：质心变化是否小于阈值
        centroid_shift = np.linalg.norm(new_centroids - centroids)
        
        # 更新质心
        centroids = new_centroids
        
        # 如果质心变化小于阈值，提前停止
        if centroid_shift < tol:
            break
        
        n_iter += 1
    
    return centroids, labels, n_iter


def calculate_wcss(X, labels, centroids):
    """
    计算组内平方和（Within-Cluster Sum of Squares, WCSS）。

    参数:
        X (np.ndarray): 形状为 (n_samples, 2) 的特征矩阵
        labels (np.ndarray): 形状为 (n_samples,) 的簇标签
        centroids (np.ndarray): 形状为 (k, 2) 的质心矩阵

    返回:
        wcss (float): WCSS 值
    """
    wcss = 0.0
    k = centroids.shape[0]
    
    for i in range(k):
        # 找到属于簇 i 的所有样本
        cluster_mask = labels == i
        cluster_samples = X[cluster_mask]
        
        # 计算簇内样本到质心的平方距离之和
        for sample in cluster_samples:
            wcss += np.linalg.norm(sample - centroids[i]) ** 2
    
    return wcss


def evaluate_clustering(X, k_range):
    """
    使用肘部法和轮廓系数评估不同 K 值的聚类效果。

    参数:
        X (np.ndarray): 形状为 (n_samples, 2) 的特征矩阵
        k_range (list): 要测试的 K 值列表

    返回:
        results (dict): 包含 'k_values', 'wcss', 'silhouette_scores' 的字典
    """
    results = {
        'k_values': k_range,
        'wcss': [],
        'silhouette_scores': []
    }
    
    for k in k_range:
        # 运行 K-means
        centroids, labels, n_iter = kmeans(X, k, max_iter=100, init='kmeanspp', random_state=42)
        
        # 计算 WCSS
        wcss = calculate_wcss(X, labels, centroids)
        results['wcss'].append(wcss)
        
        # 计算轮廓系数
        # 注意：当所有样本都在一个簇中时，轮廓系数为 0
        # 但这里 K 值从 2 开始，所以不会有这种情况
        silhouette = silhouette_score(X, labels)
        results['silhouette_scores'].append(silhouette)
    
    return results


def plot_results(X, labels, centroids, k, filename='clustering_result.png'):
    """
    可视化聚类结果。

    参数:
        X (np.ndarray): 形状为 (n_samples, 2) 的特征矩阵
        labels (np.ndarray): 簇标签
        centroids (np.ndarray): 质心
        k (int): 簇数量
        filename (str): 保存文件名
    """
    plt.figure(figsize=(10, 6))
    
    # 绘制样本点，按簇着色
    colors = ['red', 'blue', 'green', 'purple', 'orange', 'cyan']
    for i in range(k):
        cluster_mask = labels == i
        plt.scatter(X[cluster_mask, 0], X[cluster_mask, 1], 
                   c=colors[i % len(colors)], alpha=0.6, label=f'簇 {i}')
    
    # 绘制质心
    plt.scatter(centroids[:, 0], centroids[:, 1], 
               c='black', marker='X', s=200, label='质心')
    
    plt.xlabel('特征 1')
    plt.ylabel('特征 2')
    plt.title(f'K-means 聚类结果 (K={k})')
    plt.legend()
    plt.grid(True)
    plt.savefig(filename)
    plt.close()
    print(f"聚类结果图已保存为 {filename}")


def plot_evaluation(results, filename='evaluation_result.png'):
    """
    绘制评估曲线（肘部法和轮廓系数）。

    参数:
        results (dict): 包含 'k_values', 'wcss', 'silhouette_scores' 的字典
        filename (str): 保存文件名
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # 肘部法曲线
    ax1.plot(results['k_values'], results['wcss'], 'bo-')
    ax1.set_xlabel('K 值')
    ax1.set_ylabel('WCSS (组内平方和)')
    ax1.set_title('肘部法 (Elbow Method)')
    ax1.grid(True)
    
    # 轮廓系数曲线
    ax2.plot(results['k_values'], results['silhouette_scores'], 'ro-')
    ax2.set_xlabel('K 值')
    ax2.set_ylabel('轮廓系数 (Silhouette Score)')
    ax2.set_title('轮廓系数评估')
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f"评估曲线图已保存为 {filename}")


if __name__ == '__main__':
    # 示例运行
    print("=" * 50)
    print("K-means 聚类算法实战")
    print("=" * 50)
    
    # 1. 生成数据
    print("\n【Task 1】生成带 3 个簇的二维合成数据...")
    X, true_labels = generate_data(n_samples=300, n_clusters=3)
    print(f"数据形状: {X.shape}")
    
    # 2. 运行 K-means（使用 K-means++ 初始化）
    print("\n【Task 2-4】运行 K-means 聚类...")
    centroids, labels, n_iter = kmeans(X, k=3, max_iter=100, init='kmeanspp')
    print(f"迭代次数: {n_iter}")
    print(f"质心坐标:\n{centroids}")
    
    # 3. 评估聚类质量
    print("\n【Task 5】评估不同 K 值的聚类效果...")
    k_range = [2, 3, 4, 5, 6]
    results = evaluate_clustering(X, k_range)
    
    print("\n评估结果:")
    print("-" * 40)
    print(f"{'K值':<6} {'WCSS':<12} {'轮廓系数':<10}")
    print("-" * 40)
    for i, k in enumerate(results['k_values']):
        print(f"{k:<6} {results['wcss'][i]:<12.2f} {results['silhouette_scores'][i]:<10.4f}")
    
    # 4. 可视化结果
    print("\n生成可视化图表...")
    plot_results(X, labels, centroids, k=3, filename='src/clustering_result.png')
    plot_evaluation(results, filename='src/evaluation_result.png')
    
    print("\n" + "=" * 50)
    print("聚类任务完成！")
    print("=" * 50)