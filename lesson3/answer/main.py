"""
分类评估指标实战 - 参考答案
实现完整的数据生成、模型训练、混淆矩阵计算、精确率/召回率/F1计算、ROC曲线绘制
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 创建输出目录
output_dir = 'output'
os.makedirs(output_dir, exist_ok=True)


def generate_dataset(random_state=42):
    """
    生成二分类数据集
    
    参数:
        random_state: 随机种子，保证可复现
    
    返回:
        X: 特征矩阵
        y: 标签向量
    """
    X, y = make_classification(
        n_samples=1000,
        n_features=20,
        n_informative=15,
        n_redundant=5,
        n_classes=2,
        random_state=random_state
    )
    print(f"数据集生成完成: {X.shape[0]} 样本, {X.shape[1]} 特征")
    return X, y


def split_dataset(X, y, test_size=0.2, random_state=42):
    """
    划分训练集和测试集
    
    参数:
        X: 特征矩阵
        y: 标签向量
        test_size: 测试集比例
        random_state: 随机种子
    
    返回:
        X_train, X_test, y_train, y_test
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    print(f"数据集划分完成: 训练集 {X_train.shape[0]} 样本, 测试集 {X_test.shape[0]} 样本")
    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train, random_state=42):
    """
    训练逻辑回归模型
    
    参数:
        X_train: 训练特征矩阵
        y_train: 训练标签向量
        random_state: 随机种子
    
    返回:
        model: 训练好的模型
    """
    model = LogisticRegression(random_state=random_state, max_iter=1000)
    model.fit(X_train, y_train)
    print("逻辑回归模型训练完成")
    return model


def calculate_confusion_matrix(y_true, y_pred):
    """
    计算混淆矩阵
    
    参数:
        y_true: 真实标签
        y_pred: 预测标签
    
    返回:
        cm: 混淆矩阵
    """
    cm = confusion_matrix(y_true, y_pred)
    print(f"混淆矩阵:\n{cm}")
    return cm


def plot_confusion_matrix(cm, save_path=None):
    """
    可视化混淆矩阵热力图，标注TP/FP/FN/TN
    
    参数:
        cm: 混淆矩阵
        save_path: 保存路径，如果为None则显示图像
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # 绘制热力图
    im = ax.imshow(cm, cmap='Blues')
    
    # 在每个单元格中标注数值和名称
    labels = [
        ['TN', 'FP'],
        ['FN', 'TP']
    ]
    
    for i in range(2):
        for j in range(2):
            text = ax.text(j, i, f"{cm[i, j]}\n({labels[i][j]})",
                          ha="center", va="center", color="black" if cm[i, j] < cm.max() / 2 else "white",
                          fontsize=14, fontweight='bold')
    
    # 添加颜色条
    plt.colorbar(im, ax=ax)
    
    # 设置标签
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(['0 (Negative)', '1 (Positive)'])
    ax.set_yticklabels(['0 (Negative)', '1 (Positive)'])
    
    ax.set_title('Confusion Matrix with TP/FP/FN/TN', fontsize=14)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"混淆矩阵图已保存至: {save_path}")
    
    plt.close()


def extract_metrics_from_cm(cm):
    """
    从混淆矩阵中提取TP、FP、FN、TN
    
    参数:
        cm: 混淆矩阵 (2x2)
    
    返回:
        TP, FP, FN, TN
    """
    # cm结构: [[TN, FP], [FN, TP]]
    TN = cm[0, 0]
    FP = cm[0, 1]
    FN = cm[1, 0]
    TP = cm[1, 1]
    return TP, FP, FN, TN


def calculate_precision(tp, fp):
    """
    计算精确率 (Precision)
    
    参数:
        tp: 真阳性
        fp: 假阳性
    
    返回:
        precision: 精确率
    """
    if tp + fp == 0:
        return 0.0
    precision = tp / (tp + fp)
    return precision


def calculate_recall(tp, fn):
    """
    计算召回率 (Recall)
    
    参数:
        tp: 真阳性
        fn: 假阴性
    
    返回:
        recall: 召回率
    """
    if tp + fn == 0:
        return 0.0
    recall = tp / (tp + fn)
    return recall


def calculate_f1_score(precision, recall):
    """
    计算F1分数
    
    参数:
        precision: 精确率
        recall: 召回率
    
    返回:
        f1: F1分数
    """
    if precision + recall == 0:
        return 0.0
    f1 = 2 * precision * recall / (precision + recall)
    return f1


def calculate_all_metrics(y_true, y_pred):
    """
    计算所有评估指标
    
    参数:
        y_true: 真实标签
        y_pred: 预测标签
    
    返回:
        metrics_dict: 包含各项指标的字典
    """
    # 计算混淆矩阵
    cm = calculate_confusion_matrix(y_true, y_pred)
    
    # 从混淆矩阵中提取四个指标
    TP, FP, FN, TN = extract_metrics_from_cm(cm)
    
    # 计算各项指标
    precision = calculate_precision(TP, FP)
    recall = calculate_recall(TP, FN)
    f1_score = calculate_f1_score(precision, recall)
    
    # 从sklearn获取结果用于对比
    report = classification_report(y_true, y_pred, output_dict=True)
    
    print("\n===== 手动计算结果 =====")
    print(f"TP (真阳性): {TP}")
    print(f"FP (假阳性): {FP}")
    print(f"FN (假阴性): {FN}")
    print(f"TN (真阴性): {TN}")
    print(f"精确率 (Precision): {precision:.4f}")
    print(f"召回率 (Recall): {recall:.4f}")
    print(f"F1分数 (F1 Score): {f1_score:.4f}")
    
    print("\n===== sklearn计算结果 (用于对比) =====")
    print(f"精确率: {report['1']['precision']:.4f}")
    print(f"召回率: {report['1']['recall']:.4f}")
    print(f"F1分数: {report['1']['f1-score']:.4f}")
    
    return {
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score,
        'tp': TP,
        'fp': FP,
        'fn': FN,
        'tn': TN
    }


def calculate_roc_curve(y_true, y_scores, save_path=None):
    """
    计算并绘制ROC曲线
    
    参数:
        y_true: 真实标签
        y_scores: 预测概率（正类的概率）
        save_path: 保存路径，如果为None则显示图像
    
    返回:
        fpr: 假阳性率
        tpr: 真阳性率
        thresholds: 阈值
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    auc_score = auc(fpr, tpr)
    
    print(f"\nAUC-ROC值: {auc_score:.4f}")
    
    # 绘制ROC曲线
    plot_roc_curve(fpr, tpr, auc_score, save_path)
    
    return fpr, tpr, thresholds


def plot_roc_curve(fpr, tpr, auc_score, save_path=None):
    """
    绘制ROC曲线
    
    参数:
        fpr: 假阳性率
        tpr: 真阳性率
        auc_score: AUC值
        save_path: 保存路径，如果为None则显示图像
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # 绘制ROC曲线
    ax.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC Curve (AUC = {auc_score:.4f})')
    
    # 绘制对角线（随机分类器）
    ax.plot([0, 1], [0, 1], 'r--', linewidth=1, label='Random Classifier')
    
    # 填充区域
    ax.fill_between(fpr, tpr, alpha=0.3)
    
    ax.set_xlabel('False Positive Rate (FPR)', fontsize=12)
    ax.set_ylabel('True Positive Rate (TPR)', fontsize=12)
    ax.set_title('ROC Curve', fontsize=14)
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"ROC曲线图已保存至: {save_path}")
    
    plt.close()


def main():
    """
    主函数：执行完整的分类评估流程
    """
    print("=" * 50)
    print("分类评估指标实战 - 参考答案")
    print("=" * 50)
    
    # Task 1: 生成数据集与训练模型
    print("\n[TASK 1] 生成数据集与训练模型...")
    X, y = generate_dataset(random_state=42)
    X_train, X_test, y_train, y_test = split_dataset(X, y, test_size=0.2, random_state=42)
    model = train_model(X_train, y_train, random_state=42)
    
    # Task 2: 计算并可视化混淆矩阵
    print("\n[TASK 2] 计算并可视化混淆矩阵...")
    y_pred = model.predict(X_test)
    cm = calculate_confusion_matrix(y_test, y_pred)
    plot_confusion_matrix(cm, save_path=os.path.join(output_dir, 'confusion_matrix.png'))
    
    # Task 3: 计算精确率、召回率、F1分数
    print("\n[TASK 3] 计算精确率、召回率、F1分数...")
    metrics = calculate_all_metrics(y_test, y_pred)
    
    # Task 4: 绘制ROC曲线并计算AUC
    print("\n[TASK 4] 绘制ROC曲线并计算AUC...")
    y_scores = model.predict_proba(X_test)[:, 1]  # 获取正类的预测概率
    fpr, tpr, thresholds = calculate_roc_curve(y_test, y_scores, 
                                                save_path=os.path.join(output_dir, 'roc_curve.png'))
    
    print("\n" + "=" * 50)
    print("所有任务完成！")
    print(f"可视化结果已保存至: {output_dir}/ 目录")
    print("=" * 50)


if __name__ == '__main__':
    main()