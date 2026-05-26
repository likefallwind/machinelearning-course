"""
分类评估指标实战 - 脚手架文件
本文件提供数据集生成、模型训练和评估指标计算的框架代码
学生需要根据TODO提示补全各个函数的具体实现
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report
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
    # TODO: 使用make_classification生成二分类数据集
    # 提示: n_samples=1000, n_features=20, n_informative=15, n_redundant=5
    #       n_classes=2, random_state=random_state
    pass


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
    # TODO: 使用train_test_split划分数据集
    pass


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
    # TODO: 创建并训练逻辑回归模型
    pass


def calculate_confusion_matrix(y_true, y_pred):
    """
    计算混淆矩阵
    
    参数:
        y_true: 真实标签
        y_pred: 预测标签
    
    返回:
        cm: 混淆矩阵
    """
    # TODO: 使用confusion_matrix计算混淆矩阵
    pass


def plot_confusion_matrix(cm, save_path=None):
    """
    可视化混淆矩阵热力图，标注TP/FP/FN/TN
    
    参数:
        cm: 混淆矩阵
        save_path: 保存路径，如果为None则显示图像
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # TODO: 使用imshow绘制热力图
    # 提示: 使用sklearn的ConfusionMatrixDisplay或手动绘制
    #       在每个单元格中标注TP、FP、FN、TN的位置
    
    # TODO: 添加颜色条和标签
    #       x轴标签: Predicted Label
    #       y轴标签: True Label
    #       类别标签: 0 (Negative), 1 (Positive)
    
    plt.colorbar(ax.imshow(cm, cmap='Blues'))
    
    # TODO: 在每个单元格中标注数值
    #       标注TP、FP、FN、TN位置
    
    # 设置标签
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(['0 (Negative)', '1 (Positive)'])
    ax.set_yticklabels(['0 (Negative)', '1 (Positive)'])
    
    ax.set_title('Confusion Matrix with TP/FP/FN/TN')
    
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
    # TODO: 从混淆矩阵中提取四个指标
    # cm结构: [[TN, FP], [FN, TP]]
    pass


def calculate_precision(tp, fp):
    """
    计算精确率 (Precision)
    
    参数:
        tp: 真阳性
        fp: 假阳性
    
    返回:
        precision: 精确率
    """
    # TODO: 计算精确率公式
    # 公式: precision = TP / (TP + FP)
    pass


def calculate_recall(tp, fn):
    """
    计算召回率 (Recall)
    
    参数:
        tp: 真阳性
        fn: 假阴性
    
    返回:
        recall: 召回率
    """
    # TODO: 计算召回率公式
    # 公式: recall = TP / (TP + FN)
    pass


def calculate_f1_score(precision, recall):
    """
    计算F1分数
    
    参数:
        precision: 精确率
        recall: 召回率
    
    返回:
        f1: F1分数
    """
    # TODO: 计算F1分数公式
    # 公式: F1 = 2 * precision * recall / (precision + recall)
    pass


def calculate_all_metrics(y_true, y_pred):
    """
    计算所有评估指标
    
    参数:
        y_true: 真实标签
        y_pred: 预测标签
    
    返回:
        metrics_dict: 包含各项指标的字典
    """
    # TODO: 计算精确率、召回率、F1分数
    # 先计算混淆矩阵，然后提取TP/FP/FN/TN
    # 最后计算各项指标
    
    # 从sklearn获取结果用于对比
    # report = classification_report(y_true, y_pred, output_dict=True)
    
    return {
        'precision': None,  # TODO: 填入计算的精确率
        'recall': None,      # TODO: 填入计算的召回率
        'f1_score': None,    # TODO: 填入计算的F1分数
        'tp': None,          # TODO: 填入TP
        'fp': None,          # TODO: 填入FP
        'fn': None,          # TODO: 填入FN
        'tn': None           # TODO: 填入TN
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
    from sklearn.metrics import roc_curve, auc
    
    # TODO: 使用roc_curve计算不同阈值下的FPR和TPR
    pass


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
    
    # TODO: 绘制ROC曲线
    # 绘制对角线（随机分类器）
    # 标注AUC值
    
    ax.set_xlabel('False Positive Rate (FPR)')
    ax.set_ylabel('True Positive Rate (TPR)')
    ax.set_title(f'ROC Curve (AUC = {auc_score:.4f})')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"ROC曲线图已保存至: {save_path}")
    
    plt.close()


def main():
    """
    主函数：执行完整的分类评估流程
    """
    print("=" * 50)
    print("分类评估指标实战 - 脚手架")
    print("=" * 50)
    
    # Task 1: 生成数据集与训练模型
    print("\n[TASK 1] 生成数据集与训练模型...")
    # TODO: 调用generate_dataset生成数据
    # TODO: 调用split_dataset划分数据集
    # TODO: 调用train_model训练模型
    
    # Task 2: 计算并可视化混淆矩阵
    print("\n[TASK 2] 计算并可视化混淆矩阵...")
    # TODO: 使用模型进行预测
    # TODO: 调用calculate_confusion_matrix计算混淆矩阵
    # TODO: 调用plot_confusion_matrix可视化混淆矩阵
    
    # Task 3: 计算精确率、召回率、F1分数
    print("\n[TASK 3] 计算精确率、召回率、F1分数...")
    # TODO: 调用calculate_all_metrics计算所有指标
    # TODO: 打印并对比sklearn的计算结果
    
    # Task 4: 绘制ROC曲线并计算AUC
    print("\n[TASK 4] 绘制ROC曲线并计算AUC...")
    # TODO: 获取模型的预测概率
    # TODO: 调用calculate_roc_curve计算ROC曲线数据
    # TODO: 计算AUC值
    # TODO: 调用plot_roc_curve绘制ROC曲线
    
    print("\n" + "=" * 50)
    print("所有任务完成！")
    print("=" * 50)


if __name__ == '__main__':
    main()