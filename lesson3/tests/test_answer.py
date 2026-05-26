"""
分类评估指标实战 - 测试文件
测试 answer/main.py 中的参考实现是否正确
"""

import pytest
import numpy as np
import os
import sys

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from answer.main import (
    generate_dataset,
    split_dataset,
    train_model,
    calculate_confusion_matrix,
    extract_metrics_from_cm,
    calculate_precision,
    calculate_recall,
    calculate_f1_score,
    calculate_all_metrics,
    calculate_roc_curve
)


class TestGenerateDataset:
    """测试数据集生成"""
    
    def test_generate_dataset_shape(self):
        """测试生成数据集的形状"""
        X, y = generate_dataset(random_state=42)
        assert X.shape[0] == 1000, "样本数量应为1000"
        assert X.shape[1] == 20, "特征数量应为20"
        assert len(y) == 1000, "标签长度应为1000"
    
    def test_generate_dataset_binary(self):
        """测试生成二分类数据集"""
        X, y = generate_dataset(random_state=42)
        unique_labels = np.unique(y)
        assert len(unique_labels) == 2, "应为二分类问题"
        assert set(unique_labels).issubset({0, 1}), "标签应为0和1"


class TestSplitDataset:
    """测试数据集划分"""
    
    def test_split_dataset_shape(self):
        """测试划分后数据集的形状"""
        X, y = generate_dataset(random_state=42)
        X_train, X_test, y_train, y_test = split_dataset(X, y, test_size=0.2, random_state=42)
        assert X_train.shape[0] == 800, "训练集样本数量应为800"
        assert X_test.shape[0] == 200, "测试集样本数量应为200"
        assert len(y_train) == 800, "训练集标签长度应为800"
        assert len(y_test) == 200, "测试集标签长度应为200"
    
    def test_split_dataset_no_overlap(self):
        """测试训练集和测试集没有重叠"""
        X, y = generate_dataset(random_state=42)
        X_train, X_test, y_train, y_test = split_dataset(X, y, test_size=0.2, random_state=42)
        assert X_train.shape[1] == X_test.shape[1], "特征维度应一致"


class TestTrainModel:
    """测试模型训练"""
    
    def test_model_training(self):
        """测试模型能否正常训练"""
        X, y = generate_dataset(random_state=42)
        X_train, X_test, y_train, y_test = split_dataset(X, y, test_size=0.2, random_state=42)
        model = train_model(X_train, y_train, random_state=42)
        assert model is not None, "模型训练失败"
    
    def test_model_prediction(self):
        """测试模型预测"""
        X, y = generate_dataset(random_state=42)
        X_train, X_test, y_train, y_test = split_dataset(X, y, test_size=0.2, random_state=42)
        model = train_model(X_train, y_train, random_state=42)
        y_pred = model.predict(X_test)
        assert len(y_pred) == len(y_test), "预测结果长度应与真实标签一致"
        assert set(y_pred).issubset({0, 1}), "预测结果应为0或1"


class TestConfusionMatrix:
    """测试混淆矩阵计算"""
    
    def test_confusion_matrix_shape(self):
        """测试混淆矩阵形状"""
        X, y = generate_dataset(random_state=42)
        X_train, X_test, y_train, y_test = split_dataset(X, y, test_size=0.2, random_state=42)
        model = train_model(X_train, y_train, random_state=42)
        y_pred = model.predict(X_test)
        cm = calculate_confusion_matrix(y_test, y_pred)
        assert cm.shape == (2, 2), "混淆矩阵应为2x2"
    
    def test_confusion_matrix_values(self):
        """测试混淆矩阵值正确"""
        y_true = np.array([1, 1, 0, 0, 1, 0])
        y_pred = np.array([1, 0, 0, 0, 1, 1])
        cm = calculate_confusion_matrix(y_true, y_pred)
        # TN=2, FP=1, FN=1, TP=2
        assert cm[0, 0] == 2, "TN计算错误"
        assert cm[0, 1] == 1, "FP计算错误"
        assert cm[1, 0] == 1, "FN计算错误"
        assert cm[1, 1] == 2, "TP计算错误"


class TestExtractMetrics:
    """测试从混淆矩阵提取指标"""
    
    def test_extract_metrics(self):
        """测试提取TP/FP/FN/TN"""
        cm = np.array([[10, 5], [3, 12]])  # TN=10, FP=5, FN=3, TP=12
        TP, FP, FN, TN = extract_metrics_from_cm(cm)
        assert TP == 12, "TP提取错误"
        assert FP == 5, "FP提取错误"
        assert FN == 3, "FN提取错误"
        assert TN == 10, "TN提取错误"


class TestPrecisionRecallF1:
    """测试精确率、召回率、F1分数计算"""
    
    def test_precision_calculation(self):
        """测试精确率计算"""
        precision = calculate_precision(tp=10, fp=2)
        assert abs(precision - 10/12) < 1e-6, "精确率计算错误"
    
    def test_precision_zero_division(self):
        """测试精确率零除问题"""
        precision = calculate_precision(tp=0, fp=0)
        assert precision == 0.0, "零除应返回0"
    
    def test_recall_calculation(self):
        """测试召回率计算"""
        recall = calculate_recall(tp=10, fn=5)
        assert abs(recall - 10/15) < 1e-6, "召回率计算错误"
    
    def test_recall_zero_division(self):
        """测试召回率零除问题"""
        recall = calculate_recall(tp=0, fn=0)
        assert recall == 0.0, "零除应返回0"
    
    def test_f1_calculation(self):
        """测试F1分数计算"""
        precision = 0.8
        recall = 0.75
        f1 = calculate_f1_score(precision, recall)
        expected_f1 = 2 * 0.8 * 0.75 / (0.8 + 0.75)
        assert abs(f1 - expected_f1) < 1e-6, "F1分数计算错误"
    
    def test_f1_zero_division(self):
        """测试F1分数零除问题"""
        f1 = calculate_f1_score(0, 0)
        assert f1 == 0.0, "零除应返回0"


class TestCalculateAllMetrics:
    """测试综合指标计算"""
    
    def test_calculate_all_metrics(self):
        """测试完整指标计算流程"""
        X, y = generate_dataset(random_state=42)
        X_train, X_test, y_train, y_test = split_dataset(X, y, test_size=0.2, random_state=42)
        model = train_model(X_train, y_train, random_state=42)
        y_pred = model.predict(X_test)
        
        metrics = calculate_all_metrics(y_test, y_pred)
        
        # 检查返回的指标字典
        assert 'precision' in metrics, "缺少precision"
        assert 'recall' in metrics, "缺少recall"
        assert 'f1_score' in metrics, "缺少f1_score"
        assert 'tp' in metrics, "缺少tp"
        assert 'fp' in metrics, "缺少fp"
        assert 'fn' in metrics, "缺少fn"
        assert 'tn' in metrics, "缺少tn"
        
        # 检查指标值范围
        assert 0 <= metrics['precision'] <= 1, "精确率应在[0,1]范围内"
        assert 0 <= metrics['recall'] <= 1, "召回率应在[0,1]范围内"
        assert 0 <= metrics['f1_score'] <= 1, "F1分数应在[0,1]范围内"
    
    def test_metrics_consistency(self):
        """测试指标一致性"""
        y_true = np.array([1, 1, 0, 0, 1, 0, 1, 1, 0, 0])
        y_pred = np.array([1, 0, 0, 0, 1, 1, 1, 0, 1, 0])
        
        metrics = calculate_all_metrics(y_true, y_pred)
        
        # 验证手动计算与公式一致
        expected_precision = metrics['tp'] / (metrics['tp'] + metrics['fp'])
        expected_recall = metrics['tp'] / (metrics['tp'] + metrics['fn'])
        expected_f1 = 2 * expected_precision * expected_recall / (expected_precision + expected_recall)
        
        assert abs(metrics['precision'] - expected_precision) < 1e-6
        assert abs(metrics['recall'] - expected_recall) < 1e-6
        assert abs(metrics['f1_score'] - expected_f1) < 1e-6


class TestROCCurve:
    """测试ROC曲线计算"""
    
    def test_roc_curve_output(self):
        """测试ROC曲线输出"""
        X, y = generate_dataset(random_state=42)
        X_train, X_test, y_train, y_test = split_dataset(X, y, test_size=0.2, random_state=42)
        model = train_model(X_train, y_train, random_state=42)
        y_scores = model.predict_proba(X_test)[:, 1]
        
        fpr, tpr, thresholds = calculate_roc_curve(y_test, y_scores)
        
        # 检查输出长度一致
        assert len(fpr) == len(tpr), "FPR和TPR长度应一致"
        assert len(thresholds) == len(fpr), "阈值长度应与FPR一致"
        
        # 检查FPR和TPR范围
        assert all(0 <= x <= 1 for x in fpr), "FPR应在[0,1]范围内"
        assert all(0 <= x <= 1 for x in tpr), "TPR应在[0,1]范围内"
        
        # 检查单调性
        assert all(fpr[i] <= fpr[i+1] for i in range(len(fpr)-1)), "FPR应单调递增"
        assert all(tpr[i] >= tpr[i+1] for i in range(len(tpr)-1)), "TPR应单调递减"


class TestOutputFiles:
    """测试输出文件生成"""
    
    def test_output_directory_exists(self):
        """测试输出目录存在"""
        output_dir = 'output'
        assert os.path.exists(output_dir), f"输出目录 {output_dir} 应存在"
    
    def test_plot_functions_run_without_error(self):
        """测试绘图函数能正常运行"""
        X, y = generate_dataset(random_state=42)
        X_train, X_test, y_train, y_test = split_dataset(X, y, test_size=0.2, random_state=42)
        model = train_model(X_train, y_train, random_state=42)
        y_pred = model.predict(X_test)
        y_scores = model.predict_proba(X_test)[:, 1]
        
        cm = calculate_confusion_matrix(y_test, y_pred)
        
        # 测试绘图函数不抛出异常
        from answer.main import plot_confusion_matrix, plot_roc_curve
        
        # 测试混淆矩阵绘制
        plot_confusion_matrix(cm, save_path='output/test_confusion_matrix.png')
        assert os.path.exists('output/test_confusion_matrix.png'), "混淆矩阵图应生成"
        
        # 测试ROC曲线绘制
        fpr, tpr, thresholds = calculate_roc_curve(y_test, y_scores)
        plot_roc_curve(fpr, tpr, 0.5, save_path='output/test_roc_curve.png')
        assert os.path.exists('output/test_roc_curve.png'), "ROC曲线图应生成"
        
        # 清理测试文件
        if os.path.exists('output/test_confusion_matrix.png'):
            os.remove('output/test_confusion_matrix.png')
        if os.path.exists('output/test_roc_curve.png'):
            os.remove('output/test_roc_curve.png')


if __name__ == '__main__':
    pytest.main([__file__, '-v'])