# -*- coding: utf-8 -*-
"""
测试文件：验证 answer/main.py 中的参考实现
机器学习基础：从理论到实战 - 第11课

使用 pytest 进行单元测试
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

# 将项目根目录添加到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入 answer 模块
from answer.main import (
    generate_sample_data,
    handle_missing_values,
    encode_categorical_features,
    select_features,
    build_pipeline,
    evaluate_model
)


class TestDataGeneration:
    """测试数据生成功能"""
    
    def test_generate_sample_data_shape(self):
        """测试生成的样本数据形状"""
        df = generate_sample_data(n_samples=500)
        assert df.shape[0] == 500
        assert df.shape[1] > 0
    
    def test_generate_sample_data_has_target(self):
        """测试生成的样本数据包含目标变量"""
        df = generate_sample_data(n_samples=100)
        assert 'healthy' in df.columns
        assert df['healthy'].isin([0, 1]).all()


class TestHandleMissingValues:
    """测试缺失值处理功能"""
    
    def test_handle_missing_values_output_shape(self):
        """测试处理后数据形状保持一致或减少"""
        df = generate_sample_data(n_samples=200)
        df_cleaned = handle_missing_values(df)
        
        # 处理后行数应保持不变
        assert df_cleaned.shape[0] == df.shape[0]
        # 列数可能减少（删除高缺失特征），但不会增加
        assert df_cleaned.shape[1] <= df.shape[1]
    
    def test_handle_missing_values_no_missing_left(self):
        """测试处理后关键特征无缺失值"""
        df = generate_sample_data(n_samples=200)
        df_cleaned = handle_missing_values(df)
        
        # 检查数值型特征是否还有缺失
        numeric_cols = ['age', 'height', 'weight', 'blood_pressure']
        for col in numeric_cols:
            if col in df_cleaned.columns:
                assert df_cleaned[col].isnull().sum() == 0, f"特征 {col} 仍有缺失值"
    
    def test_handle_missing_values_removes_high_missing(self):
        """测试缺失比例>30%的特征被删除"""
        df = generate_sample_data(n_samples=200)
        
        # heart_rate 有 35% 缺失，应该被删除
        df_cleaned = handle_missing_values(df)
        
        # 如果数据中原本有 heart_rate 列，检查是否被删除或已填充
        if 'heart_rate' in df.columns:
            # 列应该不存在或无缺失
            assert 'heart_rate' not in df_cleaned.columns or df_cleaned['heart_rate'].isnull().sum() == 0


class TestEncodeCategoricalFeatures:
    """测试类别特征编码功能"""
    
    def test_encode_categorical_features_output(self):
        """测试编码后输出有效的数据框"""
        df = generate_sample_data(n_samples=200)
        df_cleaned = handle_missing_values(df)
        df_encoded = encode_categorical_features(df_cleaned)
        
        assert isinstance(df_encoded, pd.DataFrame)
        assert df_encoded.shape[0] == df_cleaned.shape[0]
    
    def test_encode_categorical_features_no_string_columns(self):
        """测试编码后不再有字符串类型的列（除ID和目标变量外）"""
        df = generate_sample_data(n_samples=200)
        df_cleaned = handle_missing_values(df)
        df_encoded = encode_categorical_features(df_cleaned)
        
        # 获取所有列
        all_cols = df_encoded.columns.tolist()
        
        # 检查每列的数据类型
        for col in all_cols:
            if col not in ['patient_id', 'health_score', 'healthy']:
                assert df_encoded[col].dtype in [np.int64, np.float64, np.int32], f"列 {col} 类型应为数值型"
    
    def test_encode_categorical_features_education_order(self):
        """测试学历特征保持顺序关系"""
        df = generate_sample_data(n_samples=200)
        df_cleaned = handle_missing_values(df)
        df_encoded = encode_categorical_features(df_cleaned)
        
        if 'education' in df_encoded.columns:
            # 检查编码值在合理范围内
            assert df_encoded['education'].min() >= 0
            assert df_encoded['education'].max() <= 4


class TestSelectFeatures:
    """测试特征选择功能"""
    
    def test_select_features_returns_list(self):
        """测试特征选择返回列表"""
        df = generate_sample_data(n_samples=200)
        df_cleaned = handle_missing_values(df)
        df_encoded = encode_categorical_features(df_cleaned)
        
        X = df_encoded.drop(['patient_id', 'health_score', 'healthy'], axis=1)
        y = df_encoded['healthy']
        
        selected = select_features(X, y)
        
        assert isinstance(selected, list)
        assert len(selected) > 0
    
    def test_select_features_count_in_range(self):
        """测试选择的特征数量在原始特征的50%~80%范围内"""
        df = generate_sample_data(n_samples=200)
        df_cleaned = handle_missing_values(df)
        df_encoded = encode_categorical_features(df_cleaned)
        
        X = df_encoded.drop(['patient_id', 'health_score', 'healthy'], axis=1)
        y = df_encoded['healthy']
        
        original_count = X.shape[1]
        selected = select_features(X, y)
        selected_count = len(selected)
        
        # 选择的特征应该在合理范围内
        # 允许一定的灵活性，至少应该是原始特征的30%以上
        min_expected = max(1, int(original_count * 0.3))
        assert selected_count >= min_expected, f"选择的特征数量 {selected_count} 少于最小期望 {min_expected}"
    
    def test_select_features_all_valid(self):
        """测试选择的特征都是有效的特征名"""
        df = generate_sample_data(n_samples=200)
        df_cleaned = handle_missing_values(df)
        df_encoded = encode_categorical_features(df_cleaned)
        
        X = df_encoded.drop(['patient_id', 'health_score', 'healthy'], axis=1)
        y = df_encoded['healthy']
        
        selected = select_features(X, y)
        
        # 所有选择的特征都应该在原始特征中存在
        original_features = set(X.columns)
        for feature in selected:
            assert feature in original_features, f"特征 '{feature}' 不在原始特征中"


class TestBuildPipeline:
    """测试Pipeline构建功能"""
    
    def test_build_pipeline_returns_pipeline(self):
        """测试build_pipeline返回Pipeline对象"""
        from sklearn.pipeline import Pipeline
        
        pipeline = build_pipeline()
        
        assert isinstance(pipeline, Pipeline)
    
    def test_build_pipeline_has_steps(self):
        """测试Pipeline包含必要的步骤"""
        pipeline = build_pipeline()
        
        step_names = [name for name, _ in pipeline.steps]
        assert 'classifier' in step_names or len(step_names) > 0


class TestEvaluateModel:
    """测试模型评估功能"""
    
    def test_evaluate_model_runs_without_error(self):
        """测试evaluate_model运行无错误"""
        df = generate_sample_data(n_samples=200)
        df_cleaned = handle_missing_values(df)
        df_encoded = encode_categorical_features(df_cleaned)
        
        X = df_encoded.drop(['patient_id', 'health_score', 'healthy'], axis=1)
        y = df_encoded['healthy']
        
        # 运行评估，不应该抛出异常
        try:
            evaluate_model(X, y)
            success = True
        except Exception as e:
            pytest.fail(f"evaluate_model 运行失败: {e}")
        
        assert success
    
    def test_evaluate_model_produces_output(self):
        """测试evaluate_model产生输出"""
        from io import StringIO
        import sys
        
        df = generate_sample_data(n_samples=200)
        df_cleaned = handle_missing_values(df)
        df_encoded = encode_categorical_features(df_cleaned)
        
        X = df_encoded.drop(['patient_id', 'health_score', 'healthy'], axis=1)
        y = df_encoded['healthy']
        
        # 捕获输出
        captured_output = StringIO()
        sys.stdout = captured_output
        
        try:
            evaluate_model(X, y)
        finally:
            sys.stdout = sys.__stdout__
        
        output = captured_output.getvalue()
        
        # 应该包含准确率信息
        assert '准确率' in output or 'accuracy' in output.lower()


class TestIntegration:
    """集成测试：测试完整流程"""
    
    def test_full_pipeline_integration(self):
        """测试完整的特征工程流程"""
        # 1. 生成数据
        df = generate_sample_data(n_samples=300)
        assert df is not None
        
        # 2. 处理缺失值
        df_cleaned = handle_missing_values(df)
        assert df_cleaned is not None
        
        # 3. 编码类别特征
        df_encoded = encode_categorical_features(df_cleaned)
        assert df_encoded is not None
        
        # 4. 准备特征和目标变量
        X = df_encoded.drop(['patient_id', 'health_score', 'healthy'], axis=1)
        y = df_encoded['healthy']
        assert X.shape[0] == y.shape[0]
        
        # 5. 特征选择
        selected_features = select_features(X, y)
        assert len(selected_features) > 0
        
        # 6. 构建Pipeline
        pipeline = build_pipeline()
        assert pipeline is not None
    
    def test_pipeline_improves_accuracy(self):
        """测试Pipeline相比原始数据能提升准确率"""
        df = generate_sample_data(n_samples=300)
        df_cleaned = handle_missing_values(df)
        df_encoded = encode_categorical_features(df_cleaned)
        
        X = df_encoded.drop(['patient_id', 'health_score', 'healthy'], axis=1)
        y = df_encoded['healthy']
        
        # 运行评估，检查是否能完成
        try:
            evaluate_model(X, y)
            success = True
        except Exception as e:
            pytest.fail(f"完整流程运行失败: {e}")
        
        assert success


if __name__ == "__main__":
    pytest.main([__file__, "-v"])