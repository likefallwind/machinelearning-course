"""
端到端房价预测项目 - 测试文件
验证参考答案的正确性
"""

import pytest
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os
import sys

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from answer.main import (
    load_data, explore_data, preprocess_data, 
    train_and_evaluate, save_and_predict
)


class TestLoadData:
    """测试数据加载功能"""
    
    def test_load_data_returns_dataframe(self):
        """测试load_data返回DataFrame类型"""
        df = load_data()
        assert isinstance(df, pd.DataFrame), "load_data应返回DataFrame类型"
    
    def test_load_data_has_required_columns(self):
        """测试数据包含必要的列"""
        df = load_data()
        # 检查数据列数不少于2列（特征和标签）
        assert len(df.columns) >= 2, "数据应至少包含2列（特征和标签）"
    
    def test_load_data_not_empty(self):
        """测试数据不为空"""
        df = load_data()
        assert len(df) > 0, "数据集不应为空"


class TestPreprocessData:
    """测试数据预处理功能"""
    
    def test_preprocess_returns_correct_types(self):
        """测试预处理返回正确的类型"""
        df = load_data()
        result = preprocess_data(df)
        
        assert len(result) == 5, "预处理应返回5个元素"
        X_train, X_test, y_train, y_test, scaler = result
        
        assert isinstance(X_train, np.ndarray), "X_train应为numpy数组"
        assert isinstance(X_test, np.ndarray), "X_test应为numpy数组"
        assert isinstance(y_train, np.ndarray), "y_train应为numpy数组"
        assert isinstance(y_test, np.ndarray), "y_test应为numpy数组"
        assert isinstance(scaler, StandardScaler), "scaler应为StandardScaler实例"
    
    def test_preprocess_train_test_split_ratio(self):
        """测试训练集和测试集的划分比例"""
        df = load_data()
        X_train, X_test, y_train, y_test, scaler = preprocess_data(df)
        
        # 默认test_size=0.2，所以训练集约占80%
        train_ratio = len(X_train) / (len(X_train) + len(X_test))
        assert 0.7 <= train_ratio <= 0.9, "训练集比例应在70%-90%之间"
    
    def test_preprocess_handles_missing_values(self):
        """测试预处理处理缺失值"""
        # 创建包含缺失值的数据
        df = load_data()
        # 随机添加一些缺失值
        df_with_missing = df.copy()
        if len(df_with_missing) > 10:
            df_with_missing.iloc[1:5, 0] = np.nan
        
        X_train, X_test, y_train, y_test, scaler = preprocess_data(df_with_missing)
        
        # 检查处理后没有缺失值
        assert not np.isnan(X_train).any(), "处理后X_train不应包含缺失值"
        assert not np.isnan(X_test).any(), "处理后X_test不应包含缺失值"


class TestModelTraining:
    """测试模型训练功能"""
    
    def test_train_and_evaluate_returns_dict(self):
        """测试训练返回字典类型"""
        df = load_data()
        X_train, X_test, y_train, y_test, scaler = preprocess_data(df)
        
        results = train_and_evaluate(X_train, X_test, y_train, y_test)
        
        assert isinstance(results, dict), "结果应为字典类型"
    
    def test_train_and_evaluate_has_multiple_models(self):
        """测试训练了多个模型"""
        df = load_data()
        X_train, X_test, y_train, y_test, scaler = preprocess_data(df)
        
        results = train_and_evaluate(X_train, X_test, y_train, y_test)
        
        # 至少应包含3个模型
        assert len(results) >= 3, "应至少训练3个模型"
    
    def test_train_results_contain_metrics(self):
        """测试结果包含评估指标"""
        df = load_data()
        X_train, X_test, y_train, y_test, scaler = preprocess_data(df)
        
        results = train_and_evaluate(X_train, X_test, y_train, y_test)
        
        for model_name, model_result in results.items():
            assert 'model' in model_result, f"{model_name}应包含model字段"
            assert 'rmse' in model_result, f"{model_name}应包含rmse字段"
            assert 'r2' in model_result, f"{model_name}应包含r2字段"
            assert 'predictions' in model_result, f"{model_name}应包含predictions字段"
    
    def test_model_performance_rmse(self):
        """测试模型RMSE在合理范围内"""
        df = load_data()
        X_train, X_test, y_train, y_test, scaler = preprocess_data(df)
        
        results = train_and_evaluate(X_train, X_test, y_train, y_test)
        
        for model_name, model_result in results.items():
            rmse = model_result['rmse']
            assert rmse >= 0, f"{model_name}的RMSE应大于等于0"
            # RMSE不应过大（相对于标签的范围）
            assert rmse < y_train.max() * 2, f"{model_name}的RMSE不应异常大"
    
    def test_model_performance_r2(self):
        """测试模型R²在合理范围内"""
        df = load_data()
        X_train, X_test, y_train, y_test, scaler = preprocess_data(df)
        
        results = train_and_evaluate(X_train, X_test, y_train, y_test)
        
        for model_name, model_result in results.items():
            r2 = model_result['r2']
            assert -1 <= r2 <= 1, f"{model_name}的R²应在[-1, 1]范围内"
    
    def test_best_model_selection(self):
        """测试能够正确选择最佳模型"""
        df = load_data()
        X_train, X_test, y_train, y_test, scaler = preprocess_data(df)
        
        results = train_and_evaluate(X_train, X_test, y_train, y_test)
        
        # 找到RMSE最低的模型
        best_model_name = min(results, key=lambda x: results[x]['rmse'])
        best_rmse = results[best_model_name]['rmse']
        
        # 验证确实是最低的
        for model_name, model_result in results.items():
            assert model_result['rmse'] >= best_rmse, \
                f"{model_name}的RMSE应不低于最佳RMSE"


class TestModelSaveLoad:
    """测试模型保存和加载功能"""
    
    def test_save_and_predict_returns_predictions(self):
        """测试保存和预测返回预测结果"""
        df = load_data()
        X_train, X_test, y_train, y_test, scaler = preprocess_data(df)
        
        results = train_and_evaluate(X_train, X_test, y_train, y_test)
        
        # 获取第一个模型的模型
        model_name = list(results.keys())[0]
        model = results[model_name]['model']
        
        # 创建样本数据
        sample = X_test[:5]
        
        # 保存和预测
        predictions = save_and_predict(model, scaler, sample)
        
        assert predictions is not None, "应返回预测结果"
        assert len(predictions) == 5, "应返回5个预测值"
    
    def test_model_file_created(self):
        """测试模型文件被创建"""
        df = load_data()
        X_train, X_test, y_train, y_test, scaler = preprocess_data(df)
        
        results = train_and_evaluate(X_train, X_test, y_train, y_test)
        
        model_name = list(results.keys())[0]
        model = results[model_name]['model']
        sample = X_test[:5]
        
        save_and_predict(model, scaler, sample)
        
        # 检查模型文件是否存在
        assert os.path.exists("best_model.pkl"), "模型文件应被创建"
    
    def test_loaded_model_predictions(self):
        """测试加载的模型能正常预测"""
        df = load_data()
        X_train, X_test, y_train, y_test, scaler = preprocess_data(df)
        
        results = train_and_evaluate(X_train, X_test, y_train, y_test)
        
        model_name = list(results.keys())[0]
        model = results[model_name]['model']
        sample = X_test[:5]
        
        # 保存模型
        save_and_predict(model, scaler, sample)
        
        # 加载模型
        artifacts = joblib.load("best_model.pkl")
        loaded_model = artifacts['model']
        
        # 使用加载的模型预测
        predictions = loaded_model.predict(sample)
        
        assert len(predictions) == 5, "加载的模型应能正常预测"
        assert not np.isnan(predictions).any(), "预测结果不应包含NaN"
    
    @pytest.fixture(autouse=True)
    def cleanup(self):
        """测试后清理"""
        yield
        # 清理测试生成的文件
        if os.path.exists("best_model.pkl"):
            os.remove("best_model.pkl")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])