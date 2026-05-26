#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
超参数调优实战 - 测试文件
课程《机器学习基础：从理论到实战》第9课配套项目

本测试文件验证 answer/main.py 中的参考实现是否正确。
"""

import pytest
import sys
import os
import numpy as np
from unittest.mock import patch
import matplotlib
matplotlib.use('Agg')  # 使用非GUI后端

# 添加项目路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'answer'))

# 导入被测试的模块
import answer.main as main_module


class TestTask1:
    """Task 1: 超参数与模型参数的本质区别"""
    
    def test_differentiate_params_runs(self):
        """测试 task_1_differentiate_params 函数能够正常运行"""
        # 使用 mock 来捕获输出并避免阻塞
        with patch('sys.stdout'):
            main_module.task_1_differentiate_params()
    
    def test_svm_has_hyperparameters(self):
        """测试 SVM 模型有超参数 C 和 kernel"""
        from sklearn.svm import SVC
        model = SVC(C=2.0, kernel='linear', random_state=42)
        assert model.C == 2.0
        assert model.kernel == 'linear'
    
    def test_svm_fit_creates_model_params(self):
        """测试 SVM fit() 后会产生模型参数（支持向量）"""
        from sklearn.datasets import load_breast_cancer
        data = load_breast_cancer()
        X, y = data.data, data.target
        
        model = SVC(C=1.0, kernel='rbf', random_state=42)
        model.fit(X, y)
        
        # 检查支持向量存在
        assert hasattr(model, 'support_vectors_')
        assert len(model.support_vectors_) > 0


class TestTask2:
    """Task 2: 网格搜索调参"""
    
    def test_grid_search_runs(self):
        """测试 task_2_grid_search 函数能够正常运行"""
        with patch('sys.stdout'):
            main_module.task_2_grid_search()
    
    def test_grid_search_has_best_params(self):
        """测试网格搜索能找到 best_params_"""
        from sklearn.datasets import load_breast_cancer
        from sklearn.svm import SVC
        from sklearn.model_selection import GridSearchCV
        
        data = load_breast_cancer()
        X, y = data.data, data.target
        
        param_grid = {
            'C': [0.1, 1, 10],
            'gamma': [0.01, 0.1, 1]
        }
        
        grid_search = GridSearchCV(
            estimator=SVC(random_state=42),
            param_grid=param_grid,
            cv=3,
            scoring='accuracy'
        )
        grid_search.fit(X, y)
        
        assert hasattr(grid_search, 'best_params_')
        assert 'C' in grid_search.best_params_
        assert 'gamma' in grid_search.best_params_
    
    def test_grid_search_has_best_score(self):
        """测试网格搜索能找到 best_score_"""
        from sklearn.svm import SVC
        from sklearn.model_selection import GridSearchCV
        
        param_grid = {
            'C': [0.1, 1],
            'gamma': [0.01, 0.1]
        }
        
        grid_search = GridSearchCV(
            estimator=SVC(random_state=42),
            param_grid=param_grid,
            cv=3,
            scoring='accuracy'
        )
        # 使用小数据集测试
        X = np.random.randn(50, 10)
        y = np.random.randint(0, 2, 50)
        grid_search.fit(X, y)
        
        assert hasattr(grid_search, 'best_score_')
        assert 0 <= grid_search.best_score_ <= 1


class TestTask3:
    """Task 3: 随机搜索调参"""
    
    def test_random_search_runs(self):
        """测试 task_3_random_search 函数能够正常运行"""
        with patch('sys.stdout'):
            main_module.task_3_random_search()
    
    def test_randomized_search_has_best_params(self):
        """测试随机搜索能找到 best_params_"""
        from sklearn.svm import SVC
        from sklearn.model_selection import RandomizedSearchCV
        from scipy.stats import uniform
        
        param_distributions = {
            'C': uniform(0.1, 100),
            'gamma': uniform(0.001, 10)
        }
        
        random_search = RandomizedSearchCV(
            estimator=SVC(random_state=42),
            param_distributions=param_distributions,
            n_iter=5,
            cv=3,
            scoring='accuracy',
            random_state=42
        )
        
        X = np.random.randn(50, 10)
        y = np.random.randint(0, 2, 50)
        random_search.fit(X, y)
        
        assert hasattr(random_search, 'best_params_')
        assert 'C' in random_search.best_params_
        assert 'gamma' in random_search.best_params_


class TestTask4:
    """Task 4: 学习曲线诊断模型状态"""
    
    def test_learning_curve_runs(self):
        """测试 task_4_learning_curve 函数能够正常运行并保存图像"""
        with patch('sys.stdout'):
            with patch('matplotlib.pyplot.show'):
                main_module.task_4_learning_curve()
        
        # 检查图像文件是否生成
        assert os.path.exists('learning_curve.png'), "学习曲线图像应该被保存"
        if os.path.exists('learning_curve.png'):
            os.remove('learning_curve.png')
    
    def test_learning_curve_returns_values(self):
        """测试学习曲线返回正确的值"""
        from sklearn.svm import SVC
        from sklearn.model_selection import learning_curve
        import numpy as np
        
        X = np.random.randn(100, 10)
        y = np.random.randint(0, 2, 100)
        
        train_sizes, train_scores, test_scores = learning_curve(
            SVC(random_state=42), X, y, train_sizes=np.linspace(0.1, 1.0, 5), cv=3
        )
        
        assert train_sizes is not None
        assert train_scores is not None
        assert test_scores is not None
        assert len(train_sizes) == 5


class TestTask5:
    """Task 5: 综合对比与总结"""
    
    def test_compare_strategies_runs(self):
        """测试 task_5_compare_strategies 函数能够正常运行"""
        with patch('sys.stdout'):
            main_module.task_5_compare_strategies()
    
    def test_cross_val_score_works(self):
        """测试 cross_val_score 函数能正常工作"""
        from sklearn.svm import SVC
        from sklearn.model_selection import cross_val_score
        import numpy as np
        
        X = np.random.randn(50, 10)
        y = np.random.randint(0, 2, 50)
        
        model = SVC(random_state=42)
        scores = cross_val_score(model, X, y, cv=3, scoring='accuracy')
        
        assert len(scores) == 3
        assert all(0 <= s <= 1 for s in scores)


class TestIntegration:
    """集成测试：验证整体流程"""
    
    def test_main_runs(self):
        """测试 main 函数能够正常运行所有任务"""
        with patch('sys.stdout'):
            with patch('matplotlib.pyplot.show'):
                main_module.main()


def test_import_answer_module():
    """测试能够正确导入 answer 模块"""
    import answer.main
    assert hasattr(answer.main, 'task_1_differentiate_params')
    assert hasattr(answer.main, 'task_2_grid_search')
    assert hasattr(answer.main, 'task_3_random_search')
    assert hasattr(answer.main, 'task_4_learning_curve')
    assert hasattr(answer.main, 'task_5_compare_strategies')
    assert hasattr(answer.main, 'main')


if __name__ == '__main__':
    pytest.main([__file__, '-v'])