#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
超参数调优实战 - 脚手架文件
课程《机器学习基础：从理论到实战》第9课配套项目

本文件包含5个任务函数的骨架代码，学生需要补全TODO部分。
"""

import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV, cross_val_score, learning_curve
from scipy.stats import uniform


def load_data():
    """加载并划分乳腺癌数据集"""
    data = load_breast_cancer()
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"数据集大小: {len(X)} 样本, {X.shape[1]} 特征")
    print(f"训练集: {len(X_train)} 样本, 测试集: {len(X_test)} 样本")
    return X_train, X_test, y_train, y_test


def task_1_differentiate_params():
    """
    Task 1: 超参数与模型参数的本质区别
    
    目标: 创建SVM模型，对比设定超参数前后模型内部参数的变化
    
    提示: 
    - 超参数（如C、kernel）是人工设定的控制参数
    - 模型参数（如coef_、support_vectors_）是通过fit()从数据学习得到的
    """
    print("\n" + "="*60)
    print("Task 1: 区分超参数与模型参数")
    print("="*60)
    
    X_train, X_test, y_train, y_test = load_data()
    
    # 创建一个SVM模型，设定超参数
    model = SVC(C=1.0, kernel='rbf', random_state=42)
    
    # 打印超参数信息
    print("\n【超参数（人工设定）】")
    print(f"  - C (正则化参数): {model.C}")
    print(f"  - kernel: {model.kernel}")
    print(f"  - gamma: {model.gamma}")
    
    # TODO: 训练模型，观察模型参数的变化
    # 提示: 调用 fit() 后检查 model.support_vectors_ 等属性
    
    # 打印模型参数信息
    print("\n【模型参数（由训练数据学习得到）】")
    # TODO: 打印 support_vectors_ 等模型参数信息
    # 提示: model.support_vectors_ 包含支持向量，shape 为 (n_support_vectors, n_features)
    
    # 再次创建一个未训练的模型，对比参数差异
    model_untrained = SVC(C=1.0, kernel='rbf', random_state=42)
    print("\n【对比：训练前后模型参数】")
    # TODO: 对比训练前后的参数差异，说明哪些是超参数，哪些是模型参数
    
    print("\n结论:")
    print("- 超参数（如C、kernel）是我们手动设定的配置")
    print("- 模型参数（如support_vectors_）是通过fit()从数据中学习得到的")
    print("- 支持向量机的'支持向量'是模型参数，不是人工设定的")


def task_2_grid_search():
    """
    Task 2: 网格搜索调参
    
    目标: 使用GridSearchCV对SVM的C和gamma参数进行穷举搜索
    
    提示: 
    - 定义参数网格 param_grid
    - 使用5折交叉验证评估每种组合
    - 通过best_params_获取最优配置
    """
    print("\n" + "="*60)
    print("Task 2: 网格搜索调参")
    print("="*60)
    
    X_train, X_test, y_train, y_test = load_data()
    
    # 定义参数网格
    param_grid = {
        'C': [0.1, 1, 10],
        'gamma': [0.01, 0.1, 1]
    }
    print(f"\n参数网格: {param_grid}")
    print(f"总共需要评估 {3*3} 种组合")
    
    # TODO: 创建GridSearchCV对象，使用5折交叉验证
    # 提示: GridSearchCV(estimator, param_grid, cv=5, scoring='accuracy')
    
    # TODO: 执行网格搜索（拟合训练数据）
    
    # 输出最优参数和分数
    print("\n【网格搜索结果】")
    # TODO: 打印 best_params_, best_score_
    
    # 评估最优模型在测试集上的性能
    # TODO: 使用 best_estimator_ 在测试集上评估
    # 提示: model.score(X_test, y_test)


def task_3_random_search():
    """
    Task 3: 随机搜索调参
    
    目标: 使用RandomizedSearchCV在超参数空间中随机采样搜索
    
    提示:
    - 使用scipy.stats.uniform定义参数的连续分布
    - 设定n_iter=20采样20个组合
    - 对比两种方法的效率
    """
    print("\n" + "="*60)
    print("Task 3: 随机搜索调参")
    print("="*60)
    
    X_train, X_test, y_train, y_test = load_data()
    
    # 使用连续分布定义参数空间
    param_distributions = {
        'C': uniform(0.1, 100),  # 从0.1到100.1的均匀分布
        'gamma': uniform(0.001, 10)  # 从0.001到10.001的均匀分布
    }
    print(f"\n参数分布: C ~ Uniform(0.1, 100), gamma ~ Uniform(0.001, 10)")
    print(f"采样数量: 20")
    
    # TODO: 创建RandomizedSearchCV对象，n_iter=20, 使用5折交叉验证
    # 提示: RandomizedSearchCV(estimator, param_distributions, n_iter=20, cv=5, random_state=42)
    
    # 记录开始时间
    start_time = time.time()
    
    # TODO: 执行随机搜索
    # TODO: 记录结束时间并打印运行时间
    
    # 输出最优参数和分数
    print("\n【随机搜索结果】")
    # TODO: 打印 best_params_, best_score_
    
    print(f"\n随机搜索运行时间: {time.time() - start_time:.2f} 秒")
    print("注: 随机搜索采样20次，而网格搜索评估9种组合")


def task_4_learning_curve():
    """
    Task 4: 学习曲线诊断模型状态
    
    目标: 绘制学习曲线，根据曲线形状诊断模型是过拟合还是欠拟合
    
    提示:
    - 调用sklearn.model_selection.learning_curve
    - 绘制不同训练集大小下的训练分数与验证分数曲线
    - 验证分数持续下降且与训练分数差距大 → 过拟合
    - 两者都低 → 欠拟合
    """
    print("\n" + "="*60)
    print("Task 4: 学习曲线诊断模型状态")
    print("="*60)
    
    X_train, X_test, y_train, y_test = load_data()
    
    # 使用默认参数的SVM模型
    model = SVC(C=1.0, kernel='rbf', random_state=42)
    
    # TODO: 计算学习曲线数据
    # 提示: learning_curve(estimator, X, y, train_sizes=np.linspace(0.1, 1.0, 10), cv=5)
    
    # 获取数据
    # TODO: 从返回值中提取 train_sizes, train_scores, test_scores
    # train_scores 和 test_scores 是 (n_cv_folds, n_points) 的数组
    
    # 计算均值和标准差
    # TODO: 计算训练分数和验证分数的均值和标准差
    
    # 绘制学习曲线
    plt.figure(figsize=(10, 6))
    # TODO: 绘制训练曲线（包含置信区间）
    # TODO: 绘制验证曲线（包含置信区间）
    
    plt.xlabel('训练样本数')
    plt.ylabel('分数')
    plt.title('SVM学习曲线 - 诊断模型状态')
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('learning_curve.png', dpi=150)
    print("\n学习曲线已保存至 learning_curve.png")
    plt.show()
    
    # 诊断模型状态
    print("\n【模型诊断】")
    # TODO: 根据曲线形状判断是过拟合还是欠拟合
    # 提示: 
    # - 如果训练分数高但验证分数低且差距大 → 过拟合
    # - 如果训练分数和验证分数都低 → 欠拟合
    
    # TODO: 根据诊断结果给出调整建议
    print("\n建议:")
    print("- 如果是过拟合，可以：增加正则化、减少模型复杂度、增加训练数据")
    print("- 如果是欠拟合，可以：减小正则化、增加模型复杂度、添加特征")


def task_5_compare_strategies():
    """
    Task 5: 综合对比与总结
    
    目标: 对比默认参数、网格搜索最优、随机搜索最优三种配置的测试集性能
    
    提示:
    - 使用cross_val_score评估各配置的交叉验证分数
    - 输出对比表格
    - 思考不同调参策略的适用场景
    """
    print("\n" + "="*60)
    print("Task 5: 综合对比与总结")
    print("="*60)
    
    X_train, X_test, y_train, y_test = load_data()
    
    # 配置1: 默认参数
    print("\n【配置1: 默认参数】")
    default_model = SVC(random_state=42)
    # TODO: 使用cross_val_score评估默认模型
    # 提示: cross_val_score(estimator, X, y, cv=5, scoring='accuracy')
    default_score = None  # TODO: 计算默认模型的交叉验证分数
    
    # 配置2: 网格搜索最优参数
    print("【配置2: 网格搜索最优】")
    grid_params = {
        'C': [0.1, 1, 10],
        'gamma': [0.01, 0.1, 1]
    }
    # TODO: 创建GridSearchCV并执行搜索
    # TODO: 获取网格搜索最优分数
    
    # 配置3: 随机搜索最优参数
    print("【配置3: 随机搜索最优】")
    random_param_dist = {
        'C': uniform(0.1, 100),
        'gamma': uniform(0.001, 10)
    }
    # TODO: 创建RandomizedSearchCV并执行搜索
    # TODO: 获取随机搜索最优分数
    
    # 输出对比表格
    print("\n" + "="*60)
    print("性能对比表格")
    print("="*60)
    print(f"{'配置':<20} {'交叉验证分数':<15} {'说明'}")
    print("-"*60)
    # TODO: 打印三种配置的对比信息
    
    # 在测试集上验证
    print("\n【测试集验证】")
    # TODO: 使用三种配置的模型在测试集上评估
    
    # 总结
    print("\n【总结】")
    print("- 网格搜索: 系统性穷举，适合参数空间小的情况")
    print("- 随机搜索: 高效采样，适合参数空间大或连续分布的情况")
    print("- 哪种方法更适合取决于具体问题:")
    print("  * 参数空间小时用网格搜索更可靠")
    print("  * 高维参数空间用随机搜索更高效")


def main():
    """主函数，运行所有任务"""
    print("="*60)
    print("超参数调优实战 - 完整流程")
    print("="*60)
    
    task_1_differentiate_params()
    task_2_grid_search()
    task_3_random_search()
    task_4_learning_curve()
    task_5_compare_strategies()
    
    print("\n" + "="*60)
    print("所有任务完成!")
    print("="*60)


if __name__ == '__main__':
    main()