#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
超参数调优实战 - 参考答案
课程《机器学习基础：从理论到实战》第9课配套项目

本文件是完整的参考答案，包含了所有任务的实现。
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
    
    # 训练模型，观察模型参数的变化
    model.fit(X_train, y_train)
    
    # 打印模型参数信息
    print("\n【模型参数（由训练数据学习得到）】")
    print(f"  - 支持向量数量: {len(model.support_vectors_)}")
    print(f"  - 支持向量形状: {model.support_vectors_.shape}")
    print(f"  - 支持向量索引: 前5个 -> {model.support_indices_[:5]}")
    
    # 创建一个未训练的模型，对比参数差异
    model_untrained = SVC(C=1.0, kernel='rbf', random_state=42)
    print("\n【对比：训练前后模型参数】")
    print(f"  - 训练前支持向量数: 尚未训练（无支持向量）")
    print(f"  - 训练后支持向量数: {len(model.support_vectors_)}")
    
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
    
    # 创建GridSearchCV对象，使用5折交叉验证
    grid_search = GridSearchCV(
        estimator=SVC(random_state=42),
        param_grid=param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=-1
    )
    
    # 执行网格搜索
    print("\n开始网格搜索...")
    start_time = time.time()
    grid_search.fit(X_train, y_train)
    elapsed_time = time.time() - start_time
    
    # 输出最优参数和分数
    print("\n【网格搜索结果】")
    print(f"  最优参数: {grid_search.best_params_}")
    print(f"  最优交叉验证分数: {grid_search.best_score_:.4f}")
    print(f"  运行时间: {elapsed_time:.2f} 秒")
    
    # 评估最优模型在测试集上的性能
    test_score = grid_search.best_estimator_.score(X_test, y_test)
    print(f"  测试集分数: {test_score:.4f}")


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
    
    # 创建RandomizedSearchCV对象
    random_search = RandomizedSearchCV(
        estimator=SVC(random_state=42),
        param_distributions=param_distributions,
        n_iter=20,
        cv=5,
        scoring='accuracy',
        random_state=42,
        n_jobs=-1
    )
    
    # 记录开始时间
    start_time = time.time()
    
    # 执行随机搜索
    print("\n开始随机搜索...")
    random_search.fit(X_train, y_train)
    elapsed_time = time.time() - start_time
    
    # 输出最优参数和分数
    print("\n【随机搜索结果】")
    print(f"  最优参数: {random_search.best_params_}")
    print(f"  最优交叉验证分数: {random_search.best_score_:.4f}")
    
    print(f"\n随机搜索运行时间: {elapsed_time:.2f} 秒")
    print("注: 随机搜索采样20次，而网格搜索评估9种组合")
    
    # 在测试集上验证
    test_score = random_search.best_estimator_.score(X_test, y_test)
    print(f"  测试集分数: {test_score:.4f}")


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
    
    # 计算学习曲线数据
    train_sizes, train_scores, test_scores = learning_curve(
        model, X_train, y_train,
        train_sizes=np.linspace(0.1, 1.0, 10),
        cv=5,
        n_jobs=-1
    )
    
    # 计算均值和标准差
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    test_std = np.std(test_scores, axis=1)
    
    # 绘制学习曲线
    plt.figure(figsize=(10, 6))
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
    plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.1, color='orange')
    plt.plot(train_sizes, train_mean, 'o-', color='blue', label='训练分数')
    plt.plot(train_sizes, test_mean, 'o-', color='orange', label='验证分数')
    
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
    final_train_score = train_mean[-1]
    final_test_score = test_mean[-1]
    score_gap = final_train_score - final_test_score
    
    print(f"  最终训练分数: {final_train_score:.4f}")
    print(f"  最终验证分数: {final_test_score:.4f}")
    print(f"  分数差距: {score_gap:.4f}")
    
    # 根据曲线形状判断是过拟合还是欠拟合
    if score_gap > 0.1 and final_train_score > 0.95:
        print("\n  诊断结果: 【过拟合】")
        print("  - 训练分数很高但验证分数相对较低")
        print("  - 模型在训练数据上表现很好，但泛化能力有限")
    elif final_train_score < 0.7 and final_test_score < 0.7:
        print("\n  诊断结果: 【欠拟合】")
        print("  - 训练分数和验证分数都较低")
        print("  - 模型复杂度不足以捕捉数据中的模式")
    else:
        print("\n  诊断结果: 【适度拟合】")
        print("  - 训练分数和验证分数比较接近")
        print("  - 模型泛化能力良好")
    
    # 根据诊断结果给出调整建议
    print("\n建议:")
    if score_gap > 0.1:
        print("  - 增加正则化（增大C值或gamma值）")
        print("  - 减少模型复杂度")
        print("  - 增加训练数据量")
    elif final_train_score < 0.7:
        print("  - 减小正则化（减小C值）")
        print("  - 增加模型复杂度")
        print("  - 尝试其他核函数")
        print("  - 添加或构造更多特征")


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
    default_cv_scores = cross_val_score(default_model, X_train, y_train, cv=5, scoring='accuracy')
    default_score = default_cv_scores.mean()
    default_std = default_cv_scores.std()
    print(f"  交叉验证分数: {default_score:.4f} (+/- {default_std:.4f})")
    
    # 配置2: 网格搜索最优参数
    print("【配置2: 网格搜索最优】")
    grid_params = {
        'C': [0.1, 1, 10],
        'gamma': [0.01, 0.1, 1]
    }
    grid_search = GridSearchCV(
        estimator=SVC(random_state=42),
        param_grid=grid_params,
        cv=5,
        scoring='accuracy',
        n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    grid_cv_scores = cross_val_score(grid_search.best_estimator_, X_train, y_train, cv=5, scoring='accuracy')
    grid_score = grid_cv_scores.mean()
    grid_std = grid_cv_scores.std()
    print(f"  最优参数: {grid_search.best_params_}")
    print(f"  交叉验证分数: {grid_score:.4f} (+/- {grid_std:.4f})")
    
    # 配置3: 随机搜索最优参数
    print("【配置3: 随机搜索最优】")
    random_param_dist = {
        'C': uniform(0.1, 100),
        'gamma': uniform(0.001, 10)
    }
    random_search = RandomizedSearchCV(
        estimator=SVC(random_state=42),
        param_distributions=random_param_dist,
        n_iter=20,
        cv=5,
        scoring='accuracy',
        random_state=42,
        n_jobs=-1
    )
    random_search.fit(X_train, y_train)
    random_cv_scores = cross_val_score(random_search.best_estimator_, X_train, y_train, cv=5, scoring='accuracy')
    random_score = random_cv_scores.mean()
    random_std = random_cv_scores.std()
    print(f"  最优参数: {random_search.best_params_}")
    print(f"  交叉验证分数: {random_score:.4f} (+/- {random_std:.4f})")
    
    # 输出对比表格
    print("\n" + "="*60)
    print("性能对比表格")
    print("="*60)
    print(f"{'配置':<20} {'交叉验证分数':<15} {'说明'}")
    print("-"*60)
    print(f"{'默认参数':<20} {f'{default_score:.4f}':<15} {'使用 sklearn 默认值'}")
    print(f"{'网格搜索最优':<20} {f'{grid_score:.4f}':<15} {'C={grid_search.best_params_[\"C\"]}, gamma={grid_search.best_params_[\"gamma\"]}'}")
    print(f"{'随机搜索最优':<20} {f'{random_score:.4f}':<15} {'C={random_search.best_params_[\"C\"]:.4f}, gamma={random_search.best_params_[\"gamma\"]:.4f}'}")
    
    # 在测试集上验证
    print("\n【测试集验证】")
    default_test = default_model.fit(X_train, y_train).score(X_test, y_test)
    grid_test = grid_search.best_estimator_.score(X_test, y_test)
    random_test = random_search.best_estimator_.score(X_test, y_test)
    
    print(f"  默认参数测试分数: {default_test:.4f}")
    print(f"  网格搜索测试分数: {grid_test:.4f}")
    print(f"  随机搜索测试分数: {random_test:.4f}")
    
    # 总结
    print("\n【总结】")
    print("1. 网格搜索: 系统性穷举，适合参数空间小的情况")
    print("   - 本例中评估了9种组合")
    print("   - 优点: 能找到全局最优（在小空间内）")
    print("   - 缺点: 计算成本随参数数量指数增长")
    
    print("\n2. 随机搜索: 高效采样，适合参数空间大或连续分布的情况")
    print("   - 本例中采样了20种组合")
    print("   - 优点: 计算成本可控，适合高维空间")
    print("   - 缺点: 可能错过最优解，但通常能找到接近最优的解")
    
    print("\n3. 哪种方法更适合取决于具体问题:")
    print("   - 参数空间小时用网格搜索更可靠")
    print("   - 高维参数空间用随机搜索更高效")
    print("   - 对于本例（乳腺癌数据），两种方法都能找到较好的参数")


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