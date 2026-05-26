# -*- coding: utf-8 -*-
"""
特征工程实战：清洗数据，释放模型潜能
机器学习基础：从理论到实战 - 第11课

本文件是完整参考答案，包含所有函数的实现逻辑，可直接运行。
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.feature_selection import SelectKBest, f_classif, RFE, SelectFromModel
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')


def generate_sample_data(n_samples=500):
    """
    生成模拟的患者体检数据集
    
    Returns:
        DataFrame: 包含患者体检数据的数据框
    """
    np.random.seed(42)
    
    # 创建模拟数据
    data = {
        'patient_id': range(1, n_samples + 1),
        'age': np.random.randint(18, 80, n_samples),
        'gender': np.random.choice(['男', '女'], n_samples),
        'height': np.random.normal(165, 10, n_samples),
        'weight': np.random.normal(65, 15, n_samples),
        'blood_pressure': np.random.normal(120, 20, n_samples),
        'heart_rate': np.random.normal(75, 10, n_samples),
        'education': np.random.choice(['高中以下', '高中', '本科', '硕士', '博士'], n_samples),
        'blood_type': np.random.choice(['A', 'B', 'AB', 'O'], n_samples),
        'city': np.random.choice(['北京', '上海', '广州', '深圳', '杭州'], n_samples),
        'smoking': np.random.choice(['是', '否'], n_samples),
        'exercise_frequency': np.random.choice(['从不', '偶尔', '经常', '每天'], n_samples),
        'health_score': np.random.randint(0, 101, n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # 引入缺失值（模拟真实场景）
    # age 5% 缺失
    age_missing_idx = np.random.choice(df.index, int(n_samples * 0.05), replace=False)
    df.loc[age_missing_idx, 'age'] = np.nan
    
    # blood_pressure 15% 缺失
    bp_missing_idx = np.random.choice(df.index, int(n_samples * 0.15), replace=False)
    df.loc[bp_missing_idx, 'blood_pressure'] = np.nan
    
    # heart_rate 35% 缺失（考虑删除）
    hr_missing_idx = np.random.choice(df.index, int(n_samples * 0.35), replace=False)
    df.loc[hr_missing_idx, 'heart_rate'] = np.nan
    
    # city 10% 缺失
    city_missing_idx = np.random.choice(df.index, int(n_samples * 0.10), replace=False)
    df.loc[city_missing_idx, 'city'] = np.nan
    
    # exercise_frequency 5% 缺失
    ef_missing_idx = np.random.choice(df.index, int(n_samples * 0.05), replace=False)
    df.loc[ef_missing_idx, 'exercise_frequency'] = np.nan
    
    # 创建目标变量：健康评分是否 >= 60（1=健康，0=不健康）
    df['healthy'] = (df['health_score'] >= 60).astype(int)
    
    return df


def handle_missing_values(df):
    """
    Task 1: 缺失值分析与策略选择
    
    分析数据的缺失情况，根据缺失比例和特征类型，选择合适的填充策略。
    
    策略选择规则：
    - 缺失比例 > 30%：考虑删除该特征
    - 数值型特征：分布接近正态用均值，右偏分布用中位数
    - 类别型特征：用众数或创建"缺失"类别
    
    Args:
        df: 原始数据框
        
    Returns:
        DataFrame: 处理缺失值后的数据框
    """
    df = df.copy()
    
    # 计算每列的缺失数量和缺失比例
    missing_info = pd.DataFrame({
        '缺失数量': df.isnull().sum(),
        '缺失比例': df.isnull().mean()
    })
    print("缺失值分析报告:")
    print(missing_info)
    
    # 定义数值型和类别型特征
    numeric_features = ['age', 'height', 'weight', 'blood_pressure', 'heart_rate']
    categorical_features = ['gender', 'education', 'blood_type', 'city', 'smoking', 'exercise_frequency']
    
    # 缺失比例阈值
    missing_threshold = 0.30
    
    # 处理数值型特征
    for col in numeric_features:
        if col not in df.columns:
            continue
            
        missing_ratio = df[col].isnull().mean()
        
        # 缺失比例 > 30%，删除该特征
        if missing_ratio > missing_threshold:
            print(f"\n特征 '{col}' 缺失比例 {missing_ratio:.2%} > 30%，已删除")
            df = df.drop(columns=[col])
            continue
        
        # 填充缺失值
        if df[col].notna().sum() > 0:
            # 判断分布：计算偏度
            skewness = df[col].skew()
            
            if abs(skewness) < 0.5:
                # 分布接近正态，使用均值填充
                fill_value = df[col].mean()
                df[col] = df[col].fillna(fill_value)
                print(f"\n特征 '{col}' 偏度 {skewness:.2f}，使用均值 {fill_value:.2f} 填充")
            else:
                # 右偏分布，使用中位数填充
                fill_value = df[col].median()
                df[col] = df[col].fillna(fill_value)
                print(f"\n特征 '{col}' 偏度 {skewness:.2f}，使用中位数 {fill_value:.2f} 填充")
    
    # 处理类别型特征
    for col in categorical_features:
        if col not in df.columns:
            continue
            
        if df[col].isnull().any():
            # 使用众数填充
            mode_value = df[col].mode()[0]
            df[col] = df[col].fillna(mode_value)
            print(f"\n特征 '{col}' 使用众数 '{mode_value}' 填充")
    
    print(f"\n缺失值处理后数据集形状: {df.shape}")
    return df


def encode_categorical_features(df):
    """
    Task 2: 类别特征编码
    
    根据类别特征的特点，选择合适的编码方式：
    - 有序类别（学历、职称等）用标签编码，保留顺序关系
    - 无序类别（血型、城市等）用独热编码，避免引入虚假的数值关系
    
    Args:
        df: 处理缺失值后的数据框
        
    Returns:
        DataFrame: 编码后的数据框
    """
    df = df.copy()
    
    # 定义有序类别及其顺序映射
    education_order = {
        '高中以下': 0,
        '高中': 1,
        '本科': 2,
        '硕士': 3,
        '博士': 4
    }
    
    exercise_order = {
        '从不': 0,
        '偶尔': 1,
        '经常': 2,
        '每天': 3
    }
    
    # 对有序类别使用标签编码（保留顺序）
    print("\n有序类别编码（标签编码）:")
    
    # education - 有序类别
    if 'education' in df.columns:
        df['education'] = df['education'].map(education_order)
        print("  - education: 学历编码完成（0-4）")
    
    # exercise_frequency - 有序类别
    if 'exercise_frequency' in df.columns:
        df['exercise_frequency'] = df['exercise_frequency'].map(exercise_order)
        print("  - exercise_frequency: 运动频率编码完成（0-3）")
    
    # 定义无序类别
    unordered_categorical = ['gender', 'blood_type', 'city', 'smoking']
    present_unordered = [col for col in unordered_categorical if col in df.columns]
    
    print("\n无序类别编码（独热编码）:")
    print(f"  - 待编码特征: {present_unordered}")
    
    # 对无序类别使用独热编码
    df = pd.get_dummies(df, columns=present_unordered, drop_first=True, dtype=int)
    
    print("  - 独热编码完成")
    print(f"\n编码后数据集形状: {df.shape}")
    print(f"编码后特征列表: {list(df.columns)}")
    
    return df


def select_features(X, y):
    """
    Task 3: 特征选择实战
    
    使用三种特征选择策略：
    - 过滤式：计算特征与目标变量的相关性（相关系数、卡方检验）
    - 包裹式：使用前向/后向逐步选择（RFE）
    - 嵌入式：训练带 L1 正则的模型，让模型自动稀疏化（LassoCV）
    
    Args:
        X: 特征矩阵
        y: 目标变量
        
    Returns:
        DataFrame: 包含三种方法选择的特征及其交集
    """
    print(f"\n原始特征数量: {X.shape[1]}")
    
    # 计算目标特征数量（原始特征的 50%~80%）
    n_features_to_select = max(3, int(X.shape[1] * 0.6))
    print(f"目标选择特征数量: {n_features_to_select}")
    
    # 存储三种方法选择的特征
    selected_by_method = {}
    
    # 方法1: 过滤式特征选择（卡方检验）
    print("\n--- 方法1: 过滤式特征选择（卡方检验）---")
    selector_filter = SelectKBest(score_func=f_classif, k=n_features_to_select)
    selector_filter.fit(X, y)
    filter_features = X.columns[selector_filter.get_support()].tolist()
    selected_by_method['过滤式'] = set(filter_features)
    print(f"选中的特征 ({len(filter_features)}): {filter_features}")
    print(f"特征分数: {dict(zip(X.columns, selector_filter.scores_))}")
    
    # 方法2: 包裹式特征选择（RFE）
    print("\n--- 方法2: 包裹式特征选择（RFE）---")
    estimator = LogisticRegression(max_iter=1000, random_state=42)
    selector_rfe = RFE(estimator=estimator, n_features_to_select=n_features_to_select, step=1)
    selector_rfe.fit(X, y)
    rfe_features = X.columns[selector_rfe.get_support()].tolist()
    selected_by_method['包裹式'] = set(rfe_features)
    print(f"选中的特征 ({len(rfe_features)}): {rfe_features}")
    
    # 方法3: 嵌入式特征选择（Lasso L1正则）
    print("\n--- 方法3: 嵌入式特征选择（Lasso L1正则）---")
    from sklearn.linear_model import LassoCV
    lasso_cv = LassoCV(cv=5, random_state=42)
    lasso_cv.fit(X, y)
    
    # 选择系数不为零的特征
    lasso_features = X.columns[np.abs(lasso_cv.coef_) > 1e-6].tolist()
    selected_by_method['嵌入式'] = set(lasso_features)
    print(f"选中的特征 ({len(lasso_features)}): {lasso_features}")
    print(f"特征系数: {dict(zip(X.columns, np.round(lasso_cv.coef_, 4)))}")
    
    # 计算三种方法的交集
    intersection = selected_by_method['过滤式'] & selected_by_method['包裹式'] & selected_by_method['嵌入式']
    
    print("\n--- 特征选择结果汇总 ---")
    print(f"过滤式选择的特征数: {len(selected_by_method['过滤式'])}")
    print(f"包裹式选择的特征数: {len(selected_by_method['包裹式'])}")
    print(f"嵌入式选择的特征数: {len(selected_by_method['嵌入式'])}")
    print(f"\n三种方法的交集特征 ({len(intersection)}): {intersection}")
    
    # 返回交集作为最终选择的特征
    final_features = list(intersection) if intersection else list(selected_by_method['嵌入式'])
    print(f"\n最终选择的特征 ({len(final_features)}): {final_features}")
    
    return final_features


def build_pipeline():
    """
    Task 4: Pipeline 整合
    
    将数据预处理和特征选择封装为 Pipeline
    
    Returns:
        Pipeline: 配置好的 scikit-learn Pipeline
    """
    pipeline = Pipeline([
        ('scaler', StandardScaler()),  # 特征标准化
        ('feature_selection', SelectKBest(score_func=f_classif, k='auto')),  # 特征选择
        ('classifier', LogisticRegression(max_iter=1000, random_state=42))  # 分类器
    ])
    
    return pipeline


def evaluate_model(X, y):
    """
    Task 4: 模型效果对比
    
    在原始数据与特征工程后的数据上训练模型，对比效果
    
    Args:
        X: 特征矩阵
        y: 目标变量
    """
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print("\n--- 原始数据（未经特征工程）---")
    # 在原始数据上训练模型并评估
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model_raw = LogisticRegression(max_iter=1000, random_state=42)
    model_raw.fit(X_train_scaled, y_train)
    y_pred_raw = model_raw.predict(X_test_scaled)
    
    accuracy_raw = accuracy_score(y_test, y_pred_raw)
    print(f"准确率: {accuracy_raw:.4f}")
    print("\n分类报告:")
    print(classification_report(y_test, y_pred_raw, target_names=['不健康', '健康']))
    
    print("\n" + "-" * 40)
    print("--- 特征工程后的数据 ---")
    
    # 执行特征选择
    selected_features = select_features(X, y)
    
    # 使用选中的特征
    X_selected = X[selected_features]
    X_train_sel, X_test_sel, y_train_sel, y_test_sel = train_test_split(
        X_selected, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 创建Pipeline
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(max_iter=1000, random_state=42))
    ])
    
    pipeline.fit(X_train_sel, y_train_sel)
    y_pred_selected = pipeline.predict(X_test_sel)
    
    accuracy_selected = accuracy_score(y_test, y_pred_selected)
    print(f"准确率: {accuracy_selected:.4f}")
    print("\n分类报告:")
    print(classification_report(y_test, y_pred_selected, target_names=['不健康', '健康']))
    
    # 效果对比
    print("\n" + "=" * 60)
    print("特征工程效果对比")
    print("=" * 60)
    improvement = accuracy_selected - accuracy_raw
    improvement_pct = (improvement / accuracy_raw) * 100 if accuracy_raw > 0 else 0
    
    print(f"原始数据准确率: {accuracy_raw:.4f} ({accuracy_raw*100:.2f}%)")
    print(f"特征工程后准确率: {accuracy_selected:.4f} ({accuracy_selected*100:.2f}%)")
    print(f"提升幅度: {improvement:.4f} ({improvement_pct:.2f}%)")
    print(f"特征数量变化: {X.shape[1]} -> {len(selected_features)} (减少 {X.shape[1] - len(selected_features)})")
    
    if improvement >= 0.05:
        print("\n✓ 特征工程成功！准确率提升 ≥ 5%")
    else:
        print(f"\n注意：准确率提升为 {improvement_pct:.2f}%，未达到 5% 目标")


def main():
    """
    主函数：运行特征工程完整流程
    """
    print("=" * 60)
    print("特征工程实战：清洗数据，释放模型潜能")
    print("=" * 60)
    
    # 生成模拟数据
    print("\n[Step 0] 生成模拟患者体检数据集...")
    df = generate_sample_data(n_samples=500)
    print(f"数据集形状: {df.shape}")
    print(f"\n数据集前5行:")
    print(df.head())
    
    # Task 1: 缺失值处理
    print("\n" + "=" * 60)
    print("[Task 1] 缺失值分析与策略选择")
    print("=" * 60)
    df_cleaned = handle_missing_values(df)
    
    # Task 2: 类别特征编码
    print("\n" + "=" * 60)
    print("[Task 2] 类别特征编码")
    print("=" * 60)
    df_encoded = encode_categorical_features(df_cleaned)
    
    # 准备特征和目标变量
    X = df_encoded.drop(['patient_id', 'health_score', 'healthy'], axis=1)
    y = df_encoded['healthy']
    
    print(f"\n特征矩阵形状: {X.shape}")
    print(f"特征列表: {list(X.columns)}")
    
    # Task 3: 特征选择
    print("\n" + "=" * 60)
    print("[Task 3] 特征选择实战")
    print("=" * 60)
    selected_features = select_features(X, y)
    
    # Task 4: Pipeline 整合与效果对比
    print("\n" + "=" * 60)
    print("[Task 4] Pipeline 整合与效果对比")
    print("=" * 60)
    evaluate_model(X, y)
    
    print("\n" + "=" * 60)
    print("特征工程流程完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()