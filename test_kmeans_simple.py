import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import os
import json
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

DEFAULT_CONFIG = {
    'data_dir': '.',
    'base_file': 'customer_base.csv',
    'behavior_file': 'customer_behavior_assets.csv',
    'output_dir': '.',
    'n_clusters': 5,
    'sample_size': 10000,
    'random_state': 42
}

def load_config():
    config_path = os.getenv('KMEANS_CONFIG', 'kmeans_config.json')
    
    if os.path.exists(config_path):
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
            merged_config = {**DEFAULT_CONFIG, **config}
            print(f"已加载配置文件: {config_path}")
            return merged_config
        except Exception as e:
            print(f"警告: 读取配置文件失败，使用默认配置 - {e}")
            return DEFAULT_CONFIG
    else:
        return DEFAULT_CONFIG

def get_data_path(config):
    data_dir = os.getenv('DATA_DIR', config.get('data_dir', '.'))
    base_file = os.getenv('BASE_FILE', config.get('base_file', 'customer_base.csv'))
    behavior_file = os.getenv('BEHAVIOR_FILE', config.get('behavior_file', 'customer_behavior_assets.csv'))
    
    base_path = os.path.join(data_dir, base_file)
    behavior_path = os.path.join(data_dir, behavior_file)
    
    return base_path, behavior_path

def get_output_path(config, filename):
    output_dir = os.getenv('OUTPUT_DIR', config.get('output_dir', '.'))
    return os.path.join(output_dir, filename)

def print_usage():
    usage = '''
使用方法:
    python test_kmeans_simple.py

配置方式（优先级从高到低）:
    1. 环境变量:
       - DATA_DIR: 数据文件所在目录
       - OUTPUT_DIR: 输出文件保存目录
       - BASE_FILE: 客户基本信息文件名（默认: customer_base.csv）
       - BEHAVIOR_FILE: 客户行为资产文件名（默认: customer_behavior_assets.csv）
       - KMEANS_CONFIG: 配置文件路径（默认: kmeans_config.json）
    
    2. 配置文件 (kmeans_config.json):
       {
           "data_dir": "./data",
           "output_dir": "./output",
           "base_file": "customer_base.csv",
           "behavior_file": "customer_behavior_assets.csv",
           "n_clusters": 5,
           "sample_size": 10000,
           "random_state": 42
       }
    
    3. 默认值:
       - 数据目录: 当前目录 (.)
       - 输出目录: 当前目录 (.)
       - 聚类数: 5
       - 采样数量: 10000

示例:
    # 使用环境变量 (Windows)
    set DATA_DIR=D:\\data
    set OUTPUT_DIR=D:\\output
    python test_kmeans_simple.py
    
    # 使用环境变量 (Linux/Mac)
    export DATA_DIR=/path/to/data
    export OUTPUT_DIR=/path/to/output
    python test_kmeans_simple.py
    
    # 使用配置文件
    echo {"data_dir": "./data", "output_dir": "./output", "n_clusters": 5} > kmeans_config.json
    python test_kmeans_simple.py
'''
    print(usage)

def main():
    print("=" * 80)
    print("K-Means聚类分析 - 简化测试版")
    print("=" * 80)
    
    config = load_config()
    
    print(f"\n配置信息:")
    print(f"  数据目录: {config.get('data_dir', '.')}")
    print(f"  输出目录: {config.get('output_dir', '.')}")
    print(f"  目标聚类数: {config.get('n_clusters', 5)}")
    print(f"  采样数量: {config.get('sample_size', 10000)}")
    print(f"  环境变量 DATA_DIR: {os.getenv('DATA_DIR', '未设置')}")
    print(f"  环境变量 OUTPUT_DIR: {os.getenv('OUTPUT_DIR', '未设置')}")
    
    base_path, behavior_path = get_data_path(config)
    
    print("\n1. 加载数据...")
    print(f"   客户基本信息表路径: {base_path}")
    print(f"   客户行为资产表路径: {behavior_path}")
    
    if not os.path.exists(base_path):
        raise FileNotFoundError(f"找不到客户基本信息表: {base_path}")
    if not os.path.exists(behavior_path):
        raise FileNotFoundError(f"找不到客户行为资产表: {behavior_path}")
    
    base_df = pd.read_csv(base_path, encoding='utf-8')
    behavior_df = pd.read_csv(behavior_path, encoding='utf-8')
    
    print(f"   客户基本信息: {len(base_df)} 条记录")
    print(f"   客户行为资产: {len(behavior_df)} 条记录")
    
    print("\n2. 合并数据...")
    merged_df = pd.merge(behavior_df, base_df, on='customer_id', how='left')
    print(f"   合并后数据: {len(merged_df)} 条记录")
    
    sample_size = config.get('sample_size', 10000)
    print(f"\n3. 采样数据（使用{sample_size}条记录进行快速测试）...")
    sample_df = merged_df.sample(n=min(sample_size, len(merged_df)), random_state=config.get('random_state', 42))
    print(f"   采样后数据: {len(sample_df)} 条记录")
    
    print("\n4. 构建聚类特征...")
    
    features_to_analyze = [
        'age', 'monthly_income', 'total_assets', 'deposit_balance',
        'financial_balance', 'fund_balance', 'insurance_balance',
        'product_count', 'financial_repurchase_count', 'credit_card_monthly_expense',
        'app_login_count', 'app_financial_view_time', 'deposit_flag', 
        'financial_flag', 'fund_flag', 'insurance_flag'
    ]
    
    print("\n   正在分析数据质量...")
    print(f"   总记录数: {len(sample_df)}")
    print(f"   分析特征数: {len(features_to_analyze)}")
    
    missing_features = []
    for feature in features_to_analyze:
        if feature in sample_df.columns:
            missing_count = sample_df[feature].isnull().sum()
            missing_pct = (missing_count / len(sample_df)) * 100
            if missing_count > 0:
                missing_features.append(f"      {feature}: {missing_count} ({missing_pct:.2f}%)")
    
    if missing_features:
        print("   存在缺失值的特征:")
        for item in missing_features:
            print(item)
    else:
        print("   ✓ 所有分析特征均无缺失值")
    
    print("\n   正在提取特征...")
    features = pd.DataFrame()
    
    features['age'] = sample_df['age']
    features['monthly_income'] = sample_df['monthly_income']
    features['total_assets'] = sample_df['total_assets']
    features['deposit_balance'] = sample_df['deposit_balance']
    features['financial_balance'] = sample_df['financial_balance']
    features['fund_balance'] = sample_df['fund_balance']
    features['insurance_balance'] = sample_df['insurance_balance']
    features['product_count'] = sample_df['product_count']
    features['financial_repurchase_count'] = sample_df['financial_repurchase_count']
    features['credit_card_monthly_expense'] = sample_df['credit_card_monthly_expense']
    features['app_login_count'] = sample_df['app_login_count']
    features['app_financial_view_time'] = sample_df['app_financial_view_time']
    
    features['has_deposit'] = sample_df['deposit_flag']
    features['has_financial'] = sample_df['financial_flag']
    features['has_fund'] = sample_df['fund_flag']
    features['has_insurance'] = sample_df['insurance_flag']
    
    print("\n   正在执行智能缺失值填充...")
    
    total_missing_before = features.isnull().sum().sum()
    if total_missing_before == 0:
        print("   ✓ 数据完整，无缺失值需要填充")
    else:
        print(f"   填充前总缺失值数量: {total_missing_before}")
        
        continuous_skewed_features = [
            'monthly_income', 'total_assets', 'deposit_balance', 
            'financial_balance', 'fund_balance', 'insurance_balance',
            'credit_card_monthly_expense', 'app_financial_view_time'
        ]
        
        for feature in continuous_skewed_features:
            if feature in features.columns and features[feature].isnull().any():
                median_val = sample_df[feature].median()
                missing_count = features[feature].isnull().sum()
                features[feature] = features[feature].fillna(median_val)
                print(f"      {feature}: 填充 {missing_count} 个缺失值，使用中位数 {median_val:.2f}")
        
        if 'age' in features.columns and features['age'].isnull().any():
            mean_val = sample_df['age'].mean()
            missing_count = features['age'].isnull().sum()
            features['age'] = features['age'].fillna(mean_val)
            print(f"      age: 填充 {missing_count} 个缺失值，使用均值 {mean_val:.2f}")
        
        count_features = [
            'product_count', 'financial_repurchase_count', 'app_login_count'
        ]
        
        for feature in count_features:
            if feature in features.columns and features[feature].isnull().any():
                mode_val = sample_df[feature].mode()[0]
                missing_count = features[feature].isnull().sum()
                features[feature] = features[feature].fillna(mode_val)
                print(f"      {feature}: 填充 {missing_count} 个缺失值，使用众数 {mode_val}")
        
        binary_flag_features = [
            'has_deposit', 'has_financial', 'has_fund', 'has_insurance'
        ]
        
        for feature in binary_flag_features:
            if feature in features.columns and features[feature].isnull().any():
                missing_count = features[feature].isnull().sum()
                features[feature] = features[feature].fillna(0)
                print(f"      {feature}: 填充 {missing_count} 个缺失值，使用0（业务含义：无此产品）")
        
        total_missing_after = features.isnull().sum().sum()
        print(f"   填充后总缺失值数量: {total_missing_after}")
    
    print(f"\n   特征数量: {len(features.columns)}")
    print(f"   特征列表: {list(features.columns)}")
    
    print("\n   【特征类型与填充策略说明】")
    print("   " + "-" * 55)
    print("""
   1. 连续数值型特征（偏态分布）- 使用中位数填充:
      - monthly_income, total_assets, deposit_balance, financial_balance
      - fund_balance, insurance_balance, credit_card_monthly_expense
      - app_financial_view_time
      原因：这些特征通常呈右偏分布，中位数对异常值更鲁棒

   2. 连续数值型特征（近似正态分布）- 使用均值填充:
      - age
      原因：年龄分布相对对称，均值具有代表性

   3. 计数类特征 - 使用众数填充:
      - product_count, financial_repurchase_count, app_login_count
      原因：计数特征为整数，众数更符合实际业务场景

   4. 二进制标志特征 - 使用0填充:
      - has_deposit, has_financial, has_fund, has_insurance
      原因：0表示"没有该产品/行为"，符合业务逻辑
   """)
    
    print("\n5. 标准化数据...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features)
    print(f"   标准化后数据形状: {X_scaled.shape}")
    
    n_clusters = config.get('n_clusters', 5)
    print(f"\n6. 执行K-Means聚类 (k={n_clusters})...")
    kmeans = KMeans(
        n_clusters=n_clusters, 
        random_state=config.get('random_state', 42), 
        n_init=10
    )
    labels = kmeans.fit_predict(X_scaled)
    
    sample_df['cluster'] = labels
    
    print(f"   惯性值 (Inertia): {kmeans.inertia_:.2f}")
    
    print("\n7. 分析各聚类...")
    cluster_counts = sample_df['cluster'].value_counts().sort_index()
    print("\n   各聚类客户数量:")
    for cluster, count in cluster_counts.items():
        percentage = (count / len(sample_df)) * 100
        print(f"      聚类 {cluster}: {count} 位客户 ({percentage:.2f}%)")
    
    print("\n8. 各聚类特征统计:")
    print("=" * 100)
    
    for cluster in range(n_clusters):
        cluster_data = sample_df[sample_df['cluster'] == cluster]
        
        print(f"\n【聚类 {cluster}】")
        print(f"   客户数量: {len(cluster_data)}")
        print(f"   平均年龄: {cluster_data['age'].mean():.1f} 岁")
        print(f"   平均月收入: ¥{cluster_data['monthly_income'].mean():,.2f}")
        print(f"   平均总资产: ¥{cluster_data['total_assets'].mean():,.2f}")
        print(f"   平均产品持有量: {cluster_data['product_count'].mean():.1f} 个")
        print(f"   平均复购次数: {cluster_data['financial_repurchase_count'].mean():.1f} 次")
        print(f"   平均信用卡消费: ¥{cluster_data['credit_card_monthly_expense'].mean():,.2f}")
        print(f"   平均APP登录次数: {cluster_data['app_login_count'].mean():.1f} 次")
    
    print("\n9. 为聚类命名...")
    overall_avg = {
        'avg_age': sample_df['age'].mean(),
        'avg_monthly_income': sample_df['monthly_income'].mean(),
        'avg_total_assets': sample_df['total_assets'].mean(),
        'avg_repurchase_count': sample_df['financial_repurchase_count'].mean(),
        'avg_credit_card_expense': sample_df['credit_card_monthly_expense'].mean(),
        'avg_app_login_count': sample_df['app_login_count'].mean(),
    }
    
    cluster_names = {}
    for cluster in range(n_clusters):
        cluster_data = sample_df[sample_df['cluster'] == cluster]
        
        is_high_repurchase = cluster_data['financial_repurchase_count'].mean() > overall_avg['avg_repurchase_count'] * 1.5
        is_young = cluster_data['age'].mean() < overall_avg['avg_age'] * 0.9
        is_high_spending = cluster_data['credit_card_monthly_expense'].mean() > overall_avg['avg_credit_card_expense'] * 1.3
        is_high_assets = cluster_data['total_assets'].mean() > overall_avg['avg_total_assets'] * 1.3
        is_high_income = cluster_data['monthly_income'].mean() > overall_avg['avg_monthly_income'] * 1.3
        is_active = cluster_data['app_login_count'].mean() > overall_avg['avg_app_login_count'] * 1.3
        
        if is_high_repurchase and is_active:
            name = "高复购活跃客户"
        elif is_young and is_high_spending:
            name = "年轻高消费客户"
        elif is_high_income and is_high_assets:
            name = "高净值潜力客户"
        elif cluster_data['marriage_status'].value_counts(normalize=True).get('已婚', 0) > 0.6:
            name = "中产家庭客户"
        else:
            name = "稳健型基础客户"
        
        cluster_names[cluster] = name
        print(f"   聚类 {cluster}: {name}")
    
    sample_df['cluster_name'] = sample_df['cluster'].map(cluster_names)
    
    print("\n10. 保存结果...")
    result_path = get_output_path(config, 'test_kmeans_result.csv')
    sample_df.to_csv(result_path, index=False, encoding='utf-8-sig')
    print(f"   结果已保存至: {result_path}")
    
    print("\n11. 生成可视化...")
    print("   执行PCA降维...")
    pca = PCA(n_components=2, random_state=config.get('random_state', 42))
    X_pca = pca.fit_transform(X_scaled)
    
    plt.figure(figsize=(12, 10))
    colors = plt.cm.Set1(np.linspace(0, 1, n_clusters))
    
    for cluster in range(n_clusters):
        mask = labels == cluster
        plt.scatter(
            X_pca[mask, 0], 
            X_pca[mask, 1], 
            c=[colors[cluster]],
            label=cluster_names.get(cluster, f'聚类{cluster}'),
            alpha=0.6,
            s=30,
            edgecolors='none'
        )
    
    plt.xlabel(f'PCA 主成分 1 (解释方差: {pca.explained_variance_ratio_[0]:.2%})', fontsize=12)
    plt.ylabel(f'PCA 主成分 2 (解释方差: {pca.explained_variance_ratio_[1]:.2%})', fontsize=12)
    plt.title('K-Means 客户聚类结果可视化 (PCA降维)', fontsize=14, fontweight='bold')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    pca_plot_path = get_output_path(config, 'test_kmeans_pca.png')
    plt.savefig(pca_plot_path, dpi=300, bbox_inches='tight')
    print(f"   PCA可视化图已保存至: {pca_plot_path}")
    plt.close()
    
    print("\n" + "=" * 80)
    print("简化版测试完成！")
    print("=" * 80)
    print(f"""
输出文件:
1. {result_path} - 聚类结果数据
2. {pca_plot_path} - PCA可视化图

接下来步骤:
- 可以运行完整版本: python kmeans_customer_segmentation.py
- 完整版本会处理全部数据并生成详细的分析报告
""")
    
    return {
        'sample_df': sample_df,
        'cluster_names': cluster_names,
        'kmeans_model': kmeans,
        'scaler': scaler
    }

if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and (sys.argv[1] == '-h' or sys.argv[1] == '--help'):
        print_usage()
    else:
        result = main()
