import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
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

def load_and_preprocess_data(config=None):
    if config is None:
        config = load_config()
    
    base_path, behavior_path = get_data_path(config)
    
    print("正在加载数据...")
    print(f"  客户基本信息表路径: {base_path}")
    print(f"  客户行为资产表路径: {behavior_path}")
    
    if not os.path.exists(base_path):
        raise FileNotFoundError(f"找不到客户基本信息表: {base_path}")
    if not os.path.exists(behavior_path):
        raise FileNotFoundError(f"找不到客户行为资产表: {behavior_path}")
    
    base_df = pd.read_csv(base_path, encoding='utf-8')
    behavior_df = pd.read_csv(behavior_path, encoding='utf-8')
    
    print(f"  客户基本信息表: {len(base_df)} 条记录")
    print(f"  客户行为资产表: {len(behavior_df)} 条记录")
    
    print("\n正在合并数据...")
    merged_df = pd.merge(behavior_df, base_df, on='customer_id', how='left')
    
    print("正在处理缺失值...")
    merged_df['contact_result'] = merged_df['contact_result'].fillna('未联系')
    
    print("正在创建时间特征...")
    merged_df['stat_month_dt'] = pd.to_datetime(merged_df['stat_month'])
    merged_df['open_account_date_dt'] = pd.to_datetime(merged_df['open_account_date'])
    merged_df['account_age_months'] = (merged_df['stat_month_dt'] - merged_df['open_account_date_dt']).dt.days / 30
    
    print("数据加载和预处理完成！")
    return merged_df

def smart_fill_missing_values(features, df):
    """
    智能填充缺失值 - 根据特征类型使用不同的填充策略
    
    填充策略:
    - 连续数值型特征（偏态分布）: 使用中位数填充（对异常值更鲁棒）
    - 连续数值型特征（近似正态分布）: 使用均值填充
    - 分类数值型特征（计数类）: 使用众数填充
    - 二进制标志特征（flag）: 使用0填充（业务含义：没有该产品/行为）
    - 编码后的分类特征: 使用众数填充
    
    参数:
        features: 特征DataFrame
        df: 原始数据DataFrame（用于计算统计量）
    
    返回:
        填充后的特征DataFrame
    """
    print("\n正在执行智能缺失值填充...")
    
    total_missing_before = features.isnull().sum().sum()
    if total_missing_before == 0:
        print("  ✓ 数据完整，无缺失值需要填充")
        return features
    
    print(f"  填充前总缺失值数量: {total_missing_before}")
    
    fill_report = []
    
    continuous_skewed_features = [
        'monthly_income', 'total_assets', 'deposit_balance', 
        'financial_balance', 'fund_balance', 'insurance_balance',
        'credit_card_monthly_expense', 'app_financial_view_time',
        'account_age_months'
    ]
    
    for feature in continuous_skewed_features:
        if feature in features.columns and features[feature].isnull().any():
            median_val = df[feature].median() if feature in df.columns else features[feature].median()
            missing_count = features[feature].isnull().sum()
            features[feature] = features[feature].fillna(median_val)
            fill_report.append(f"    {feature}: 填充 {missing_count} 个缺失值，使用中位数 {median_val:.2f}")
    
    continuous_normal_features = ['age']
    
    for feature in continuous_normal_features:
        if feature in features.columns and features[feature].isnull().any():
            mean_val = df[feature].mean() if feature in df.columns else features[feature].mean()
            missing_count = features[feature].isnull().sum()
            features[feature] = features[feature].fillna(mean_val)
            fill_report.append(f"    {feature}: 填充 {missing_count} 个缺失值，使用均值 {mean_val:.2f}")
    
    count_features = [
        'product_count', 'financial_repurchase_count', 
        'investment_monthly_count', 'app_login_count', 
        'app_product_compare_count'
    ]
    
    for feature in count_features:
        if feature in features.columns and features[feature].isnull().any():
            mode_val = df[feature].mode()[0] if feature in df.columns else features[feature].mode()[0]
            missing_count = features[feature].isnull().sum()
            features[feature] = features[feature].fillna(mode_val)
            fill_report.append(f"    {feature}: 填充 {missing_count} 个缺失值，使用众数 {mode_val}")
    
    binary_flag_features = [
        'has_deposit', 'has_financial', 'has_fund', 'has_insurance'
    ]
    
    for feature in binary_flag_features:
        if feature in features.columns and features[feature].isnull().any():
            missing_count = features[feature].isnull().sum()
            features[feature] = features[feature].fillna(0)
            fill_report.append(f"    {feature}: 填充 {missing_count} 个缺失值，使用0（业务含义：无此产品）")
    
    encoded_categorical_features = ['is_married', 'is_male', 'contact_success']
    
    for feature in encoded_categorical_features:
        if feature in features.columns and features[feature].isnull().any():
            mode_val = features[feature].mode()[0]
            missing_count = features[feature].isnull().sum()
            features[feature] = features[feature].fillna(mode_val)
            fill_report.append(f"    {feature}: 填充 {missing_count} 个缺失值，使用众数 {mode_val}")
    
    total_missing_after = features.isnull().sum().sum()
    
    if fill_report:
        print("  填充详情:")
        for item in fill_report:
            print(item)
    
    print(f"  填充后总缺失值数量: {total_missing_after}")
    
    if total_missing_after > 0:
        remaining_missing = features.isnull().sum()
        remaining_missing = remaining_missing[remaining_missing > 0]
        print(f"  ⚠ 警告: 仍有 {total_missing_after} 个缺失值未处理:")
        for col, count in remaining_missing.items():
            print(f"    {col}: {count} 个")
    
    return features

def analyze_data_quality(df, features_list):
    """
    分析数据质量，包括缺失值、异常值等
    
    参数:
        df: 数据DataFrame
        features_list: 要分析的特征列表
    
    返回:
        数据质量报告字典
    """
    print("\n正在分析数据质量...")
    
    quality_report = {
        'total_records': len(df),
        'features_analyzed': len(features_list),
        'missing_summary': {},
        'outlier_summary': {},
        'distribution_summary': {}
    }
    
    print(f"  总记录数: {len(df)}")
    print(f"  分析特征数: {len(features_list)}")
    
    missing_features = []
    for feature in features_list:
        if feature in df.columns:
            missing_count = df[feature].isnull().sum()
            missing_pct = (missing_count / len(df)) * 100
            quality_report['missing_summary'][feature] = {
                'count': missing_count,
                'percentage': missing_pct
            }
            
            if missing_count > 0:
                missing_features.append(f"    {feature}: {missing_count} ({missing_pct:.2f}%)")
                
                if pd.api.types.is_numeric_dtype(df[feature]):
                    skewness = df[feature].skew()
                    mean_val = df[feature].mean()
                    median_val = df[feature].median()
                    
                    quality_report['distribution_summary'][feature] = {
                        'skewness': skewness,
                        'mean': mean_val,
                        'median': median_val,
                        'recommended_fill': 'median' if abs(skewness) > 0.5 else 'mean'
                    }
    
    if missing_features:
        print("  存在缺失值的特征:")
        for item in missing_features:
            print(item)
    else:
        print("  ✓ 所有分析特征均无缺失值")
    
    return quality_report

def create_clustering_features(df):
    print("\n正在构建聚类特征...")
    
    features_to_analyze = [
        'age', 'monthly_income', 'total_assets', 'deposit_balance',
        'financial_balance', 'fund_balance', 'insurance_balance',
        'product_count', 'financial_repurchase_count', 'credit_card_monthly_expense',
        'investment_monthly_count', 'app_login_count', 'app_financial_view_time',
        'app_product_compare_count', 'deposit_flag', 'financial_flag', 
        'fund_flag', 'insurance_flag', 'marriage_status', 'gender', 'contact_result'
    ]
    
    quality_report = analyze_data_quality(df, features_to_analyze)
    
    features = pd.DataFrame()
    
    print("\n正在提取特征...")
    
    features['age'] = df['age']
    features['monthly_income'] = df['monthly_income']
    features['account_age_months'] = df['account_age_months']
    
    features['total_assets'] = df['total_assets']
    features['deposit_balance'] = df['deposit_balance']
    features['financial_balance'] = df['financial_balance']
    features['fund_balance'] = df['fund_balance']
    features['insurance_balance'] = df['insurance_balance']
    
    features['product_count'] = df['product_count']
    features['financial_repurchase_count'] = df['financial_repurchase_count']
    features['credit_card_monthly_expense'] = df['credit_card_monthly_expense']
    features['investment_monthly_count'] = df['investment_monthly_count']
    
    features['app_login_count'] = df['app_login_count']
    features['app_financial_view_time'] = df['app_financial_view_time']
    features['app_product_compare_count'] = df['app_product_compare_count']
    
    features['has_deposit'] = df['deposit_flag']
    features['has_financial'] = df['financial_flag']
    features['has_fund'] = df['fund_flag']
    features['has_insurance'] = df['insurance_flag']
    
    features['is_married'] = (df['marriage_status'] == '已婚').astype(int)
    features['is_male'] = (df['gender'] == '男').astype(int)
    
    features['contact_success'] = (df['contact_result'] == '成功').astype(int)
    
    features = smart_fill_missing_values(features, df)
    
    print(f"\n聚类特征构建完成，特征数量: {len(features.columns)}")
    print(f"特征列表: {list(features.columns)}")
    
    print("\n【特征类型与填充策略说明】")
    print("-" * 60)
    print("""
1. 连续数值型特征（偏态分布）- 使用中位数填充:
   - monthly_income, total_assets, deposit_balance, financial_balance
   - fund_balance, insurance_balance, credit_card_monthly_expense
   - app_financial_view_time, account_age_months
   原因：这些特征通常呈右偏分布，中位数对异常值更鲁棒

2. 连续数值型特征（近似正态分布）- 使用均值填充:
   - age
   原因：年龄分布相对对称，均值具有代表性

3. 计数类特征 - 使用众数填充:
   - product_count, financial_repurchase_count, investment_monthly_count
   - app_login_count, app_product_compare_count
   原因：计数特征为整数，众数更符合实际业务场景

4. 二进制标志特征 - 使用0填充:
   - has_deposit, has_financial, has_fund, has_insurance
   原因：0表示"没有该产品/行为"，符合业务逻辑

5. 编码后的分类特征 - 使用众数填充:
   - is_married, is_male, contact_success
   原因：使用最常见的类别填充，保持数据分布一致性
""")
    
    return features

def find_optimal_clusters(X_scaled, max_clusters=10, config=None):
    print("\n正在使用肘部法和轮廓系数寻找最优聚类数...")
    
    if config is None:
        config = DEFAULT_CONFIG
    
    inertias = []
    silhouette_scores = []
    cluster_range = range(2, max_clusters + 1)
    
    for k in cluster_range:
        kmeans = KMeans(n_clusters=k, random_state=config.get('random_state', 42), n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        inertias.append(kmeans.inertia_)
        silhouette_avg = silhouette_score(X_scaled, labels)
        silhouette_scores.append(silhouette_avg)
        print(f"  聚类数 k={k}: 轮廓系数={silhouette_avg:.4f}")
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1 = axes[0]
    ax1.plot(cluster_range, inertias, 'bo-', linewidth=2, markersize=8)
    ax1.set_xlabel('聚类数量 (k)', fontsize=12)
    ax1.set_ylabel('惯性 (Inertia)', fontsize=12)
    ax1.set_title('肘部法 - 寻找最优聚类数', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    for i, (k, inertia) in enumerate(zip(cluster_range, inertias)):
        ax1.annotate(f'{inertia:.0f}', (k, inertia), textcoords="offset points", xytext=(0,10), ha='center', fontsize=8)
    
    ax2 = axes[1]
    ax2.plot(cluster_range, silhouette_scores, 'ro-', linewidth=2, markersize=8)
    ax2.set_xlabel('聚类数量 (k)', fontsize=12)
    ax2.set_ylabel('轮廓系数 (Silhouette Score)', fontsize=12)
    ax2.set_title('轮廓系数 - 评估聚类质量', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    
    for i, (k, score) in enumerate(zip(cluster_range, silhouette_scores)):
        ax2.annotate(f'{score:.3f}', (k, score), textcoords="offset points", xytext=(0,10), ha='center', fontsize=8)
    
    plt.tight_layout()
    optimal_plot_path = get_output_path(config, 'kmeans_optimal_clusters.png')
    plt.savefig(optimal_plot_path, dpi=300, bbox_inches='tight')
    print(f"\n  最优聚类数分析图已保存至: {optimal_plot_path}")
    plt.close()
    
    optimal_k_silhouette = cluster_range[np.argmax(silhouette_scores)]
    print(f"\n基于轮廓系数的最优聚类数: k={optimal_k_silhouette}")
    print(f"最大轮廓系数: {max(silhouette_scores):.4f}")
    
    return optimal_k_silhouette, inertias, silhouette_scores

def perform_kmeans_clustering(X_scaled, feature_names, n_clusters=5, config=None):
    print(f"\n正在执行K-Means聚类分析 (k={n_clusters})...")
    
    if config is None:
        config = DEFAULT_CONFIG
    
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=config.get('random_state', 42),
        n_init=10
    )
    
    labels = kmeans.fit_predict(X_scaled)
    
    silhouette_avg = silhouette_score(X_scaled, labels)
    print(f"  轮廓系数: {silhouette_avg:.4f}")
    print(f"  惯性值: {kmeans.inertia_:.2f}")
    
    cluster_counts = pd.Series(labels).value_counts().sort_index()
    print("\n  各聚类客户数量:")
    for cluster, count in cluster_counts.items():
        percentage = (count / len(labels)) * 100
        print(f"    聚类 {cluster}: {count} 位客户 ({percentage:.2f}%)")
    
    return kmeans, labels

def analyze_clusters(df, features_df, labels, n_clusters, config=None):
    print("\n正在分析各聚类特征...")
    
    if config is None:
        config = DEFAULT_CONFIG
    
    result_df = df.copy()
    result_df['cluster'] = labels
    
    feature_cols = features_df.columns.tolist()
    
    cluster_analysis = pd.DataFrame()
    
    for cluster in range(n_clusters):
        cluster_data = result_df[result_df['cluster'] == cluster]
        
        cluster_stats = {}
        cluster_stats['cluster'] = cluster
        cluster_stats['count'] = len(cluster_data)
        cluster_stats['percentage'] = (len(cluster_data) / len(result_df)) * 100
        
        for col in feature_cols:
            if col in cluster_data.columns:
                cluster_stats[f'{col}_mean'] = cluster_data[col].mean()
                cluster_stats[f'{col}_median'] = cluster_data[col].median()
                cluster_stats[f'{col}_std'] = cluster_data[col].std()
        
        cluster_stats['avg_age'] = cluster_data['age'].mean()
        cluster_stats['avg_monthly_income'] = cluster_data['monthly_income'].mean()
        cluster_stats['avg_total_assets'] = cluster_data['total_assets'].mean()
        cluster_stats['avg_product_count'] = cluster_data['product_count'].mean()
        cluster_stats['avg_repurchase_count'] = cluster_data['financial_repurchase_count'].mean()
        cluster_stats['avg_credit_card_expense'] = cluster_data['credit_card_monthly_expense'].mean()
        cluster_stats['avg_app_login_count'] = cluster_data['app_login_count'].mean()
        cluster_stats['avg_account_age_months'] = cluster_data['account_age_months'].mean()
        
        cluster_stats['marriage_rate'] = (cluster_data['marriage_status'] == '已婚').mean() * 100
        cluster_stats['male_ratio'] = (cluster_data['gender'] == '男').mean() * 100
        cluster_stats['contact_success_rate'] = (cluster_data['contact_result'] == '成功').mean() * 100
        
        occupation_dist = cluster_data['occupation_type'].value_counts(normalize=True) * 100
        for occ_type, percentage in occupation_dist.items():
            cluster_stats[f'occupation_{occ_type}'] = percentage
        
        lifecycle_dist = cluster_data['lifecycle_stage'].value_counts(normalize=True) * 100
        for stage, percentage in lifecycle_dist.items():
            cluster_stats[f'lifecycle_{stage}'] = percentage
        
        city_dist = cluster_data['city_level'].value_counts(normalize=True) * 100
        for city, percentage in city_dist.items():
            cluster_stats[f'city_{city}'] = percentage
        
        asset_dist = cluster_data['asset_level'].value_counts(normalize=True) * 100
        for level, percentage in asset_dist.items():
            cluster_stats[f'asset_{level}'] = percentage
        
        cluster_analysis = pd.concat([cluster_analysis, pd.DataFrame([cluster_stats])], ignore_index=True)
    
    print("\n聚类分析结果摘要:")
    print("=" * 120)
    
    for cluster in range(n_clusters):
        cluster_row = cluster_analysis[cluster_analysis['cluster'] == cluster].iloc[0]
        
        print(f"\n【聚类 {cluster}】 - {int(cluster_row['count'])} 位客户 ({cluster_row['percentage']:.2f}%)")
        print("-" * 80)
        print(f"  平均年龄: {cluster_row['avg_age']:.1f} 岁")
        print(f"  平均月收入: ¥{cluster_row['avg_monthly_income']:,.2f}")
        print(f"  平均总资产: ¥{cluster_row['avg_total_assets']:,.2f}")
        print(f"  平均产品持有量: {cluster_row['avg_product_count']:.1f} 个")
        print(f"  平均理财复购次数: {cluster_row['avg_repurchase_count']:.1f} 次")
        print(f"  平均信用卡月消费: ¥{cluster_row['avg_credit_card_expense']:,.2f}")
        print(f"  平均APP登录次数: {cluster_row['avg_app_login_count']:.1f} 次")
        print(f"  平均账户年龄: {cluster_row['avg_account_age_months']:.1f} 个月")
        print(f"  已婚比例: {cluster_row['marriage_rate']:.1f}%")
        print(f"  男性比例: {cluster_row['male_ratio']:.1f}%")
        print(f"  营销成功率: {cluster_row['contact_success_rate']:.1f}%")
    
    csv_path = get_output_path(config, 'kmeans_cluster_analysis.csv')
    cluster_analysis.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"\n  详细聚类分析数据已保存至: {csv_path}")
    
    result_df.to_csv(get_output_path(config, 'customer_cluster_labels.csv'), 
                     columns=['customer_id', 'cluster'], 
                     index=False, encoding='utf-8-sig')
    print(f"  客户聚类标签已保存至: {get_output_path(config, 'customer_cluster_labels.csv')}")
    
    return cluster_analysis, result_df

def name_clusters(cluster_analysis, n_clusters):
    print("\n正在为各聚类命名和制定营销策略...")
    
    cluster_names = {}
    cluster_strategies = {}
    
    overall_avg = {
        'avg_age': cluster_analysis['avg_age'].mean(),
        'avg_monthly_income': cluster_analysis['avg_monthly_income'].mean(),
        'avg_total_assets': cluster_analysis['avg_total_assets'].mean(),
        'avg_repurchase_count': cluster_analysis['avg_repurchase_count'].mean(),
        'avg_credit_card_expense': cluster_analysis['avg_credit_card_expense'].mean(),
        'avg_app_login_count': cluster_analysis['avg_app_login_count'].mean(),
        'avg_product_count': cluster_analysis['avg_product_count'].mean(),
        'marriage_rate': cluster_analysis['marriage_rate'].mean()
    }
    
    for cluster in range(n_clusters):
        row = cluster_analysis[cluster_analysis['cluster'] == cluster].iloc[0]
        
        is_high_income = row['avg_monthly_income'] > overall_avg['avg_monthly_income'] * 1.3
        is_high_assets = row['avg_total_assets'] > overall_avg['avg_total_assets'] * 1.3
        is_high_repurchase = row['avg_repurchase_count'] > overall_avg['avg_repurchase_count'] * 1.5
        is_young = row['avg_age'] < overall_avg['avg_age'] * 0.9
        is_married = row['marriage_rate'] > overall_avg['marriage_rate'] * 1.2
        is_high_spending = row['avg_credit_card_expense'] > overall_avg['avg_credit_card_expense'] * 1.3
        is_active = row['avg_app_login_count'] > overall_avg['avg_app_login_count'] * 1.3
        is_high_product = row['avg_product_count'] > overall_avg['avg_product_count'] * 1.3
        
        if is_high_repurchase and is_active and is_high_product:
            name = "高复购活跃客户"
            strategy = """【高复购活跃客户】
- 客户特征：理财复购次数高，APP活跃度高，产品持有量大
- 营销策略：
  1. 忠诚度计划：推出专属VIP会员体系，提供积分兑换和专属优惠
  2. 产品推荐：优先推荐高收益理财产品、基金定投计划
  3. 服务升级：提供专属理财顾问，定期举办投资沙龙
  4. 激励机制：推荐新客户奖励，复购额外返利
- 触达渠道：APP推送、专属短信、理财顾问一对一线下服务
- 预期目标：提升复购率至60%以上，客户留存率95%"""
        
        elif is_married and is_high_income and is_high_assets:
            name = "中产家庭客户"
            strategy = """【中产家庭客户】
- 客户特征：已婚比例高，收入稳定，资产规模中等偏上
- 营销策略：
  1. 家庭理财规划：提供家庭资产配置方案，包括教育基金、养老规划
  2. 保险推荐：重点推荐家庭保障型保险（重疾险、教育险、年金险）
  3. 稳健投资：推荐稳健型理财产品、债券基金、结构性存款
  4. 子女教育：推出教育储蓄计划、留学金融服务
- 触达渠道：APP消息、电话营销、线下支行活动
- 预期目标：家庭资产配置渗透率提升至40%，保险购买率提升25%"""
        
        elif is_young and is_high_spending and is_active:
            name = "年轻高消费客户"
            strategy = """【年轻高消费客户】
- 客户特征：年龄较小，信用卡消费高，APP活跃度高
- 营销策略：
  1. 消费金融：推荐信用卡分期、消费贷款、现金贷产品
  2. 碎片化理财：推出小额理财产品、零钱理财、基金定投（低门槛）
  3. 场景化营销：结合消费场景（购物、旅游、教育）推出优惠活动
  4. 社交传播：利用社交媒体、KOL推荐，设计裂变营销活动
- 触达渠道：APP弹窗、社交媒体广告、短视频营销、个性化推送
- 预期目标：消费金融产品使用率提升35%，小额理财渗透率提升20%"""
        
        elif is_high_income and is_high_assets:
            name = "高净值潜力客户"
            strategy = """【高净值潜力客户】
- 客户特征：高收入，高资产，但可能活跃度一般
- 营销策略：
  1. 高端产品推荐：私募产品、信托计划、家族财富管理服务
  2. 专属服务：私人银行服务、专属理财顾问、机场贵宾厅等权益
  3. 资产传承：提供遗嘱公证、家族信托、保险金信托服务
  4. 圈层营销：举办高端沙龙、高尔夫活动、艺术品鉴赏会
- 触达渠道：私人银行顾问、专属邀请函、高端活动邀请
- 预期目标：私人银行客户转化率提升15%，高端产品购买率提升25%"""
        
        else:
            name = "稳健型基础客户"
            strategy = """【稳健型基础客户】
- 客户特征：各项指标较为平均，风险偏好较低
- 营销策略：
  1. 基础理财教育：通过APP推送理财知识，培养理财意识
  2. 入门产品推荐：推荐低风险产品（定期存款、货币基金、国债）
  3. 渐进式引导：通过小额体验活动，逐步引导尝试更高收益产品
  4. 服务优化：简化操作流程，提供便捷的线上服务
- 触达渠道：APP消息、短信提醒、线上教育内容
- 预期目标：理财参与率提升30%，客户活跃度提升20%"""
        
        cluster_names[cluster] = name
        cluster_strategies[cluster] = strategy
    
    print("\n" + "=" * 120)
    print("聚类命名结果:")
    print("=" * 120)
    for cluster, name in cluster_names.items():
        row = cluster_analysis[cluster_analysis['cluster'] == cluster].iloc[0]
        print(f"\n聚类 {cluster}: {name} ({int(row['count'])} 位客户，占比 {row['percentage']:.2f}%)")
        print("-" * 80)
        print(cluster_strategies[cluster])
    
    return cluster_names, cluster_strategies

def visualize_clusters(X_scaled, labels, n_clusters, feature_names, cluster_names, config=None):
    print("\n正在生成聚类可视化图表...")
    
    if config is None:
        config = DEFAULT_CONFIG
    
    print("  执行PCA降维...")
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    
    print(f"  PCA explained variance ratio: {pca.explained_variance_ratio_}")
    
    plt.figure(figsize=(12, 10))
    
    colors = plt.cm.Set1(np.linspace(0, 1, n_clusters))
    
    for cluster in range(n_clusters):
        mask = labels == cluster
        plt.scatter(
            X_pca[mask, 0], 
            X_pca[mask, 1], 
            c=[colors[cluster]],
            label=f'{cluster_names.get(cluster, f"聚类 {cluster}")}',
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
    
    pca_plot_path = get_output_path(config, 'kmeans_pca_visualization.png')
    plt.savefig(pca_plot_path, dpi=300, bbox_inches='tight')
    print(f"  PCA聚类可视化图已保存至: {pca_plot_path}")
    plt.close()
    
    return pca_plot_path

def visualize_cluster_features(cluster_analysis, feature_names, cluster_names, config=None):
    print("\n正在生成聚类特征对比图...")
    
    if config is None:
        config = DEFAULT_CONFIG
    
    key_features = [
        'avg_age', 
        'avg_monthly_income', 
        'avg_total_assets', 
        'avg_product_count',
        'avg_repurchase_count',
        'avg_credit_card_expense',
        'avg_app_login_count'
    ]
    
    feature_labels = {
        'avg_age': '平均年龄',
        'avg_monthly_income': '月收入',
        'avg_total_assets': '总资产',
        'avg_product_count': '产品持有量',
        'avg_repurchase_count': '复购次数',
        'avg_credit_card_expense': '信用卡消费',
        'avg_app_login_count': 'APP登录次数'
    }
    
    n_clusters = len(cluster_names)
    n_features = len(key_features)
    
    fig, axes = plt.subplots(3, 3, figsize=(18, 15))
    axes = axes.flatten()
    
    colors = plt.cm.Set1(np.linspace(0, 1, n_clusters))
    
    for idx, feature in enumerate(key_features):
        if idx >= len(axes):
            break
        
        ax = axes[idx]
        
        values = [cluster_analysis[cluster_analysis['cluster'] == c][feature].iloc[0] for c in range(n_clusters)]
        cluster_labels = [cluster_names.get(c, f'聚类{c}') for c in range(n_clusters)]
        
        bars = ax.bar(range(n_clusters), values, color=colors, edgecolor='none')
        
        ax.set_xlabel('客户群组', fontsize=10)
        ax.set_ylabel(feature_labels.get(feature, feature), fontsize=10)
        ax.set_title(f'{feature_labels.get(feature, feature)} 群组对比', fontsize=12, fontweight='bold')
        ax.set_xticks(range(n_clusters))
        ax.set_xticklabels(cluster_labels, rotation=45, ha='right', fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')
        
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width()/2.,
                height * 1.02,
                f'{height:,.0f}' if height > 1000 else f'{height:.1f}',
                ha='center',
                va='bottom',
                fontsize=8
            )
    
    for idx in range(len(key_features), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    feature_plot_path = get_output_path(config, 'kmeans_cluster_features.png')
    plt.savefig(feature_plot_path, dpi=300, bbox_inches='tight')
    print(f"  聚类特征对比图已保存至: {feature_plot_path}")
    plt.close()
    
    return feature_plot_path

def main():
    print("=" * 120)
    print("客户分群分析 - K-Means聚类算法")
    print("目标：将客户分为高复购、中产家庭、年轻高消费等群组，制定精准营销策略")
    print("=" * 120)
    
    config = load_config()
    
    print(f"\n配置信息:")
    print(f"  数据目录: {config.get('data_dir', '.')}")
    print(f"  输出目录: {config.get('output_dir', '.')}")
    print(f"  目标聚类数: {config.get('n_clusters', 5)}")
    print(f"  环境变量 DATA_DIR: {os.getenv('DATA_DIR', '未设置')}")
    print(f"  环境变量 OUTPUT_DIR: {os.getenv('OUTPUT_DIR', '未设置')}")
    
    df = load_and_preprocess_data(config)
    
    features_df = create_clustering_features(df)
    
    print("\n正在标准化数据...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features_df)
    print(f"  数据标准化完成，形状: {X_scaled.shape}")
    
    optimal_k, inertias, silhouette_scores = find_optimal_clusters(
        X_scaled, 
        max_clusters=10, 
        config=config
    )
    
    use_k = config.get('n_clusters', optimal_k)
    print(f"\n将使用聚类数 k={use_k} 进行分析")
    
    kmeans, labels = perform_kmeans_clustering(
        X_scaled, 
        features_df.columns.tolist(),
        n_clusters=use_k,
        config=config
    )
    
    cluster_analysis, result_df = analyze_clusters(
        df, 
        features_df, 
        labels, 
        n_clusters=use_k,
        config=config
    )
    
    cluster_names, cluster_strategies = name_clusters(cluster_analysis, n_clusters=use_k)
    
    result_df['cluster_name'] = result_df['cluster'].map(cluster_names)
    result_df['marketing_strategy'] = result_df['cluster'].map(cluster_strategies)
    
    named_result_path = get_output_path(config, 'customer_segmentation_result.csv')
    result_df.to_csv(named_result_path, index=False, encoding='utf-8-sig')
    print(f"\n带命名的客户分群结果已保存至: {named_result_path}")
    
    pca_plot_path = visualize_clusters(
        X_scaled, 
        labels, 
        n_clusters=use_k,
        feature_names=features_df.columns.tolist(),
        cluster_names=cluster_names,
        config=config
    )
    
    feature_plot_path = visualize_cluster_features(
        cluster_analysis,
        features_df.columns.tolist(),
        cluster_names,
        config=config
    )
    
    strategy_report = []
    strategy_report.append("=" * 120)
    strategy_report.append("客户分群分析报告 - K-Means聚类")
    strategy_report.append("=" * 120)
    strategy_report.append(f"\n分析时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    strategy_report.append(f"聚类数量: {use_k}")
    strategy_report.append(f"客户总数: {len(df)}")
    strategy_report.append(f"\n使用特征: {list(features_df.columns)}")
    
    strategy_report.append("\n" + "=" * 120)
    strategy_report.append("一、各群组基本信息")
    strategy_report.append("=" * 120)
    
    for cluster, name in cluster_names.items():
        row = cluster_analysis[cluster_analysis['cluster'] == cluster].iloc[0]
        strategy_report.append(f"\n【群组 {cluster}: {name}】")
        strategy_report.append(f"  客户数量: {int(row['count'])} 位")
        strategy_report.append(f"  占比: {row['percentage']:.2f}%")
        strategy_report.append(f"  平均年龄: {row['avg_age']:.1f} 岁")
        strategy_report.append(f"  平均月收入: ¥{row['avg_monthly_income']:,.2f}")
        strategy_report.append(f"  平均总资产: ¥{row['avg_total_assets']:,.2f}")
        strategy_report.append(f"  平均产品持有量: {row['avg_product_count']:.1f} 个")
        strategy_report.append(f"  平均复购次数: {row['avg_repurchase_count']:.1f} 次")
        strategy_report.append(f"  平均信用卡消费: ¥{row['avg_credit_card_expense']:,.2f}")
        strategy_report.append(f"  平均APP登录次数: {row['avg_app_login_count']:.1f} 次")
        strategy_report.append(f"  已婚比例: {row['marriage_rate']:.1f}%")
        strategy_report.append(f"  营销成功率: {row['contact_success_rate']:.1f}%")
    
    strategy_report.append("\n" + "=" * 120)
    strategy_report.append("二、各群组营销策略建议")
    strategy_report.append("=" * 120)
    
    for cluster, name in cluster_names.items():
        strategy_report.append(f"\n【群组 {cluster}: {name}】")
        strategy_report.append(cluster_strategies[cluster])
    
    strategy_report.append("\n" + "=" * 120)
    strategy_report.append("三、输出文件清单")
    strategy_report.append("=" * 120)
    strategy_report.append(f"\n1. customer_segmentation_result.csv - 完整客户分群结果（含群组名称和营销策略）")
    strategy_report.append(f"2. customer_cluster_labels.csv - 客户ID与聚类标签映射")
    strategy_report.append(f"3. kmeans_cluster_analysis.csv - 详细聚类分析统计数据")
    strategy_report.append(f"4. kmeans_optimal_clusters.png - 最优聚类数分析图（肘部法+轮廓系数）")
    strategy_report.append(f"5. kmeans_pca_visualization.png - 聚类结果PCA可视化图")
    strategy_report.append(f"6. kmeans_cluster_features.png - 各群组特征对比图")
    
    strategy_report.append("\n" + "=" * 120)
    strategy_report.append("四、使用建议")
    strategy_report.append("=" * 120)
    strategy_report.append("""
1. 动态更新：建议每月重新运行聚类分析，跟踪客户群组变化
2. 策略验证：对每个群组的营销策略进行A/B测试，优化效果
3. 高潜力关注：重点关注"高复购活跃客户"和"高净值潜力客户"
4. 风险预警：监控客户从高价值群组流向低价值群组的情况
5. 个性化服务：根据不同群组特征，提供差异化产品推荐和服务体验
""")
    
    report_path = get_output_path(config, 'customer_segmentation_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(strategy_report))
    print(f"\n客户分群分析报告已保存至: {report_path}")
    
    print("\n" + "=" * 120)
    print("K-Means客户分群分析完成！")
    print("=" * 120)
    print(f"\n主要输出文件：")
    print(f"  1. {named_result_path} - 完整客户分群结果")
    print(f"  2. {get_output_path(config, 'kmeans_cluster_analysis.csv')} - 聚类分析统计")
    print(f"  3. {pca_plot_path} - 聚类可视化图")
    print(f"  4. {feature_plot_path} - 特征对比图")
    print(f"  5. {report_path} - 详细分析报告")
    
    return {
        'cluster_analysis': cluster_analysis,
        'cluster_names': cluster_names,
        'cluster_strategies': cluster_strategies,
        'result_df': result_df,
        'kmeans_model': kmeans,
        'scaler': scaler
    }

def print_usage():
    usage = '''
使用方法:
    python kmeans_customer_segmentation.py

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
           "random_state": 42
       }
    
    3. 默认值:
       - 数据目录: 当前目录 (.)
       - 输出目录: 当前目录 (.)
       - 聚类数: 5

示例:
    # 使用环境变量 (Windows)
    set DATA_DIR=D:\\data
    set OUTPUT_DIR=D:\\output
    python kmeans_customer_segmentation.py
    
    # 使用环境变量 (Linux/Mac)
    export DATA_DIR=/path/to/data
    export OUTPUT_DIR=/path/to/output
    python kmeans_customer_segmentation.py
    
    # 使用配置文件
    echo {"data_dir": "./data", "output_dir": "./output", "n_clusters": 5} > kmeans_config.json
    python kmeans_customer_segmentation.py

聚类输出说明:
    程序会自动分析客户特征，将客户分为以下典型群组（根据实际数据可能有所不同）:
    1. 高复购活跃客户 - 理财复购次数高，APP活跃度高
    2. 中产家庭客户 - 已婚比例高，收入稳定
    3. 年轻高消费客户 - 年龄较小，信用卡消费高
    4. 高净值潜力客户 - 高收入，高资产
    5. 稳健型基础客户 - 风险偏好较低的基础客户
'''
    print(usage)

if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and (sys.argv[1] == '-h' or sys.argv[1] == '--help'):
        print_usage()
    else:
        result = main()
