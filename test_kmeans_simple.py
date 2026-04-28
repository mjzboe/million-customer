import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import os
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 80)
print("K-Means聚类分析 - 简化测试版")
print("=" * 80)

print("\n1. 加载数据...")
base_df = pd.read_csv('customer_base.csv', encoding='utf-8')
behavior_df = pd.read_csv('customer_behavior_assets.csv', encoding='utf-8')

print(f"   客户基本信息: {len(base_df)} 条记录")
print(f"   客户行为资产: {len(behavior_df)} 条记录")

print("\n2. 合并数据...")
merged_df = pd.merge(behavior_df, base_df, on='customer_id', how='left')
print(f"   合并后数据: {len(merged_df)} 条记录")

print("\n3. 采样数据（使用10000条记录进行快速测试）...")
sample_df = merged_df.sample(n=min(10000, len(merged_df)), random_state=42)
print(f"   采样后数据: {len(sample_df)} 条记录")

print("\n4. 构建聚类特征...")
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

features = features.fillna(0)

print(f"   特征数量: {len(features.columns)}")
print(f"   特征列表: {list(features.columns)}")

print("\n5. 标准化数据...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(features)
print(f"   标准化后数据形状: {X_scaled.shape}")

print("\n6. 执行K-Means聚类 (k=5)...")
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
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

for cluster in range(5):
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
for cluster in range(5):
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
sample_df.to_csv('test_kmeans_result.csv', index=False, encoding='utf-8-sig')
print("   结果已保存至: test_kmeans_result.csv")

print("\n11. 生成可视化...")
print("   执行PCA降维...")
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(12, 10))
colors = plt.cm.Set1(np.linspace(0, 1, 5))

for cluster in range(5):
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

plt.savefig('test_kmeans_pca.png', dpi=300, bbox_inches='tight')
print("   PCA可视化图已保存至: test_kmeans_pca.png")
plt.close()

print("\n" + "=" * 80)
print("简化版测试完成！")
print("=" * 80)
print(f"""
输出文件:
1. test_kmeans_result.csv - 聚类结果数据
2. test_kmeans_pca.png - PCA可视化图

接下来步骤:
- 可以运行完整版本: python kmeans_customer_segmentation.py
- 完整版本会处理全部12万条数据并生成详细的分析报告
""")
