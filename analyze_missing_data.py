import pandas as pd
import numpy as np
import os

print("=" * 80)
print("数据缺失值分析报告")
print("=" * 80)

base_df = pd.read_csv('customer_base.csv', encoding='utf-8')
behavior_df = pd.read_csv('customer_behavior_assets.csv', encoding='utf-8')

merged_df = pd.merge(behavior_df, base_df, on='customer_id', how='left')

print("\n【1. 基本信息表缺失值分析】")
print("-" * 60)
base_missing = base_df.isnull().sum()
base_missing_percent = (base_df.isnull().sum() / len(base_df)) * 100

for col in base_df.columns:
    missing_count = base_missing[col]
    missing_pct = base_missing_percent[col]
    if missing_count > 0:
        print(f"  {col}: {missing_count} 个缺失值 ({missing_pct:.2f}%)")
    else:
        print(f"  {col}: 无缺失值")

print("\n【2. 行为资产表缺失值分析】")
print("-" * 60)
behavior_missing = behavior_df.isnull().sum()
behavior_missing_percent = (behavior_df.isnull().sum() / len(behavior_df)) * 100

for col in behavior_df.columns:
    missing_count = behavior_missing[col]
    missing_pct = behavior_missing_percent[col]
    if missing_count > 0:
        print(f"  {col}: {missing_count} 个缺失值 ({missing_pct:.2f}%)")
    else:
        print(f"  {col}: 无缺失值")

print("\n【3. 聚类特征分析】")
print("-" * 60)

clustering_features = [
    'age', 'monthly_income', 
    'total_assets', 'deposit_balance', 'financial_balance', 
    'fund_balance', 'insurance_balance',
    'product_count', 'financial_repurchase_count', 
    'credit_card_monthly_expense', 'investment_monthly_count',
    'app_login_count', 'app_financial_view_time', 
    'app_product_compare_count',
    'deposit_flag', 'financial_flag', 'fund_flag', 'insurance_flag',
    'marriage_status', 'gender', 'contact_result'
]

print("\n各特征类型和统计信息:")
print("=" * 100)

for col in clustering_features:
    if col not in merged_df.columns:
        print(f"\n  [警告] 列 {col} 不存在于合并后的数据中")
        continue
    
    col_data = merged_df[col]
    missing_count = col_data.isnull().sum()
    missing_pct = (missing_count / len(col_data)) * 100
    
    print(f"\n  特征: {col}")
    print(f"  - 数据类型: {col_data.dtype}")
    print(f"  - 缺失值: {missing_count} ({missing_pct:.2f}%)")
    
    if pd.api.types.is_numeric_dtype(col_data):
        print(f"  - 特征类型: 连续数值型")
        print(f"  - 均值: {col_data.mean():.2f}")
        print(f"  - 中位数: {col_data.median():.2f}")
        print(f"  - 最小值: {col_data.min():.2f}")
        print(f"  - 最大值: {col_data.max():.2f}")
        print(f"  - 标准差: {col_data.std():.2f}")
        
        if col_data.nunique() <= 10:
            print(f"  - 唯一值数量: {col_data.nunique()}")
            print(f"  - 取值分布: {dict(col_data.value_counts())}")
            print(f"  - 建议填充方式: 众数（分类数值型）")
        else:
            skewness = col_data.skew()
            print(f"  - 偏度: {skewness:.2f}")
            if abs(skewness) < 0.5:
                print(f"  - 建议填充方式: 均值（近似正态分布）")
            else:
                print(f"  - 建议填充方式: 中位数（偏态分布，受异常值影响小）")
    else:
        print(f"  - 特征类型: 分类型")
        print(f"  - 唯一值数量: {col_data.nunique()}")
        print(f"  - 取值分布:")
        value_counts = col_data.value_counts()
        for val, count in value_counts.head(10).items():
            pct = (count / len(col_data)) * 100
            print(f"      {val}: {count} ({pct:.2f}%)")
        if len(value_counts) > 10:
            print(f"      ... 还有 {len(value_counts) - 10} 个取值")
        print(f"  - 建议填充方式: 众数或标记为'未知'")

print("\n【4. 缺失值处理建议汇总】")
print("=" * 100)

print("""
基于以上分析，建议的缺失值处理策略：

一、连续数值型特征（使用中位数填充，对异常值更鲁棒）：
    - age: 年龄（可能存在异常值如0或过大值）
    - monthly_income: 月收入（通常右偏分布）
    - total_assets: 总资产（右偏分布）
    - deposit_balance: 存款余额
    - financial_balance: 理财余额
    - fund_balance: 基金余额
    - insurance_balance: 保险余额
    - product_count: 产品持有数量
    - financial_repurchase_count: 理财复购次数
    - credit_card_monthly_expense: 信用卡月消费
    - investment_monthly_count: 月投资次数
    - app_login_count: APP登录次数
    - app_financial_view_time: APP理财浏览时长
    - app_product_compare_count: APP产品对比次数

二、分类数值型特征（使用0填充或众数填充，取决于业务含义）：
    - deposit_flag: 存款标志（0=无存款，1=有存款，缺失用0更合理）
    - financial_flag: 理财标志（0=无理财，1=有理财，缺失用0更合理）
    - fund_flag: 基金标志（0=无基金，1=有基金，缺失用0更合理）
    - insurance_flag: 保险标志（0=无保险，1=有保险，缺失用0更合理）

三、分类型特征（编码后使用众数填充或标记为未知）：
    - marriage_status: 婚姻状况（已婚/未婚等，编码后用众数）
    - gender: 性别（男/女，编码后用众数）
    - contact_result: 联系结果（成功/失败等，编码后用众数）

四、特殊情况：
    - 如果缺失率超过30%，考虑删除该特征或使用模型预测填充
    - 对于时间相关特征（如account_age_months），可以使用插值法
    - 对于有明显业务含义的0值（如复购次数为0表示没有复购），应保留0值
""")

print("\n" + "=" * 80)
print("分析完成！")
print("=" * 80)
