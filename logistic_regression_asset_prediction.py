import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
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
    'output_dir': '.'
}

def load_config():
    config_path = os.getenv('LOGISTIC_REGRESSION_CONFIG', 'logistic_regression_config.json')
    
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

def create_target_variable_optimized(df):
    print("\n正在构建目标变量（优化版）...")
    
    df = df.sort_values(['customer_id', 'stat_month_dt']).reset_index(drop=True)
    
    df['is_million_plus'] = (df['asset_level'] == '100万+').astype(int)
    df['is_already_million'] = df.groupby('customer_id')['is_million_plus'].transform(lambda x: x.shift(0))
    
    print("  计算未来3个月资产变化...")
    df['future_1_asset'] = df.groupby('customer_id')['total_assets'].shift(-1)
    df['future_2_asset'] = df.groupby('customer_id')['total_assets'].shift(-2)
    df['future_3_asset'] = df.groupby('customer_id')['total_assets'].shift(-3)
    
    df['future_1_level'] = df.groupby('customer_id')['asset_level'].shift(-1)
    df['future_2_level'] = df.groupby('customer_id')['asset_level'].shift(-2)
    df['future_3_level'] = df.groupby('customer_id')['asset_level'].shift(-3)
    
    print("  确定目标变量...")
    def has_future_million(row):
        if pd.isna(row['future_3_asset']):
            return np.nan
        future_assets_max = max(row['future_1_asset'], row['future_2_asset'], row['future_3_asset'])
        future_has_million = ('100万+' in [str(row['future_1_level']), str(row['future_2_level']), str(row['future_3_level'])])
        return 1 if (future_assets_max >= 1000000 or future_has_million) else 0
    
    df['target'] = df.apply(has_future_million, axis=1)
    
    print("  筛选有效样本...")
    valid_df = df[
        (df['target'].notna()) & 
        (df['asset_level'] != '100万+')
    ].copy()
    
    print(f"\n目标变量构建完成！")
    print(f"  总样本数量: {len(valid_df)}")
    print(f"  正样本数量（未来3个月资产达到100万+）: {valid_df['target'].sum()}")
    print(f"  负样本数量: {len(valid_df) - valid_df['target'].sum()}")
    
    return valid_df

def feature_engineering(df):
    print("\n正在进行特征工程...")
    
    features = pd.DataFrame()
    
    features['age'] = df['age']
    features['monthly_income'] = df['monthly_income']
    features['account_age_months'] = df['account_age_months']
    
    features['total_assets'] = df['total_assets']
    features['deposit_balance'] = df['deposit_balance']
    features['financial_balance'] = df['financial_balance']
    features['fund_balance'] = df['fund_balance']
    features['insurance_balance'] = df['insurance_balance']
    
    features['deposit_ratio'] = df['deposit_balance'] / (df['total_assets'] + 1)
    features['financial_ratio'] = df['financial_balance'] / (df['total_assets'] + 1)
    features['fund_ratio'] = df['fund_balance'] / (df['total_assets'] + 1)
    features['insurance_ratio'] = df['insurance_balance'] / (df['total_assets'] + 1)
    
    features['product_count'] = df['product_count']
    features['financial_repurchase_count'] = df['financial_repurchase_count']
    features['credit_card_monthly_expense'] = df['credit_card_monthly_expense']
    features['investment_monthly_count'] = df['investment_monthly_count']
    
    features['app_login_count'] = df['app_login_count']
    features['app_financial_view_time'] = df['app_financial_view_time']
    features['app_product_compare_count'] = df['app_product_compare_count']
    
    occupation_dummies = pd.get_dummies(df['occupation_type'], prefix='occupation')
    features = pd.concat([features, occupation_dummies], axis=1)
    
    lifecycle_dummies = pd.get_dummies(df['lifecycle_stage'], prefix='lifecycle')
    features = pd.concat([features, lifecycle_dummies], axis=1)
    
    city_dummies = pd.get_dummies(df['city_level'], prefix='city')
    features = pd.concat([features, city_dummies], axis=1)
    
    gender_dummies = pd.get_dummies(df['gender'], prefix='gender')
    features = pd.concat([features, gender_dummies], axis=1)
    
    marriage_dummies = pd.get_dummies(df['marriage_status'], prefix='marriage')
    features = pd.concat([features, marriage_dummies], axis=1)
    
    features['has_deposit'] = df['deposit_flag']
    features['has_financial'] = df['financial_flag']
    features['has_fund'] = df['fund_flag']
    features['has_insurance'] = df['insurance_flag']
    
    contact_success = (df['contact_result'] == '成功').astype(int)
    features['contact_success'] = contact_success
    
    features = features.fillna(0)
    
    print(f"特征工程完成，特征数量: {len(features.columns)}")
    
    return features, df['target'].astype(int)

def train_logistic_regression(X, y):
    print("\n正在训练逻辑回归模型...")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    print(f"  训练集样本数: {len(X_train)}")
    print(f"  测试集样本数: {len(X_test)}")
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("  正在拟合模型...")
    model = LogisticRegression(max_iter=2000, random_state=42, class_weight='balanced', solver='liblinear')
    model.fit(X_train_scaled, y_train)
    
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    print("\n模型评估结果:")
    print(classification_report(y_test, y_pred))
    print(f"ROC AUC Score: {roc_auc_score(y_test, y_pred_proba):.4f}")
    
    return model, scaler, X_train.columns.tolist()

def extract_and_analyze_coefficients(model, feature_names):
    print("\n正在分析逻辑回归系数...")
    
    coefficients = pd.DataFrame({
        'feature': feature_names,
        'coefficient': model.coef_[0]
    })
    
    coefficients['odds_ratio'] = np.exp(coefficients['coefficient'])
    coefficients['abs_coefficient'] = coefficients['coefficient'].abs()
    coefficients = coefficients.sort_values('abs_coefficient', ascending=False)
    
    positive_coefs = coefficients[coefficients['coefficient'] > 0]
    negative_coefs = coefficients[coefficients['coefficient'] < 0]
    
    print("\n正向影响最大的前15个特征（提升资产至100万+概率增加）:")
    print("=" * 70)
    print(f"{'特征':<35} {'系数':>12} {'优势比':>12}")
    print("-" * 70)
    for _, row in positive_coefs.head(15).iterrows():
        print(f"{row['feature']:<35} {row['coefficient']:>12.4f} {row['odds_ratio']:>12.4f}")
    
    print("\n负向影响最大的前15个特征（提升资产至100万+概率降低）:")
    print("=" * 70)
    print(f"{'特征':<35} {'系数':>12} {'优势比':>12}")
    print("-" * 70)
    for _, row in negative_coefs.head(15).iterrows():
        print(f"{row['feature']:<35} {row['coefficient']:>12.4f} {row['odds_ratio']:>12.4f}")
    
    return coefficients

def visualize_coefficients(coefficients, top_n=20, config=None):
    if config is None:
        config = DEFAULT_CONFIG
    
    print("\n正在生成系数可视化...")
    
    top_coefs = coefficients.head(top_n).copy()
    
    plt.figure(figsize=(14, 10))
    
    colors = ['#2ecc71' if x > 0 else '#e74c3c' for x in top_coefs['coefficient']]
    
    y_pos = np.arange(len(top_coefs))
    
    plt.barh(y_pos, top_coefs['coefficient'], color=colors, edgecolor='none')
    
    plt.yticks(y_pos, top_coefs['feature'], fontsize=10)
    plt.xlabel('系数值 (Coefficient)', fontsize=12)
    plt.ylabel('特征', fontsize=12)
    plt.title(f'逻辑回归系数可视化（Top {top_n}特征）', fontsize=14, fontweight='bold')
    
    plt.axvline(x=0, color='black', linestyle='-', linewidth=1)
    
    for i, (coef, color) in enumerate(zip(top_coefs['coefficient'], colors)):
        if coef > 0:
            plt.text(coef + 0.02, i, f'{coef:.3f}', va='center', fontsize=9)
        else:
            plt.text(coef - 0.15, i, f'{coef:.3f}', va='center', fontsize=9)
    
    plt.legend(
        handles=[
            plt.Rectangle((0,0),1,1, color='#2ecc71', label='正向影响（提升概率）'),
            plt.Rectangle((0,0),1,1, color='#e74c3c', label='负向影响（降低概率）')
        ],
        loc='upper right',
        fontsize=10
    )
    
    plt.tight_layout()
    coef_path = get_output_path(config, 'logistic_regression_coefficients.png')
    plt.savefig(coef_path, dpi=300, bbox_inches='tight')
    print(f"  系数可视化图已保存至: {coef_path}")
    plt.close()
    
    plt.figure(figsize=(16, 8))
    positive_top = coefficients[coefficients['coefficient'] > 0].head(10)
    negative_top = coefficients[coefficients['coefficient'] < 0].head(10)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    ax1 = axes[0]
    y_pos1 = np.arange(len(positive_top))
    bars1 = ax1.barh(y_pos1, positive_top['odds_ratio'], color='#27ae60', edgecolor='none')
    ax1.set_yticks(y_pos1)
    ax1.set_yticklabels(positive_top['feature'], fontsize=9)
    ax1.set_xlabel('优势比 (Odds Ratio)', fontsize=11)
    ax1.set_title('正向影响特征 - 优势比分析', fontsize=12, fontweight='bold')
    ax1.axvline(x=1, color='black', linestyle='--', linewidth=1)
    
    for i, odds in enumerate(positive_top['odds_ratio']):
        ax1.text(odds + 0.02, i, f'{odds:.2f}', va='center', fontsize=8)
    
    ax2 = axes[1]
    y_pos2 = np.arange(len(negative_top))
    bars2 = ax2.barh(y_pos2, negative_top['odds_ratio'], color='#c0392b', edgecolor='none')
    ax2.set_yticks(y_pos2)
    ax2.set_yticklabels(negative_top['feature'], fontsize=9)
    ax2.set_xlabel('优势比 (Odds Ratio)', fontsize=11)
    ax2.set_title('负向影响特征 - 优势比分析', fontsize=12, fontweight='bold')
    ax2.axvline(x=1, color='black', linestyle='--', linewidth=1)
    
    for i, odds in enumerate(negative_top['odds_ratio']):
        ax2.text(odds + 0.01, i, f'{odds:.2f}', va='center', fontsize=8)
    
    plt.tight_layout()
    odds_path = get_output_path(config, 'logistic_regression_odds_ratio.png')
    plt.savefig(odds_path, dpi=300, bbox_inches='tight')
    print(f"  优势比可视化图已保存至: {odds_path}")
    plt.close()

def save_coefficients_to_csv(coefficients, config=None):
    if config is None:
        config = DEFAULT_CONFIG
    
    csv_path = get_output_path(config, 'logistic_regression_coefficients.csv')
    coefficients.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"\n系数数据已保存至: {csv_path}")

def main():
    print("=" * 70)
    print("客户资产提升预测 - 逻辑回归分析")
    print("预测目标：客户未来3个月资产提升至100万+的概率")
    print("=" * 70)
    
    config = load_config()
    
    print(f"\n配置信息:")
    print(f"  数据目录: {config.get('data_dir', '.')}")
    print(f"  输出目录: {config.get('output_dir', '.')}")
    print(f"  环境变量 DATA_DIR: {os.getenv('DATA_DIR', '未设置')}")
    print(f"  环境变量 OUTPUT_DIR: {os.getenv('OUTPUT_DIR', '未设置')}")
    
    df = load_and_preprocess_data(config)
    
    target_df = create_target_variable_optimized(df)
    
    if len(target_df) == 0:
        print("错误：没有有效样本，请检查数据！")
        return None
    
    X, y = feature_engineering(target_df)
    
    model, scaler, feature_names = train_logistic_regression(X, y)
    
    coefficients = extract_and_analyze_coefficients(model, feature_names)
    
    visualize_coefficients(coefficients, top_n=20, config=config)
    
    save_coefficients_to_csv(coefficients, config=config)
    
    csv_path = get_output_path(config, 'logistic_regression_coefficients.csv')
    coef_png_path = get_output_path(config, 'logistic_regression_coefficients.png')
    odds_png_path = get_output_path(config, 'logistic_regression_odds_ratio.png')
    
    print("\n" + "=" * 70)
    print("分析完成！主要输出文件：")
    print("=" * 70)
    print(f"1. {csv_path} - 完整系数数据（含特征名、系数、优势比）")
    print(f"2. {coef_png_path} - 系数可视化图（颜色区分正负）")
    print(f"3. {odds_png_path} - 优势比可视化图")
    print("4. 逻辑回归解释.md - 系数解读、客户分析和决策建议")
    print("=" * 70)
    
    return coefficients

def print_usage():
    usage = '''
使用方法:
    python logistic_regression_asset_prediction.py

配置方式（优先级从高到低）:
    1. 环境变量:
       - DATA_DIR: 数据文件所在目录
       - OUTPUT_DIR: 输出文件保存目录
       - BASE_FILE: 客户基本信息文件名（默认: customer_base.csv）
       - BEHAVIOR_FILE: 客户行为资产文件名（默认: customer_behavior_assets.csv）
       - LOGISTIC_REGRESSION_CONFIG: 配置文件路径（默认: logistic_regression_config.json）
    
    2. 配置文件 (logistic_regression_config.json):
       {
           "data_dir": "./data",
           "output_dir": "./output",
           "base_file": "customer_base.csv",
           "behavior_file": "customer_behavior_assets.csv"
       }
    
    3. 默认值:
       - 数据目录: 当前目录 (.)
       - 输出目录: 当前目录 (.)

示例:
    # 使用环境变量 (Windows)
    set DATA_DIR=D:\\data
    set OUTPUT_DIR=D:\\output
    python logistic_regression_asset_prediction.py
    
    # 使用环境变量 (Linux/Mac)
    export DATA_DIR=/path/to/data
    export OUTPUT_DIR=/path/to/output
    python logistic_regression_asset_prediction.py
    
    # 使用配置文件
    echo {"data_dir": "./data", "output_dir": "./output"} > logistic_regression_config.json
    python logistic_regression_asset_prediction.py
'''
    print(usage)

if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and (sys.argv[1] == '-h' or sys.argv[1] == '--help'):
        print_usage()
    else:
        coefficients = main()
