import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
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
    config_path = os.getenv('DECISION_TREE_CONFIG', 'decision_tree_config.json')
    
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
    print("\n正在构建目标变量...")
    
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

def train_decision_tree(X, y, max_depth=4):
    print(f"\n正在训练决策树模型（max_depth={max_depth}）...")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    print(f"  训练集样本数: {len(X_train)}")
    print(f"  测试集样本数: {len(X_test)}")
    
    print("  正在拟合模型...")
    model = DecisionTreeClassifier(
        max_depth=max_depth,
        random_state=42,
        class_weight='balanced',
        min_samples_split=2,
        min_samples_leaf=1
    )
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    print("\n模型评估结果:")
    print(classification_report(y_test, y_pred))
    print(f"ROC AUC Score: {roc_auc_score(y_test, y_pred_proba):.4f}")
    
    cm = confusion_matrix(y_test, y_pred)
    print("\n混淆矩阵:")
    print(f"  真阴性(TN): {cm[0,0]}, 假阳性(FP): {cm[0,1]}")
    print(f"  假阴性(FN): {cm[1,0]}, 真阳性(TP): {cm[1,1]}")
    
    return model, X_train.columns.tolist(), X_test, y_test

def visualize_decision_tree_text(model, feature_names, class_names=['不易提升', '易提升'], config=None):
    if config is None:
        config = DEFAULT_CONFIG
    
    print("\n正在生成决策树文本可视化...")
    
    tree_text = export_text(
        model,
        feature_names=feature_names,
        class_names=class_names,
        max_depth=10,
        spacing=3,
        decimals=2
    )
    
    print("\n" + "=" * 80)
    print("决策树文本可视化:")
    print("=" * 80)
    print(tree_text)
    
    txt_path = get_output_path(config, 'decision_tree_text.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("决策树文本可视化\n")
        f.write("=" * 80 + "\n")
        f.write(tree_text)
    print(f"\n文本可视化已保存至: {txt_path}")
    
    return tree_text

def visualize_decision_tree_graph(model, feature_names, class_names=['不易提升', '易提升'], config=None):
    if config is None:
        config = DEFAULT_CONFIG
    
    print("\n正在生成决策树图形可视化...")
    
    fig, axes = plt.subplots(nrows=1, ncols=1, figsize=(24, 16), dpi=100)
    
    plot_tree(
        model,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        proportion=True,
        precision=2,
        fontsize=10,
        ax=axes
    )
    
    axes.set_title('决策树可视化（预测客户未来3个月资产提升至100万+）', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    png_path = get_output_path(config, 'decision_tree_visualization.png')
    plt.savefig(png_path, dpi=150, bbox_inches='tight')
    print(f"图形可视化已保存至: {png_path}")
    plt.close()
    
    return png_path

def analyze_feature_importance(model, feature_names, config=None):
    if config is None:
        config = DEFAULT_CONFIG
    
    print("\n正在分析特征重要性...")
    
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    })
    
    importance_df = importance_df.sort_values('importance', ascending=False)
    importance_df['cumulative_importance'] = importance_df['importance'].cumsum()
    
    print("\n特征重要性排名（Top 20）:")
    print("=" * 80)
    print(f"{'排名':<4} {'特征':<35} {'重要性':>12} {'累计重要性':>15}")
    print("-" * 80)
    for i, (idx, row) in enumerate(importance_df.head(20).iterrows(), 1):
        print(f"{i:<4} {row['feature']:<35} {row['importance']:>12.4f} {row['cumulative_importance']:>15.4f}")
    
    csv_path = get_output_path(config, 'decision_tree_feature_importance.csv')
    importance_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"\n特征重要性数据已保存至: {csv_path}")
    
    plt.figure(figsize=(14, 10))
    top_features = importance_df.head(15)
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(top_features)))
    
    y_pos = np.arange(len(top_features))
    plt.barh(y_pos, top_features['importance'], color=colors, edgecolor='none')
    
    plt.yticks(y_pos, top_features['feature'], fontsize=10)
    plt.xlabel('特征重要性 (Feature Importance)', fontsize=12)
    plt.ylabel('特征', fontsize=12)
    plt.title('决策树特征重要性可视化（Top 15特征）', fontsize=14, fontweight='bold')
    
    for i, imp in enumerate(top_features['importance']):
        plt.text(imp + 0.002, i, f'{imp:.4f}', va='center', fontsize=9)
    
    plt.tight_layout()
    imp_png_path = get_output_path(config, 'decision_tree_feature_importance.png')
    plt.savefig(imp_png_path, dpi=300, bbox_inches='tight')
    print(f"特征重要性可视化图已保存至: {imp_png_path}")
    plt.close()
    
    return importance_df

def extract_decision_rules(model, feature_names, class_names=['不易提升', '易提升'], config=None):
    if config is None:
        config = DEFAULT_CONFIG
    
    print("\n正在提取决策规则...")
    
    n_nodes = model.tree_.node_count
    children_left = model.tree_.children_left
    children_right = model.tree_.children_right
    feature = model.tree_.feature
    threshold = model.tree_.threshold
    value = model.tree_.value
    
    rules = []
    
    def recurse(node, depth, conditions):
        if children_left[node] != -1:
            feature_name = feature_names[feature[node]]
            threshold_val = threshold[node]
            
            left_conditions = conditions + [f"{feature_name} <= {threshold_val:.2f}"]
            recurse(children_left[node], depth + 1, left_conditions)
            
            right_conditions = conditions + [f"{feature_name} > {threshold_val:.2f}"]
            recurse(children_right[node], depth + 1, right_conditions)
        else:
            node_value = value[node][0]
            predicted_class = class_names[np.argmax(node_value)]
            total_samples = int(sum(node_value))
            positive_samples = int(node_value[1])
            positive_ratio = positive_samples / total_samples if total_samples > 0 else 0
            
            rules.append({
                'conditions': conditions,
                'predicted_class': predicted_class,
                'total_samples': total_samples,
                'positive_samples': positive_samples,
                'positive_ratio': positive_ratio
            })
    
    recurse(0, 0, [])
    
    rules_df = pd.DataFrame(rules)
    rules_df['rule_length'] = rules_df['conditions'].apply(len)
    
    positive_rules = rules_df[rules_df['predicted_class'] == '易提升'].sort_values('positive_ratio', ascending=False)
    negative_rules = rules_df[rules_df['predicted_class'] == '不易提升'].sort_values('positive_ratio', ascending=True)
    
    print("\n" + "=" * 80)
    print("容易提升至100万+的决策规则（按正样本比例排序）:")
    print("=" * 80)
    for i, (_, row) in enumerate(positive_rules.head(10).iterrows(), 1):
        print(f"\n规则 {i}:")
        print(f"  预测结果: {row['predicted_class']}")
        print(f"  样本总数: {row['total_samples']}")
        print(f"  正样本数: {row['positive_samples']}")
        print(f"  正样本比例: {row['positive_ratio']:.2%}")
        print(f"  决策条件:")
        for j, cond in enumerate(row['conditions'], 1):
            print(f"    {j}. {cond}")
    
    print("\n" + "=" * 80)
    print("不容易提升至100万+的决策规则（按正样本比例排序）:")
    print("=" * 80)
    for i, (_, row) in enumerate(negative_rules.head(10).iterrows(), 1):
        print(f"\n规则 {i}:")
        print(f"  预测结果: {row['predicted_class']}")
        print(f"  样本总数: {row['total_samples']}")
        print(f"  正样本数: {row['positive_samples']}")
        print(f"  正样本比例: {row['positive_ratio']:.2%}")
        print(f"  决策条件:")
        for j, cond in enumerate(row['conditions'], 1):
            print(f"    {j}. {cond}")
    
    csv_path = get_output_path(config, 'decision_tree_rules.csv')
    rules_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"\n决策规则数据已保存至: {csv_path}")
    
    return rules_df

def main():
    print("=" * 80)
    print("客户资产提升预测 - 决策树分析")
    print("预测目标：客户未来3个月资产提升至100万+的概率")
    print("模型参数：决策树深度 (max_depth) = 4")
    print("=" * 80)
    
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
    
    model, feature_names, X_test, y_test = train_decision_tree(X, y, max_depth=4)
    
    tree_text = visualize_decision_tree_text(model, feature_names, config=config)
    
    png_path = visualize_decision_tree_graph(model, feature_names, config=config)
    
    importance_df = analyze_feature_importance(model, feature_names, config=config)
    
    rules_df = extract_decision_rules(model, feature_names, config=config)
    
    print("\n" + "=" * 80)
    print("分析完成！主要输出文件：")
    print("=" * 80)
    print(f"1. decision_tree_text.txt - 决策树文本可视化")
    print(f"2. decision_tree_visualization.png - 决策树图形可视化")
    print(f"3. decision_tree_feature_importance.csv - 特征重要性数据")
    print(f"4. decision_tree_feature_importance.png - 特征重要性可视化")
    print(f"5. decision_tree_rules.csv - 决策规则数据")
    print("6. 决策树解释.md - 决策树解读、客户分析和决策建议")
    print("=" * 80)
    
    return {
        'model': model,
        'feature_names': feature_names,
        'importance_df': importance_df,
        'rules_df': rules_df,
        'tree_text': tree_text,
        'png_path': png_path
    }

def print_usage():
    usage = '''
使用方法:
    python decision_tree_asset_prediction.py

配置方式（优先级从高到低）:
    1. 环境变量:
       - DATA_DIR: 数据文件所在目录
       - OUTPUT_DIR: 输出文件保存目录
       - BASE_FILE: 客户基本信息文件名（默认: customer_base.csv）
       - BEHAVIOR_FILE: 客户行为资产文件名（默认: customer_behavior_assets.csv）
       - DECISION_TREE_CONFIG: 配置文件路径（默认: decision_tree_config.json）
    
    2. 配置文件 (decision_tree_config.json):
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
    python decision_tree_asset_prediction.py
    
    # 使用环境变量 (Linux/Mac)
    export DATA_DIR=/path/to/data
    export OUTPUT_DIR=/path/to/output
    python decision_tree_asset_prediction.py
    
    # 使用配置文件
    echo {"data_dir": "./data", "output_dir": "./output"} > decision_tree_config.json
    python decision_tree_asset_prediction.py
'''
    print(usage)

if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and (sys.argv[1] == '-h' or sys.argv[1] == '--help'):
        print_usage()
    else:
        results = main()
