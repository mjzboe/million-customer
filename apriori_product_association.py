import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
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
    'min_support': 0.05,
    'min_confidence': 0.3,
    'min_lift': 1.0
}

PRODUCT_MAP = {
    'deposit_flag': '存款',
    'financial_flag': '理财',
    'fund_flag': '基金',
    'insurance_flag': '保险'
}

def load_config():
    config_path = os.getenv('APRIORI_CONFIG', 'apriori_config.json')
    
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
    
    print("数据加载和预处理完成！")
    return merged_df

def create_transaction_dataset(df):
    print("\n正在构建交易数据集...")
    
    product_flags = ['deposit_flag', 'financial_flag', 'fund_flag', 'insurance_flag']
    
    transaction_df = df[product_flags].copy()
    
    print("\n产品持有情况统计:")
    print("=" * 50)
    for col in product_flags:
        count = transaction_df[col].sum()
        percentage = count / len(transaction_df) * 100
        print(f"  {PRODUCT_MAP[col]}: {count} 人 ({percentage:.2f}%)")
    
    transactions = []
    for _, row in transaction_df.iterrows():
        items = []
        for col in product_flags:
            if row[col] == 1:
                items.append(PRODUCT_MAP[col])
        if items:
            transactions.append(items)
    
    print(f"\n有效交易数量: {len(transactions)}")
    
    return transactions, transaction_df

def create_c1(transactions):
    c1 = []
    for transaction in transactions:
        for item in transaction:
            if [item] not in c1:
                c1.append([item])
    c1.sort()
    return list(map(frozenset, c1))

def scan_dataset(transactions, ck, min_support):
    item_count = {}
    for transaction in transactions:
        for can in ck:
            if can.issubset(transaction):
                item_count[can] = item_count.get(can, 0) + 1
    
    num_transactions = float(len(transactions))
    frequent_itemsets = []
    support_data = {}
    
    for key in item_count:
        support = item_count[key] / num_transactions
        if support >= min_support:
            frequent_itemsets.insert(0, key)
        support_data[key] = support
    
    return frequent_itemsets, support_data

def apriori_gen(freq_sets, k):
    ret_list = []
    len_freq_sets = len(freq_sets)
    
    for i in range(len_freq_sets):
        for j in range(i + 1, len_freq_sets):
            l1 = list(freq_sets[i])[:k - 2]
            l2 = list(freq_sets[j])[:k - 2]
            l1.sort()
            l2.sort()
            if l1 == l2:
                ret_list.append(freq_sets[i] | freq_sets[j])
    
    return ret_list

def apriori(transactions, min_support=0.05):
    print(f"\n正在执行Apriori算法（最小支持度: {min_support}）...")
    
    c1 = create_c1(transactions)
    dataset = list(map(set, transactions))
    
    l1, support_data = scan_dataset(dataset, c1, min_support)
    
    print(f"  1项集数量: {len(l1)}")
    
    l = [l1]
    k = 2
    
    while len(l[k - 2]) > 0:
        ck = apriori_gen(l[k - 2], k)
        lk, sup_k = scan_dataset(dataset, ck, min_support)
        support_data.update(sup_k)
        l.append(lk)
        if len(lk) > 0:
            print(f"  {k}项集数量: {len(lk)}")
        k += 1
    
    return l, support_data

def calc_confidence(freq_set, h, support_data, brl, min_confidence=0.3, min_lift=1.0):
    pruned_h = []
    
    for conseq in h:
        antecedent = freq_set - conseq
        confidence = support_data[freq_set] / support_data[antecedent]
        
        lift = confidence / support_data[conseq]
        
        if confidence >= min_confidence and lift >= min_lift:
            brl.append((antecedent, conseq, support_data[freq_set], confidence, lift))
            pruned_h.append(conseq)
    
    return pruned_h

def rules_from_conseq(freq_set, h, support_data, brl, min_confidence=0.3, min_lift=1.0):
    m = len(h[0])
    
    if len(freq_set) > (m + 1):
        hmp1 = apriori_gen(h, m + 1)
        hmp1 = calc_confidence(freq_set, hmp1, support_data, brl, min_confidence, min_lift)
        
        if len(hmp1) > 1:
            rules_from_conseq(freq_set, hmp1, support_data, brl, min_confidence, min_lift)

def generate_rules(l, support_data, min_confidence=0.3, min_lift=1.0):
    print(f"\n正在生成关联规则（最小置信度: {min_confidence}, 最小提升度: {min_lift}）...")
    
    big_rule_list = []
    
    for i in range(1, len(l)):
        for freq_set in l[i]:
            h1 = [frozenset([item]) for item in freq_set]
            
            if i > 1:
                rules_from_conseq(freq_set, h1, support_data, big_rule_list, min_confidence, min_lift)
            else:
                calc_confidence(freq_set, h1, support_data, big_rule_list, min_confidence, min_lift)
    
    print(f"  生成规则数量: {len(big_rule_list)}")
    
    return big_rule_list

def format_rules(rules, support_data):
    formatted_rules = []
    
    for rule in rules:
        antecedent = list(rule[0])
        consequent = list(rule[1])
        support = rule[2]
        confidence = rule[3]
        lift = rule[4]
        
        antecedent_support = support_data.get(rule[0], 0)
        consequent_support = support_data.get(rule[1], 0)
        
        formatted_rules.append({
            '前项': ' + '.join(antecedent),
            '后项': ' + '.join(consequent),
            '规则': f"{' + '.join(antecedent)} -> {' + '.join(consequent)}",
            '支持度': support,
            '置信度': confidence,
            '提升度': lift,
            '前项支持度': antecedent_support,
            '后项支持度': consequent_support
        })
    
    rules_df = pd.DataFrame(formatted_rules)
    
    if not rules_df.empty:
        rules_df = rules_df.sort_values('提升度', ascending=False)
    
    return rules_df

def analyze_frequent_itemsets(l, support_data):
    print("\n" + "=" * 70)
    print("频繁项集分析结果")
    print("=" * 70)
    
    all_itemsets = []
    
    for k in range(len(l)):
        if l[k]:
            print(f"\n【{k + 1}项频繁集】")
            print("-" * 70)
            
            for itemset in l[k]:
                items = list(itemset)
                support = support_data[itemset]
                support_percent = support * 100
                
                all_itemsets.append({
                    '项集': ' + '.join(items),
                    '项数': len(items),
                    '支持度': support,
                    '支持度百分比': support_percent
                })
                
                print(f"  {' + '.join(items):<20} 支持度: {support_percent:.2f}% ({support:.4f})")
    
    itemsets_df = pd.DataFrame(all_itemsets)
    
    return itemsets_df

def visualize_frequent_itemsets(itemsets_df, config=None):
    if config is None:
        config = DEFAULT_CONFIG
    
    print("\n正在生成频繁项集可视化...")
    
    if itemsets_df.empty:
        print("  没有频繁项集可可视化")
        return
    
    top_itemsets = itemsets_df.sort_values('支持度', ascending=True).tail(15)
    
    plt.figure(figsize=(12, 8))
    
    colors = plt.cm.YlOrRd(np.linspace(0.4, 0.9, len(top_itemsets)))
    
    bars = plt.barh(top_itemsets['项集'], top_itemsets['支持度百分比'], color=colors, edgecolor='none')
    
    for bar, pct in zip(bars, top_itemsets['支持度百分比']):
        plt.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f'{pct:.2f}%', va='center', fontsize=10)
    
    plt.xlabel('支持度 (%)', fontsize=12)
    plt.ylabel('产品组合', fontsize=12)
    plt.title('频繁项集分布（按支持度）', fontsize=14, fontweight='bold')
    plt.xlim(0, max(top_itemsets['支持度百分比']) * 1.15)
    
    plt.tight_layout()
    itemsets_path = get_output_path(config, 'apriori_frequent_itemsets.png')
    plt.savefig(itemsets_path, dpi=300, bbox_inches='tight')
    print(f"  频繁项集图已保存至: {itemsets_path}")
    plt.close()

def visualize_rules(rules_df, config=None):
    if config is None:
        config = DEFAULT_CONFIG
    
    print("\n正在生成关联规则可视化...")
    
    if rules_df.empty:
        print("  没有关联规则可可视化")
        return
    
    top_rules = rules_df.sort_values('提升度', ascending=False).head(15)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    ax1 = axes[0]
    y_pos = np.arange(len(top_rules))
    colors_lift = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(top_rules)))
    bars1 = ax1.barh(y_pos, top_rules['提升度'], color=colors_lift, edgecolor='none')
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(top_rules['规则'], fontsize=8)
    ax1.set_xlabel('提升度 (Lift)', fontsize=11)
    ax1.set_title('关联规则 - 提升度排序', fontsize=12, fontweight='bold')
    ax1.axvline(x=1, color='red', linestyle='--', linewidth=1)
    
    for bar, lift in zip(bars1, top_rules['提升度']):
        ax1.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2,
                f'{lift:.2f}', va='center', fontsize=8)
    
    ax2 = axes[1]
    colors_conf = plt.cm.Blues(np.linspace(0.4, 0.9, len(top_rules)))
    bars2 = ax2.barh(y_pos, top_rules['置信度'] * 100, color=colors_conf, edgecolor='none')
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(top_rules['规则'], fontsize=8)
    ax2.set_xlabel('置信度 (%)', fontsize=11)
    ax2.set_title('关联规则 - 置信度分布', fontsize=12, fontweight='bold')
    
    for bar, conf in zip(bars2, top_rules['置信度'] * 100):
        ax2.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f'{conf:.1f}%', va='center', fontsize=8)
    
    ax3 = axes[2]
    scatter = ax3.scatter(
        top_rules['支持度'] * 100,
        top_rules['置信度'] * 100,
        s=top_rules['提升度'] * 100,
        c=top_rules['提升度'],
        cmap='YlOrRd',
        alpha=0.7,
        edgecolors='black',
        linewidths=0.5
    )
    ax3.set_xlabel('支持度 (%)', fontsize=11)
    ax3.set_ylabel('置信度 (%)', fontsize=11)
    ax3.set_title('规则分布 - 支持度 vs 置信度', fontsize=12, fontweight='bold')
    
    cbar = plt.colorbar(scatter, ax=ax3)
    cbar.set_label('提升度 (Lift)', fontsize=10)
    
    plt.tight_layout()
    rules_path = get_output_path(config, 'apriori_association_rules.png')
    plt.savefig(rules_path, dpi=300, bbox_inches='tight')
    print(f"  关联规则图已保存至: {rules_path}")
    plt.close()

def save_results(itemsets_df, rules_df, transaction_summary, config=None):
    if config is None:
        config = DEFAULT_CONFIG
    
    itemsets_path = get_output_path(config, 'apriori_frequent_itemsets.csv')
    itemsets_df.to_csv(itemsets_path, index=False, encoding='utf-8-sig')
    print(f"\n频繁项集数据已保存至: {itemsets_path}")
    
    rules_path = get_output_path(config, 'apriori_association_rules.csv')
    rules_df.to_csv(rules_path, index=False, encoding='utf-8-sig')
    print(f"关联规则数据已保存至: {rules_path}")
    
    report_path = get_output_path(config, 'apriori_analysis_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("Apriori关联规则分析报告\n")
        f.write("=" * 70 + "\n\n")
        
        f.write("【1. 产品持有统计】\n")
        f.write("-" * 70 + "\n")
        for item in transaction_summary:
            f.write(f"{item['产品']}: {item['数量']} 人 ({item['百分比']:.2f}%)\n")
        
        f.write(f"\n总交易数量: {transaction_summary[0]['交易数']}\n\n")
        
        f.write("【2. 频繁项集统计】\n")
        f.write("-" * 70 + "\n")
        f.write(f"总频繁项集数量: {len(itemsets_df)}\n")
        
        for k in itemsets_df['项数'].unique():
            count = len(itemsets_df[itemsets_df['项数'] == k])
            f.write(f"  {k}项集: {count} 个\n")
        
        if not itemsets_df.empty:
            f.write(f"\n支持度最高的前5个项集:\n")
            top5 = itemsets_df.sort_values('支持度', ascending=False).head(5)
            for _, row in top5.iterrows():
                f.write(f"  - {row['项集']}: {row['支持度百分比']:.2f}%\n")
        
        f.write("\n【3. 关联规则统计】\n")
        f.write("-" * 70 + "\n")
        f.write(f"总规则数量: {len(rules_df)}\n")
        
        if not rules_df.empty:
            f.write(f"\n提升度最高的前10条规则:\n")
            f.write("-" * 70 + "\n")
            f.write(f"{'规则':<30} {'支持度':>10} {'置信度':>10} {'提升度':>10}\n")
            f.write("-" * 70 + "\n")
            top10 = rules_df.sort_values('提升度', ascending=False).head(10)
            for _, row in top10.iterrows():
                f.write(f"{row['规则']:<30} {row['支持度']*100:>9.2f}% {row['置信度']*100:>9.2f}% {row['提升度']:>10.2f}\n")
        
        f.write("\n【4. 营销建议】\n")
        f.write("-" * 70 + "\n")
        
        if not rules_df.empty:
            high_lift_rules = rules_df[rules_df['提升度'] > 1.5]
            
            if not high_lift_rules.empty:
                f.write("\n★ 强关联规则（提升度 > 1.5）：\n")
                for _, row in high_lift_rules.iterrows():
                    f.write(f"\n  规则: {row['规则']}\n")
                    f.write(f"  营销建议: 向持有【{row['前项']}】的客户推荐【{row['后项']}】产品\n")
                    f.write(f"  数据支撑: 支持度 {row['支持度']*100:.2f}%, 置信度 {row['置信度']*100:.2f}%, 提升度 {row['提升度']:.2f}\n")
            
            high_conf_rules = rules_df[rules_df['置信度'] > 0.6]
            if not high_conf_rules.empty:
                f.write("\n★ 高置信度规则（置信度 > 60%）：\n")
                for _, row in high_conf_rules.iterrows():
                    f.write(f"\n  规则: {row['规则']}\n")
                    f.write(f"  说明: 持有【{row['前项']}】的客户中，有 {row['置信度']*100:.1f}% 同时持有【{row['后项']}】\n")
        
        f.write("\n" + "=" * 70 + "\n")
        f.write("报告生成完毕\n")
        f.write("=" * 70 + "\n")
    
    print(f"分析报告已保存至: {report_path}")

def main():
    print("=" * 70)
    print("Apriori关联规则分析 - 产品组合推荐")
    print("分析目标：挖掘存款/理财/基金/保险的频繁组合模式")
    print("=" * 70)
    
    config = load_config()
    
    print(f"\n配置信息:")
    print(f"  数据目录: {config.get('data_dir', '.')}")
    print(f"  输出目录: {config.get('output_dir', '.')}")
    print(f"  最小支持度: {config.get('min_support', 0.05)}")
    print(f"  最小置信度: {config.get('min_confidence', 0.3)}")
    print(f"  最小提升度: {config.get('min_lift', 1.0)}")
    
    df = load_and_preprocess_data(config)
    
    transactions, transaction_df = create_transaction_dataset(df)
    
    transaction_summary = []
    for col in PRODUCT_MAP.keys():
        count = transaction_df[col].sum()
        percentage = count / len(transaction_df) * 100
        transaction_summary.append({
            '产品': PRODUCT_MAP[col],
            '数量': int(count),
            '百分比': percentage,
            '交易数': len(transactions)
        })
    
    if len(transactions) == 0:
        print("错误：没有有效交易数据，请检查产品标志字段！")
        return None
    
    l, support_data = apriori(transactions, min_support=config.get('min_support', 0.05))
    
    itemsets_df = analyze_frequent_itemsets(l, support_data)
    
    rules = generate_rules(
        l, 
        support_data, 
        min_confidence=config.get('min_confidence', 0.3),
        min_lift=config.get('min_lift', 1.0)
    )
    
    rules_df = format_rules(rules, support_data)
    
    if not rules_df.empty:
        print("\n" + "=" * 70)
        print("关联规则结果（按提升度排序）")
        print("=" * 70)
        print(f"{'规则':<35} {'支持度':>10} {'置信度':>10} {'提升度':>10}")
        print("-" * 70)
        for _, row in rules_df.head(20).iterrows():
            print(f"{row['规则']:<35} {row['支持度']*100:>9.2f}% {row['置信度']*100:>9.2f}% {row['提升度']:>10.2f}")
    
    visualize_frequent_itemsets(itemsets_df, config=config)
    visualize_rules(rules_df, config=config)
    
    save_results(itemsets_df, rules_df, transaction_summary, config=config)
    
    itemsets_csv = get_output_path(config, 'apriori_frequent_itemsets.csv')
    rules_csv = get_output_path(config, 'apriori_association_rules.csv')
    itemsets_png = get_output_path(config, 'apriori_frequent_itemsets.png')
    rules_png = get_output_path(config, 'apriori_association_rules.png')
    report_txt = get_output_path(config, 'apriori_analysis_report.txt')
    
    print("\n" + "=" * 70)
    print("分析完成！主要输出文件：")
    print("=" * 70)
    print(f"1. {itemsets_csv} - 频繁项集数据")
    print(f"2. {rules_csv} - 关联规则数据")
    print(f"3. {itemsets_png} - 频繁项集可视化图")
    print(f"4. {rules_png} - 关联规则可视化图")
    print(f"5. {report_txt} - 详细分析报告（含营销建议）")
    print("=" * 70)
    
    return itemsets_df, rules_df

def print_usage():
    usage = '''
使用方法:
    python apriori_product_association.py

配置方式（优先级从高到低）:
    1. 环境变量:
       - DATA_DIR: 数据文件所在目录
       - OUTPUT_DIR: 输出文件保存目录
       - BASE_FILE: 客户基本信息文件名（默认: customer_base.csv）
       - BEHAVIOR_FILE: 客户行为资产文件名（默认: customer_behavior_assets.csv）
       - APRIORI_CONFIG: 配置文件路径（默认: apriori_config.json）
    
    2. 配置文件 (apriori_config.json):
       {
           "data_dir": "./data",
           "output_dir": "./output",
           "base_file": "customer_base.csv",
           "behavior_file": "customer_behavior_assets.csv",
           "min_support": 0.05,
           "min_confidence": 0.3,
           "min_lift": 1.0
       }
    
    3. 默认值:
       - 数据目录: 当前目录 (.)
       - 输出目录: 当前目录 (.)
       - 最小支持度: 0.05 (5%)
       - 最小置信度: 0.3 (30%)
       - 最小提升度: 1.0

参数说明:
    - 支持度(Support): 项集在所有交易中出现的频率
    - 置信度(Confidence): 购买前项后购买后项的条件概率
    - 提升度(Lift): 购买前项对购买后项的提升倍数
      - Lift > 1: 正相关，推荐有效
      - Lift = 1: 独立，无相关性
      - Lift < 1: 负相关，不推荐

示例:
    # 使用环境变量 (Windows)
    set DATA_DIR=D:\\data
    set OUTPUT_DIR=D:\\output
    python apriori_product_association.py
    
    # 使用配置文件
    echo {"min_support": 0.03, "min_confidence": 0.4} > apriori_config.json
    python apriori_product_association.py
'''
    print(usage)

if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and (sys.argv[1] == '-h' or sys.argv[1] == '--help'):
        print_usage()
    else:
        result = main()
