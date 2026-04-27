import sys
import os

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.data_processor import DataProcessor

print("开始测试数据处理器...")

try:
    # 测试初始化
    print("1. 初始化数据处理器...")
    base_file = 'customer_base.csv'
    behavior_file = 'customer_behavior_assets.csv'
    
    processor = DataProcessor(base_file, behavior_file)
    print("   ✓ 数据处理器初始化成功")
    
    # 测试所有方法
    print("\n2. 测试get_summary_stats...")
    summary = processor.get_summary_stats()
    print(f"   ✓ 成功，结果: {summary}")
    
    print("\n3. 测试get_asset_distribution...")
    asset_dist = processor.get_asset_distribution()
    print(f"   ✓ 成功，类别数量: {len(asset_dist['categories'])}")
    
    print("\n4. 测试get_age_distribution...")
    age_dist = processor.get_age_distribution()
    print(f"   ✓ 成功，类别数量: {len(age_dist['categories'])}")
    print(f"   男性值类型: {type(age_dist['male_values'][0])}")
    print(f"   女性值类型: {type(age_dist['female_values'][0])}")
    
    print("\n5. 测试get_occupation_distribution...")
    occ_dist = processor.get_occupation_distribution()
    print(f"   ✓ 成功，类别数量: {len(occ_dist['categories'])}")
    
    print("\n6. 测试get_high_potential_profile...")
    profile = processor.get_high_potential_profile()
    print(f"   ✓ 成功，指标数量: {len(profile['indicators'])}")
    
    print("\n7. 测试get_marketing_trend...")
    trend = processor.get_marketing_trend()
    print(f"   ✓ 成功，月份数量: {len(trend['months'])}")
    
    print("\n" + "="*50)
    print("所有测试通过！")
    print("="*50)
    
except Exception as e:
    print(f"\n测试失败: {e}")
    import traceback
    traceback.print_exc()
