import sys
import os

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.data_processor import DataProcessor

print("="*60)
print("测试增强后的 get_marketing_trend 方法")
print("="*60)

try:
    # 初始化数据处理器
    print("\n1. 初始化数据处理器...")
    base_file = 'customer_base.csv'
    behavior_file = 'customer_behavior_assets.csv'
    
    processor = DataProcessor(base_file, behavior_file)
    print("   ✓ 数据处理器初始化成功")
    
    # 测试 get_marketing_trend 方法
    print("\n2. 测试 get_marketing_trend 方法...")
    trend = processor.get_marketing_trend()
    
    print("\n   ✓ 方法调用成功")
    print("\n3. 分析返回数据:")
    
    # 打印基础数据
    print(f"\n   月份数量: {len(trend['months'])}")
    print(f"   月份列表: {trend['months'][:3]}... 等 {len(trend['months'])} 个月份")
    
    # 打印新增的统计指标
    print(f"\n4. 新增统计指标:")
    print(f"   - 每月总联系数: {trend['total_contacts_values'][:3]}...")
    print(f"   - 每月成功率: {trend['success_rate_values'][:3]}...")
    print(f"   - 累计成功数: {trend['cumulative_success_values'][:3]}...")
    print(f"   - 累计联系数: {trend['cumulative_contacts_values'][:3]}...")
    print(f"   - 累计成功率: {trend['cumulative_success_rate_values'][:3]}...")
    print(f"   - 环比增长率: {trend['success_growth_rate_values'][:3]}...")
    
    # 打印汇总统计
    print(f"\n5. 汇总统计:")
    summary = trend['summary']
    print(f"   - 总成功数: {summary['total_success']}")
    print(f"   - 总联系数: {summary['total_contacts']}")
    print(f"   - 整体成功率: {summary['overall_success_rate']}%")
    print(f"   - 最佳月份: {summary['best_month']} (成功率: {summary['best_month_success_rate']}%)")
    print(f"   - 最差月份: {summary['worst_month']} (成功率: {summary['worst_month_success_rate']}%)")
    
    # 验证数据类型
    print("\n6. 验证数据类型:")
    print(f"   - months 类型: {type(trend['months'][0])}")
    print(f"   - success_values 类型: {type(trend['success_values'][0])}")
    print(f"   - success_rate_values 类型: {type(trend['success_rate_values'][0])}")
    
    print("\n" + "="*60)
    print("所有测试通过！")
    print("="*60)
    
except Exception as e:
    print(f"\n测试失败: {e}")
    import traceback
    traceback.print_exc()
