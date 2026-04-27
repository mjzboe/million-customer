import pandas as pd
import numpy as np
from typing import Dict, List, Any

def convert_numpy_types(obj):
    """将numpy/pandas类型转换为Python原生类型"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, pd.Series):
        return [convert_numpy_types(x) for x in obj.tolist()]
    elif isinstance(obj, dict):
        return {k: convert_numpy_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(x) for x in obj]
    else:
        return obj

class DataProcessor:
    def __init__(self, base_file: str, behavior_file: str):
        """
        初始化数据处理器
        
        Args:
            base_file: 客户基本信息文件路径
            behavior_file: 客户行为资产信息文件路径
        """
        self.base_df = pd.read_csv(base_file, encoding='utf-8')
        self.behavior_df = pd.read_csv(behavior_file, encoding='utf-8')
        self._preprocess_data()
    
    def _preprocess_data(self):
        """数据预处理"""
        # 合并两张表
        self.merged_df = pd.merge(
            self.behavior_df,
            self.base_df,
            on='customer_id',
            how='left'
        )
        
        # 处理缺失值
        self.merged_df['contact_result'] = self.merged_df['contact_result'].fillna('未联系')
        
        # 年龄分组
        self.merged_df['age_group'] = pd.cut(
            self.merged_df['age'],
            bins=[0, 30, 40, 50, 60, 100],
            labels=['30岁以下', '30-40岁', '40-50岁', '50-60岁', '60岁以上']
        )
    
    def get_asset_distribution(self) -> Dict[str, Any]:
        """
        获取客户资产分层分布
        
        Returns:
            资产等级分布数据
        """
        asset_counts = self.merged_df['asset_level'].value_counts().to_dict()
        asset_percentages = (self.merged_df['asset_level'].value_counts(normalize=True) * 100).round(2).to_dict()
        
        result = {
            'categories': list(asset_counts.keys()),
            'values': list(asset_counts.values()),
            'percentages': list(asset_percentages.values())
        }
        
        return convert_numpy_types(result)
    
    def get_age_distribution(self) -> Dict[str, Any]:
        """
        获取客户年龄分布
        
        Returns:
            年龄分布数据
        """
        age_group_counts = self.merged_df['age_group'].value_counts().sort_index()
        
        # 按性别分组
        gender_age_dist = self.merged_df.groupby(['age_group', 'gender']).size().unstack(fill_value=0)
        
        result = {
            'categories': list(age_group_counts.index),
            'total_values': list(age_group_counts.values),
            'male_values': list(gender_age_dist.get('男', pd.Series())),
            'female_values': list(gender_age_dist.get('女', pd.Series()))
        }
        
        return convert_numpy_types(result)
    
    def get_occupation_distribution(self) -> Dict[str, Any]:
        """
        获取客户职业类型分布
        
        Returns:
            职业类型分布数据
        """
        occupation_counts = self.merged_df['occupation_type'].value_counts().to_dict()
        occupation_percentages = (self.merged_df['occupation_type'].value_counts(normalize=True) * 100).round(2).to_dict()
        
        result = {
            'categories': list(occupation_counts.keys()),
            'values': list(occupation_counts.values()),
            'percentages': list(occupation_percentages.values())
        }
        
        return convert_numpy_types(result)
    
    def get_high_potential_profile(self) -> Dict[str, Any]:
        """
        获取高潜力客户画像
        
        Returns:
            高潜力客户画像数据
        """
        # 定义高潜力客户：总资产>平均值，月收入>平均值，复购次数>0
        avg_assets = self.merged_df['total_assets'].mean()
        avg_income = self.merged_df['monthly_income'].mean()
        
        high_potential = self.merged_df[
            (self.merged_df['total_assets'] > avg_assets) &
            (self.merged_df['monthly_income'] > avg_income) &
            (self.merged_df['financial_repurchase_count'] > 0)
        ]
        
        # 计算指标（标准化为0-100分）
        def normalize(x, min_val, max_val):
            if max_val == min_val:
                return 50
            return ((x - min_val) / (max_val - min_val)) * 100
        
        # 高潜力客户平均指标
        hp_income = high_potential['monthly_income'].mean()
        hp_assets = high_potential['total_assets'].mean()
        hp_login = high_potential['app_login_count'].mean()
        hp_repurchase = high_potential['financial_repurchase_count'].mean()
        hp_product = high_potential['product_count'].mean()
        
        # 整体平均指标
        all_income = self.merged_df['monthly_income'].mean()
        all_assets = self.merged_df['total_assets'].mean()
        all_login = self.merged_df['app_login_count'].mean()
        all_repurchase = self.merged_df['financial_repurchase_count'].mean()
        all_product = self.merged_df['product_count'].mean()
        
        # 归一化处理
        max_income = max(hp_income, all_income) * 1.2
        max_assets = max(hp_assets, all_assets) * 1.2
        max_login = max(hp_login, all_login) * 1.2
        max_repurchase = max(hp_repurchase, all_repurchase) * 1.2
        max_product = max(hp_product, all_product) * 1.2
        
        result = {
            'indicators': [
                '月收入水平',
                '总资产规模',
                'APP活跃度',
                '理财复购率',
                '产品持有量'
            ],
            'high_potential_values': [
                round(normalize(hp_income, 0, max_income), 2),
                round(normalize(hp_assets, 0, max_assets), 2),
                round(normalize(hp_login, 0, max_login), 2),
                round(normalize(hp_repurchase, 0, max_repurchase), 2),
                round(normalize(hp_product, 0, max_product), 2)
            ],
            'average_values': [
                round(normalize(all_income, 0, max_income), 2),
                round(normalize(all_assets, 0, max_assets), 2),
                round(normalize(all_login, 0, max_login), 2),
                round(normalize(all_repurchase, 0, max_repurchase), 2),
                round(normalize(all_product, 0, max_product), 2)
            ]
        }
        
        return convert_numpy_types(result)
    
    def get_marketing_trend(self) -> Dict[str, Any]:
        """
        获取营销效果趋势
        
        Returns:
            营销效果趋势数据
        """
        # 按月份和联系结果分组
        trend_df = self.merged_df.groupby(['stat_month', 'contact_result']).size().unstack(fill_value=0)
        
        # 确保所有结果类型都存在
        all_results = ['成功', '失败', '考虑中', '未联系', '未接通']
        for result in all_results:
            if result not in trend_df.columns:
                trend_df[result] = 0
        
        # 按月份排序
        trend_df = trend_df.sort_index()
        
        # 计算每月总联系数（排除未联系）
        trend_df['total_contacts'] = trend_df['成功'] + trend_df['失败'] + trend_df['考虑中'] + trend_df['未接通']
        
        # 计算每月营销成功率
        trend_df['success_rate'] = trend_df.apply(
            lambda row: (row['成功'] / row['total_contacts'] * 100) if row['total_contacts'] > 0 else 0,
            axis=1
        )
        
        # 计算累计数据
        trend_df['cumulative_success'] = trend_df['成功'].cumsum()
        trend_df['cumulative_contacts'] = trend_df['total_contacts'].cumsum()
        
        # 计算累计成功率
        trend_df['cumulative_success_rate'] = trend_df.apply(
            lambda row: (row['cumulative_success'] / row['cumulative_contacts'] * 100) if row['cumulative_contacts'] > 0 else 0,
            axis=1
        )
        
        # 计算环比增长率（与上月相比）
        trend_df['success_growth_rate'] = trend_df['成功'].pct_change() * 100
        trend_df['success_growth_rate'] = trend_df['success_growth_rate'].fillna(0)
        
        # 汇总统计
        total_success = int(trend_df['成功'].sum())
        total_contacts = int(trend_df['total_contacts'].sum())
        overall_success_rate = (total_success / total_contacts * 100) if total_contacts > 0 else 0
        
        # 最佳和最差月份
        best_month_idx = trend_df['success_rate'].idxmax()
        worst_month_idx = trend_df['success_rate'].idxmin()
        
        result = {
            'months': list(trend_df.index),
            'success_values': list(trend_df.get('成功', [])),
            'failure_values': list(trend_df.get('失败', [])),
            'considering_values': list(trend_df.get('考虑中', [])),
            'no_contact_values': list(trend_df.get('未联系', [])),
            'not_connected_values': list(trend_df.get('未接通', [])),
            'total_contacts_values': list(trend_df.get('total_contacts', [])),
            'success_rate_values': list(round(trend_df['success_rate'], 2)),
            'cumulative_success_values': list(trend_df.get('cumulative_success', [])),
            'cumulative_contacts_values': list(trend_df.get('cumulative_contacts', [])),
            'cumulative_success_rate_values': list(round(trend_df['cumulative_success_rate'], 2)),
            'success_growth_rate_values': list(round(trend_df['success_growth_rate'], 2)),
            'summary': {
                'total_success': total_success,
                'total_contacts': total_contacts,
                'overall_success_rate': round(overall_success_rate, 2),
                'best_month': str(best_month_idx),
                'best_month_success_rate': round(float(trend_df.loc[best_month_idx, 'success_rate']), 2),
                'worst_month': str(worst_month_idx),
                'worst_month_success_rate': round(float(trend_df.loc[worst_month_idx, 'success_rate']), 2)
            }
        }
        
        return convert_numpy_types(result)
    
    def get_summary_stats(self) -> Dict[str, Any]:
        """
        获取汇总统计数据
        
        Returns:
            关键指标汇总
        """
        # 基础统计
        total_customers = len(self.merged_df['customer_id'].unique())
        total_assets = self.merged_df['total_assets'].sum()
        avg_income = self.merged_df['monthly_income'].mean()
        avg_age = self.merged_df['age'].mean()
        
        # 高价值客户（资产80万以上）
        high_value_customers = len(self.merged_df[
            (self.merged_df['asset_level'] == '80-100万') | 
            (self.merged_df['asset_level'] == '100万+')
        ]['customer_id'].unique())
        
        # 活跃客户（APP登录次数>0）
        active_customers = len(self.merged_df[
            self.merged_df['app_login_count'] > 0
        ]['customer_id'].unique())
        
        # 有复购行为的客户
        repurchase_customers = len(self.merged_df[
            self.merged_df['financial_repurchase_count'] > 0
        ]['customer_id'].unique())
        
        # 计算营销成功率
        total_contacts = len(self.merged_df[self.merged_df['contact_result'] != '未联系'])
        successful_contacts = len(self.merged_df[self.merged_df['contact_result'] == '成功'])
        success_rate = (successful_contacts / total_contacts * 100) if total_contacts > 0 else 0
        
        # 生命周期阶段分布
        lifecycle_dist = self.merged_df['lifecycle_stage'].value_counts().to_dict()
        
        # 城市级别分布
        city_dist = self.merged_df['city_level'].value_counts().to_dict()
        
        result = {
            'total_customers': total_customers,
            'total_assets': round(total_assets, 2),
            'avg_monthly_income': round(avg_income, 2),
            'avg_age': round(avg_age, 1),
            'high_value_customers': high_value_customers,
            'active_customers': active_customers,
            'repurchase_customers': repurchase_customers,
            'marketing_success_rate': round(success_rate, 2),
            'lifecycle_distribution': lifecycle_dist,
            'city_distribution': city_dist
        }
        
        return convert_numpy_types(result)
