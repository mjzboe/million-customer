import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import json
import warnings
import argparse
from datetime import datetime, timedelta
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_squared_error, mean_absolute_error
import math

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

DEFAULT_CONFIG = {
    'data_dir': '.',
    'base_file': 'customer_base.csv',
    'behavior_file': 'customer_behavior_assets.csv',
    'output_dir': '.',
    'forecast_periods': 3,
    'arima_order': (1, 1, 1),
    'auto_select': False
}

def load_config():
    config_path = os.getenv('ARIMA_CONFIG', 'arima_config.json')
    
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
    
    print("正在处理日期字段...")
    merged_df['stat_month_dt'] = pd.to_datetime(merged_df['stat_month'])
    
    print("数据加载和预处理完成！")
    return merged_df

def prepare_time_series(df):
    print("\n正在准备时间序列数据...")
    
    print("  按月份聚合AUM数据...")
    monthly_aum = df.groupby('stat_month_dt').agg({
        'total_assets': 'sum',
        'deposit_balance': 'sum',
        'financial_balance': 'sum',
        'fund_balance': 'sum',
        'insurance_balance': 'sum',
        'customer_id': 'nunique'
    }).reset_index()
    
    monthly_aum = monthly_aum.sort_values('stat_month_dt').reset_index(drop=True)
    monthly_aum = monthly_aum.rename(columns={
        'customer_id': 'customer_count',
        'total_assets': 'total_aum'
    })
    
    print(f"  时间序列数据范围: {monthly_aum['stat_month_dt'].min()} 到 {monthly_aum['stat_month_dt'].max()}")
    print(f"  时间序列点数: {len(monthly_aum)}")
    
    print("\n时间序列数据预览:")
    print(monthly_aum[['stat_month_dt', 'total_aum', 'customer_count']].head(10))
    
    return monthly_aum

def check_stationarity(series, series_name='时间序列'):
    print(f"\n正在检查{series_name}的平稳性...")
    
    result = adfuller(series.dropna(), autolag='AIC')
    
    print(f"  ADF统计量: {result[0]:.4f}")
    print(f"  p值: {result[1]:.4f}")
    print(f"  临界值:")
    for key, value in result[4].items():
        print(f"    {key}: {value:.4f}")
    
    if result[1] <= 0.05:
        print(f"  结论: {series_name}是平稳的 (p值 <= 0.05)")
        return True
    else:
        print(f"  结论: {series_name}是非平稳的 (p值 > 0.05)，建议进行差分")
        return False

def find_best_arima_order(series, p_range=range(0, 3), d_range=range(0, 2), q_range=range(0, 3)):
    print("\n正在寻找最优ARIMA参数...")
    
    best_aic = float('inf')
    best_order = None
    best_model = None
    
    for p in p_range:
        for d in d_range:
            for q in q_range:
                try:
                    model = ARIMA(series, order=(p, d, q))
                    results = model.fit()
                    if results.aic < best_aic:
                        best_aic = results.aic
                        best_order = (p, d, q)
                        best_model = results
                    print(f"  尝试参数 ({p},{d},{q}): AIC = {results.aic:.4f}")
                except Exception as e:
                    print(f"  跳过参数 ({p},{d},{q}): {e}")
    
    print(f"\n最优参数: {best_order}, AIC: {best_aic:.4f}")
    return best_order, best_model

def train_arima_model(series, order=(1, 1, 1)):
    print(f"\n正在训练ARIMA模型 (order={order})...")
    
    model = ARIMA(series, order=order)
    results = model.fit()
    
    print("\n模型摘要:")
    print(results.summary())
    
    return results

def evaluate_model(actual, predicted, model_name='ARIMA'):
    print(f"\n{model_name}模型评估:")
    
    mse = mean_squared_error(actual, predicted)
    rmse = math.sqrt(mse)
    mae = mean_absolute_error(actual, predicted)
    mape = np.mean(np.abs(actual - predicted) / np.where(actual == 0, 1e-10, actual)) * 100
    
    print(f"  均方误差 (MSE): {mse:.4f}")
    print(f"  均方根误差 (RMSE): {rmse:.4f}")
    print(f"  平均绝对误差 (MAE): {mae:.4f}")
    print(f"  平均绝对百分比误差 (MAPE): {mape:.2f}%")
    
    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'mape': mape
    }

def forecast_future(model, last_date, periods=3, freq='MS'):
    print(f"\n正在预测未来{periods}个季度的AUM增长趋势...")
    
    forecast = model.get_forecast(steps=periods)
    forecast_mean = forecast.predicted_mean
    forecast_ci = forecast.conf_int()
    
    future_dates = pd.date_range(start=last_date, periods=periods+1, freq=freq)[1:]
    
    forecast_df = pd.DataFrame({
        'date': future_dates,
        'forecast': forecast_mean,
        'lower_ci': forecast_ci.iloc[:, 0],
        'upper_ci': forecast_ci.iloc[:, 1]
    })
    
    print("\n预测结果:")
    for i, row in forecast_df.iterrows():
        print(f"  {row['date'].strftime('%Y-%m')}: "
              f"预测AUM = {row['forecast']:,.2f}, "
              f"95%置信区间: [{row['lower_ci']:,.2f}, {row['upper_ci']:,.2f}]")
    
    return forecast_df

def visualize_time_series(monthly_aum, model_results, forecast_df, config=None):
    if config is None:
        config = DEFAULT_CONFIG
    
    print("\n正在生成时间序列可视化...")
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    ax1 = axes[0, 0]
    ax1.plot(monthly_aum['stat_month_dt'], monthly_aum['total_aum'], 'b-', label='实际AUM', linewidth=2)
    ax1.set_title('月度总AUM趋势', fontsize=14, fontweight='bold')
    ax1.set_xlabel('日期', fontsize=12)
    ax1.set_ylabel('总AUM', fontsize=12)
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
    
    ax2 = axes[0, 1]
    ax2.plot(monthly_aum['stat_month_dt'], monthly_aum['customer_count'], 'g-', label='客户数量', linewidth=2)
    ax2.set_title('月度活跃客户数量趋势', fontsize=14, fontweight='bold')
    ax2.set_xlabel('日期', fontsize=12)
    ax2.set_ylabel('客户数量', fontsize=12)
    ax2.legend(loc='best')
    ax2.grid(True, alpha=0.3)
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
    
    ax3 = axes[1, 0]
    in_sample = model_results.get_prediction(start=0, end=len(monthly_aum)-1)
    in_sample_mean = in_sample.predicted_mean
    
    ax3.plot(monthly_aum['stat_month_dt'], monthly_aum['total_aum'], 'b-', label='实际值', linewidth=2)
    ax3.plot(monthly_aum['stat_month_dt'], in_sample_mean, 'r--', label='拟合值', linewidth=2)
    ax3.set_title('ARIMA模型拟合效果', fontsize=14, fontweight='bold')
    ax3.set_xlabel('日期', fontsize=12)
    ax3.set_ylabel('总AUM', fontsize=12)
    ax3.legend(loc='best')
    ax3.grid(True, alpha=0.3)
    plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45)
    
    ax4 = axes[1, 1]
    all_dates = pd.concat([monthly_aum['stat_month_dt'], pd.Series(forecast_df['date'])])
    all_actual = pd.concat([monthly_aum['total_aum'], pd.Series([np.nan]*len(forecast_df))])
    all_forecast = pd.concat([pd.Series([np.nan]*len(monthly_aum)), forecast_df['forecast']])
    
    ax4.plot(all_dates, all_actual, 'b-', label='历史数据', linewidth=2)
    ax4.plot(forecast_df['date'], forecast_df['forecast'], 'r--', label='预测值', linewidth=2)
    ax4.fill_between(forecast_df['date'], 
                      forecast_df['lower_ci'], 
                      forecast_df['upper_ci'], 
                      color='pink', alpha=0.3, label='95%置信区间')
    
    ax4.set_title('AUM未来季度预测', fontsize=14, fontweight='bold')
    ax4.set_xlabel('日期', fontsize=12)
    ax4.set_ylabel('总AUM', fontsize=12)
    ax4.legend(loc='best')
    ax4.grid(True, alpha=0.3)
    plt.setp(ax4.xaxis.get_majorticklabels(), rotation=45)
    
    plt.tight_layout()
    
    png_path = get_output_path(config, 'arima_aum_prediction.png')
    plt.savefig(png_path, dpi=300, bbox_inches='tight')
    print(f"  时间序列可视化图已保存至: {png_path}")
    plt.close()
    
    return png_path

def visualize_asset_components(monthly_aum, config=None):
    if config is None:
        config = DEFAULT_CONFIG
    
    print("\n正在生成资产构成可视化...")
    
    plt.figure(figsize=(14, 8))
    
    components = ['deposit_balance', 'financial_balance', 'fund_balance', 'insurance_balance']
    colors = ['#3498db', '#2ecc71', '#e67e22', '#9b59b6']
    labels = ['存款余额', '理财余额', '基金余额', '保险余额']
    
    for i, (comp, color, label) in enumerate(zip(components, colors, labels)):
        plt.plot(monthly_aum['stat_month_dt'], monthly_aum[comp], 
                 color=color, label=label, linewidth=2)
    
    plt.title('各类资产月度趋势', fontsize=14, fontweight='bold')
    plt.xlabel('日期', fontsize=12)
    plt.ylabel('资产金额', fontsize=12)
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    png_path = get_output_path(config, 'arima_asset_components.png')
    plt.savefig(png_path, dpi=300, bbox_inches='tight')
    print(f"  资产构成可视化图已保存至: {png_path}")
    plt.close()
    
    return png_path

def save_results_to_csv(monthly_aum, forecast_df, metrics, config=None):
    if config is None:
        config = DEFAULT_CONFIG
    
    print("\n正在保存结果数据...")
    
    monthly_aum.to_csv(get_output_path(config, 'arima_monthly_aum.csv'), 
                       index=False, encoding='utf-8-sig')
    print(f"  月度AUM数据已保存至: {get_output_path(config, 'arima_monthly_aum.csv')}")
    
    forecast_df.to_csv(get_output_path(config, 'arima_forecast_results.csv'), 
                       index=False, encoding='utf-8-sig')
    print(f"  预测结果数据已保存至: {get_output_path(config, 'arima_forecast_results.csv')}")
    
    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv(get_output_path(config, 'arima_model_metrics.csv'), 
                       index=False, encoding='utf-8-sig')
    print(f"  模型评估指标已保存至: {get_output_path(config, 'arima_model_metrics.csv')}")

def parse_args():
    parser = argparse.ArgumentParser(
        description='客户AUM时间序列预测 - ARIMA分析',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument('--auto-select', action='store_true',
                        help='自动寻找最优ARIMA参数（默认: False）')
    
    parser.add_argument('--no-auto-select', action='store_true',
                        help='不自动寻找最优ARIMA参数，使用默认参数')
    
    parser.add_argument('--forecast-periods', type=int, default=None,
                        help='预测期数（默认: 3个季度）')
    
    parser.add_argument('--arima-order', type=str, default=None,
                        help='ARIMA参数，格式为 "p,d,q"，例如 "1,1,1"')
    
    parser.add_argument('--data-dir', type=str, default=None,
                        help='数据文件所在目录')
    
    parser.add_argument('--output-dir', type=str, default=None,
                        help='输出文件保存目录')
    
    parser.add_argument('--base-file', type=str, default=None,
                        help='客户基本信息文件名（默认: customer_base.csv）')
    
    parser.add_argument('--behavior-file', type=str, default=None,
                        help='客户行为资产文件名（默认: customer_behavior_assets.csv）')
    
    return parser.parse_args()

def merge_config_with_args(config, args):
    if args.auto_select:
        config['auto_select'] = True
    if args.no_auto_select:
        config['auto_select'] = False
    if args.forecast_periods is not None:
        config['forecast_periods'] = args.forecast_periods
    if args.arima_order is not None:
        try:
            p, d, q = map(int, args.arima_order.split(','))
            config['arima_order'] = (p, d, q)
        except ValueError:
            print(f"警告: ARIMA参数格式错误 '{args.arima_order}'，使用默认值 (1,1,1)")
    if args.data_dir is not None:
        config['data_dir'] = args.data_dir
    if args.output_dir is not None:
        config['output_dir'] = args.output_dir
    if args.base_file is not None:
        config['base_file'] = args.base_file
    if args.behavior_file is not None:
        config['behavior_file'] = args.behavior_file
    
    return config

def main():
    print("=" * 80)
    print("客户AUM时间序列预测 - ARIMA分析")
    print("预测目标：客户未来季度AUM增长趋势")
    print("模型：ARIMA (自回归积分滑动平均模型)")
    print("=" * 80)
    
    args = parse_args()
    config = load_config()
    config = merge_config_with_args(config, args)
    
    print(f"\n配置信息:")
    print(f"  数据目录: {config.get('data_dir', '.')}")
    print(f"  输出目录: {config.get('output_dir', '.')}")
    print(f"  预测期数: {config.get('forecast_periods', 3)}")
    print(f"  ARIMA参数: {config.get('arima_order', (1, 1, 1))}")
    print(f"  自动选择参数: {config.get('auto_select', False)}")
    print(f"  环境变量 DATA_DIR: {os.getenv('DATA_DIR', '未设置')}")
    print(f"  环境变量 OUTPUT_DIR: {os.getenv('OUTPUT_DIR', '未设置')}")
    
    df = load_and_preprocess_data(config)
    
    monthly_aum = prepare_time_series(df)
    
    if len(monthly_aum) < 10:
        print("警告：时间序列数据点不足（少于10个），可能影响ARIMA模型效果")
    
    aum_series = monthly_aum['total_aum']
    is_stationary = check_stationarity(aum_series, '总AUM')
    
    if not is_stationary:
        print("\n尝试对数据进行一阶差分...")
        diff_series = aum_series.diff().dropna()
        check_stationarity(diff_series, '一阶差分后的AUM')
    
    auto_select = config.get('auto_select', False)
    
    if auto_select:
        print("\n正在自动寻找最优ARIMA参数...")
        best_order, best_model = find_best_arima_order(aum_series)
        model_results = best_model
    else:
        default_order = config.get('arima_order', (1, 1, 1))
        model_results = train_arima_model(aum_series, order=default_order)
    
    in_sample = model_results.get_prediction(start=0, end=len(aum_series)-1)
    in_sample_mean = in_sample.predicted_mean
    
    metrics = evaluate_model(aum_series, in_sample_mean, 'ARIMA')
    
    last_date = monthly_aum['stat_month_dt'].iloc[-1]
    forecast_periods = config.get('forecast_periods', 3)
    forecast_df = forecast_future(model_results, last_date, periods=forecast_periods)
    
    png_path1 = visualize_time_series(monthly_aum, model_results, forecast_df, config=config)
    png_path2 = visualize_asset_components(monthly_aum, config=config)
    
    save_results_to_csv(monthly_aum, forecast_df, metrics, config=config)
    
    print("\n" + "=" * 80)
    print("分析完成！主要输出文件：")
    print("=" * 80)
    print(f"1. arima_aum_prediction.png - 时间序列预测可视化")
    print(f"2. arima_asset_components.png - 各类资产趋势可视化")
    print(f"3. arima_monthly_aum.csv - 月度AUM数据")
    print(f"4. arima_forecast_results.csv - 预测结果数据")
    print(f"5. arima_model_metrics.csv - 模型评估指标")
    print("=" * 80)
    
    return {
        'model_results': model_results,
        'monthly_aum': monthly_aum,
        'forecast_df': forecast_df,
        'metrics': metrics,
        'png_path1': png_path1,
        'png_path2': png_path2
    }

def print_usage():
    usage = '''
使用方法:
    python arima_aum_prediction.py [选项]

命令行参数:
    --auto-select           自动寻找最优ARIMA参数（默认: False）
    --no-auto-select        不自动寻找最优ARIMA参数，使用默认参数
    --forecast-periods N    预测期数（默认: 3个季度）
    --arima-order "p,d,q"   ARIMA参数，格式为 "p,d,q"，例如 "1,1,1"
    --data-dir DIR          数据文件所在目录
    --output-dir DIR        输出文件保存目录
    --base-file FILE        客户基本信息文件名（默认: customer_base.csv）
    --behavior-file FILE    客户行为资产文件名（默认: customer_behavior_assets.csv）
    -h, --help              显示帮助信息

配置方式（优先级从高到低）:
    1. 命令行参数（最高优先级）
    2. 环境变量:
       - DATA_DIR: 数据文件所在目录
       - OUTPUT_DIR: 输出文件保存目录
       - BASE_FILE: 客户基本信息文件名（默认: customer_base.csv）
       - BEHAVIOR_FILE: 客户行为资产文件名（默认: customer_behavior_assets.csv）
       - ARIMA_CONFIG: 配置文件路径（默认: arima_config.json）
    
    3. 配置文件 (arima_config.json):
       {
           "data_dir": "./data",
           "output_dir": "./output",
           "base_file": "customer_base.csv",
           "behavior_file": "customer_behavior_assets.csv",
           "forecast_periods": 3,
           "arima_order": [1, 1, 1],
           "auto_select": false
       }
    
    4. 默认值:
       - 数据目录: 当前目录 (.)
       - 输出目录: 当前目录 (.)
       - 预测期数: 3 (个季度)
       - ARIMA参数: (1, 1, 1)
       - 自动选择参数: False

依赖安装:
    pip install statsmodels

示例:
    # 使用默认参数运行
    python arima_aum_prediction.py
    
    # 自动寻找最优ARIMA参数
    python arima_aum_prediction.py --auto-select
    
    # 指定ARIMA参数和预测期数
    python arima_aum_prediction.py --arima-order "2,1,1" --forecast-periods 6
    
    # 指定数据目录和输出目录
    python arima_aum_prediction.py --data-dir "./data" --output-dir "./output"
    
    # 使用环境变量 (Windows)
    set DATA_DIR=D:\\data
    set OUTPUT_DIR=D:\\output
    python arima_aum_prediction.py
    
    # 使用环境变量 (Linux/Mac)
    export DATA_DIR=/path/to/data
    export OUTPUT_DIR=/path/to/output
    python arima_aum_prediction.py
    
    # 使用配置文件
    echo {"data_dir": "./data", "output_dir": "./output", "auto_select": true} > arima_config.json
    python arima_aum_prediction.py
    
    # 组合使用命令行参数和配置文件（命令行参数优先级更高）
    python arima_aum_prediction.py --auto-select --forecast-periods 6
'''
    print(usage)

if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and (sys.argv[1] == '-h' or sys.argv[1] == '--help'):
        print_usage()
    else:
        results = main()
