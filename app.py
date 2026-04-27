from flask import Flask, jsonify, render_template
from utils.data_processor import DataProcessor
import os
import logging

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)

# 初始化数据处理器
BASE_FILE = os.path.join(os.path.dirname(__file__), 'customer_base.csv')
BEHAVIOR_FILE = os.path.join(os.path.dirname(__file__), 'customer_behavior_assets.csv')

data_processor = None

def get_data_processor():
    """获取数据处理器实例"""
    global data_processor
    if data_processor is None:
        try:
            logger.info("初始化数据处理器...")
            data_processor = DataProcessor(BASE_FILE, BEHAVIOR_FILE)
            logger.info("数据处理器初始化成功")
        except Exception as e:
            logger.error(f"数据处理器初始化失败: {e}")
            raise
    return data_processor

@app.route('/')
def index():
    """主页面"""
    return render_template('index.html')

@app.route('/api/summary')
def get_summary():
    """获取汇总统计数据"""
    try:
        logger.info("调用API: /api/summary")
        processor = get_data_processor()
        summary = processor.get_summary_stats()
        logger.info(f"API调用成功，返回数据: {summary}")
        return jsonify({
            'success': True,
            'data': summary
        })
    except Exception as e:
        logger.error(f"API调用失败: {e}")
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500

@app.route('/api/asset-distribution')
def get_asset_distribution():
    """获取客户资产分层分布"""
    try:
        processor = get_data_processor()
        distribution = processor.get_asset_distribution()
        return jsonify({
            'success': True,
            'data': distribution
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500

@app.route('/api/age-distribution')
def get_age_distribution():
    """获取客户年龄分布"""
    try:
        processor = get_data_processor()
        distribution = processor.get_age_distribution()
        return jsonify({
            'success': True,
            'data': distribution
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500

@app.route('/api/occupation-distribution')
def get_occupation_distribution():
    """获取客户职业类型分布"""
    try:
        processor = get_data_processor()
        distribution = processor.get_occupation_distribution()
        return jsonify({
            'success': True,
            'data': distribution
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500

@app.route('/api/high-potential-profile')
def get_high_potential_profile():
    """获取高潜力客户画像"""
    try:
        processor = get_data_processor()
        profile = processor.get_high_potential_profile()
        return jsonify({
            'success': True,
            'data': profile
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500

@app.route('/api/marketing-trend')
def get_marketing_trend():
    """获取营销效果趋势"""
    try:
        processor = get_data_processor()
        trend = processor.get_marketing_trend()
        return jsonify({
            'success': True,
            'data': trend
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500

if __name__ == '__main__':
    # 确保templates和static目录存在
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static/css', exist_ok=True)
    os.makedirs('static/js', exist_ok=True)
    
    logger.info("启动Flask服务器...")
    logger.info(f"数据文件路径: {BASE_FILE}")
    logger.info(f"行为文件路径: {BEHAVIOR_FILE}")
    
    # 预加载数据处理器
    try:
        get_data_processor()
        logger.info("数据预加载完成")
    except Exception as e:
        logger.error(f"数据预加载失败: {e}")
    
    app.run(debug=False, host='0.0.0.0', port=5000)
