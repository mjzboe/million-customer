import requests
import json

# 测试API端点
BASE_URL = 'http://127.0.0.1:5000'

def test_api_endpoint(endpoint, name):
    """测试单个API端点"""
    try:
        url = f"{BASE_URL}{endpoint}"
        print(f"\n{'='*60}")
        print(f"测试API: {name}")
        print(f"URL: {url}")
        print(f"{'='*60}")
        
        response = requests.get(url, timeout=10)
        print(f"状态码: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"响应数据:")
            print(json.dumps(data, indent=2, ensure_ascii=False))
            return data
        else:
            print(f"错误响应: {response.text}")
            return None
            
    except Exception as e:
        print(f"请求失败: {e}")
        return None

def main():
    """主测试函数"""
    print("开始测试API端点...")
    print(f"基础URL: {BASE_URL}")
    
    # 测试所有API端点
    tests = [
        ('/', '首页'),
        ('/api/summary', '汇总统计'),
        ('/api/asset-distribution', '资产分布'),
        ('/api/age-distribution', '年龄分布'),
        ('/api/occupation-distribution', '职业分布'),
        ('/api/high-potential-profile', '高潜力客户画像'),
        ('/api/marketing-trend', '营销趋势')
    ]
    
    results = {}
    for endpoint, name in tests:
        result = test_api_endpoint(endpoint, name)
        results[name] = result is not None
    
    # 输出测试结果
    print(f"\n{'='*60}")
    print("测试结果汇总:")
    print(f"{'='*60}")
    for name, success in results.items():
        status = "✓ 通过" if success else "✗ 失败"
        print(f"{name}: {status}")

if __name__ == '__main__':
    main()
