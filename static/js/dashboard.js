// 全局变量
let assetChart, ageChart, occupationChart, profileChart, trendChart;

// 初始化函数
document.addEventListener('DOMContentLoaded', function() {
    // 更新当前时间
    updateCurrentTime();
    setInterval(updateCurrentTime, 1000);
    
    // 初始化图表
    initCharts();
    
    // 加载数据
    loadAllData();
    
    // 窗口大小变化时重新渲染图表
    window.addEventListener('resize', function() {
        assetChart && assetChart.resize();
        ageChart && ageChart.resize();
        occupationChart && occupationChart.resize();
        profileChart && profileChart.resize();
        trendChart && trendChart.resize();
    });
});

// 更新当前时间
function updateCurrentTime() {
    const now = new Date();
    const timeStr = now.toLocaleString('zh-CN', {
        year: 'numeric',
        month: '2-digit',
        day: '2-digit',
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
        hour12: false
    });
    document.getElementById('currentTime').textContent = timeStr;
}

// 初始化图表
function initCharts() {
    assetChart = echarts.init(document.getElementById('assetChart'));
    ageChart = echarts.init(document.getElementById('ageChart'));
    occupationChart = echarts.init(document.getElementById('occupationChart'));
    profileChart = echarts.init(document.getElementById('profileChart'));
    trendChart = echarts.init(document.getElementById('trendChart'));
}

// 加载所有数据
async function loadAllData() {
    try {
        await Promise.all([
            loadSummaryData(),
            loadAssetDistribution(),
            loadAgeDistribution(),
            loadOccupationDistribution(),
            loadHighPotentialProfile(),
            loadMarketingTrend()
        ]);
    } catch (error) {
        console.error('加载数据失败:', error);
    }
}

// 加载汇总数据
async function loadSummaryData() {
    try {
        const response = await fetch('/api/summary');
        const result = await response.json();
        
        if (result.success) {
            const data = result.data;
            animateNumber('totalCustomers', data.total_customers);
            animateNumber('totalAssets', formatNumber(data.total_assets), true);
            animateNumber('avgIncome', formatNumber(data.avg_monthly_income), true);
            animateNumber('highValueCustomers', data.high_value_customers);
            document.getElementById('successRate').textContent = data.marketing_success_rate + '%';
        }
    } catch (error) {
        console.error('加载汇总数据失败:', error);
    }
}

// 加载资产分布数据
async function loadAssetDistribution() {
    try {
        const response = await fetch('/api/asset-distribution');
        const result = await response.json();
        
        if (result.success) {
            renderAssetChart(result.data);
        }
    } catch (error) {
        console.error('加载资产分布数据失败:', error);
    }
}

// 加载年龄分布数据
async function loadAgeDistribution() {
    try {
        const response = await fetch('/api/age-distribution');
        const result = await response.json();
        
        if (result.success) {
            renderAgeChart(result.data);
        }
    } catch (error) {
        console.error('加载年龄分布数据失败:', error);
    }
}

// 加载职业分布数据
async function loadOccupationDistribution() {
    try {
        const response = await fetch('/api/occupation-distribution');
        const result = await response.json();
        
        if (result.success) {
            renderOccupationChart(result.data);
        }
    } catch (error) {
        console.error('加载职业分布数据失败:', error);
    }
}

// 加载高潜力客户画像
async function loadHighPotentialProfile() {
    try {
        const response = await fetch('/api/high-potential-profile');
        const result = await response.json();
        
        if (result.success) {
            renderProfileChart(result.data);
        }
    } catch (error) {
        console.error('加载高潜力客户画像失败:', error);
    }
}

// 加载营销趋势数据
async function loadMarketingTrend() {
    try {
        const response = await fetch('/api/marketing-trend');
        const result = await response.json();
        
        if (result.success) {
            renderTrendChart(result.data);
        }
    } catch (error) {
        console.error('加载营销趋势数据失败:', error);
    }
}

// 渲染资产分布图表（环形饼图）
function renderAssetChart(data) {
    const option = {
        tooltip: {
            trigger: 'item',
            formatter: '{b}: {c}人 ({d}%)',
            backgroundColor: 'rgba(0, 30, 60, 0.9)',
            borderColor: '#00d4ff',
            textStyle: { color: '#fff' }
        },
        legend: {
            orient: 'vertical',
            right: '5%',
            top: 'center',
            textStyle: { color: '#a0c4ff' },
            itemWidth: 12,
            itemHeight: 12
        },
        series: [
            {
                name: '资产等级',
                type: 'pie',
                radius: ['40%', '70%'],
                center: ['35%', '50%'],
                avoidLabelOverlap: false,
                itemStyle: {
                    borderRadius: 10,
                    borderColor: '#0c1929',
                    borderWidth: 2
                },
                label: {
                    show: true,
                    position: 'outside',
                    formatter: '{b}\n{d}%',
                    color: '#00d4ff',
                    fontSize: 12
                },
                emphasis: {
                    label: {
                        show: true,
                        fontSize: 14,
                        fontWeight: 'bold'
                    },
                    itemStyle: {
                        shadowBlur: 10,
                        shadowOffsetX: 0,
                        shadowColor: 'rgba(0, 212, 255, 0.5)'
                    }
                },
                labelLine: {
                    show: true,
                    lineStyle: { color: '#00d4ff' }
                },
                data: data.categories.map((category, index) => ({
                    value: data.values[index],
                    name: category,
                    itemStyle: {
                        color: getColor(index)
                    }
                }))
            }
        ]
    };
    
    assetChart.setOption(option);
}

// 渲染年龄分布图表（堆叠柱状图）
function renderAgeChart(data) {
    const option = {
        tooltip: {
            trigger: 'axis',
            axisPointer: {
                type: 'shadow'
            },
            backgroundColor: 'rgba(0, 30, 60, 0.9)',
            borderColor: '#00d4ff',
            textStyle: { color: '#fff' }
        },
        legend: {
            data: ['男性', '女性'],
            textStyle: { color: '#a0c4ff' },
            top: 0
        },
        grid: {
            left: '3%',
            right: '4%',
            bottom: '3%',
            top: '15%',
            containLabel: true
        },
        xAxis: {
            type: 'category',
            data: data.categories,
            axisLine: {
                lineStyle: { color: '#00d4ff' }
            },
            axisLabel: {
                color: '#a0c4ff',
                fontSize: 11
            }
        },
        yAxis: {
            type: 'value',
            axisLine: {
                lineStyle: { color: '#00d4ff' }
            },
            axisLabel: {
                color: '#a0c4ff',
                fontSize: 11
            },
            splitLine: {
                lineStyle: { color: 'rgba(0, 212, 255, 0.1)' }
            }
        },
        series: [
            {
                name: '男性',
                type: 'bar',
                stack: 'total',
                data: data.male_values,
                itemStyle: {
                    color: '#0099ff',
                    borderRadius: [4, 4, 0, 0]
                },
                emphasis: {
                    itemStyle: {
                        shadowBlur: 10,
                        shadowColor: 'rgba(0, 153, 255, 0.5)'
                    }
                }
            },
            {
                name: '女性',
                type: 'bar',
                stack: 'total',
                data: data.female_values,
                itemStyle: {
                    color: '#ff66b2',
                    borderRadius: [4, 4, 0, 0]
                },
                emphasis: {
                    itemStyle: {
                        shadowBlur: 10,
                        shadowColor: 'rgba(255, 102, 178, 0.5)'
                    }
                }
            }
        ]
    };
    
    ageChart.setOption(option);
}

// 渲染职业分布图表（环形图）
function renderOccupationChart(data) {
    const option = {
        tooltip: {
            trigger: 'item',
            formatter: '{b}: {c}人 ({d}%)',
            backgroundColor: 'rgba(0, 30, 60, 0.9)',
            borderColor: '#00d4ff',
            textStyle: { color: '#fff' }
        },
        legend: {
            orient: 'vertical',
            right: '5%',
            top: 'center',
            textStyle: { color: '#a0c4ff' },
            itemWidth: 12,
            itemHeight: 12
        },
        series: [
            {
                name: '职业类型',
                type: 'pie',
                radius: ['30%', '60%'],
                center: ['35%', '50%'],
                roseType: 'radius',
                itemStyle: {
                    borderRadius: 8,
                    borderColor: '#0c1929',
                    borderWidth: 2
                },
                label: {
                    show: true,
                    position: 'outside',
                    formatter: '{b}\n{d}%',
                    color: '#00d4ff',
                    fontSize: 11
                },
                emphasis: {
                    label: {
                        show: true,
                        fontSize: 13,
                        fontWeight: 'bold'
                    },
                    itemStyle: {
                        shadowBlur: 10,
                        shadowOffsetX: 0,
                        shadowColor: 'rgba(0, 212, 255, 0.5)'
                    }
                },
                labelLine: {
                    show: true,
                    lineStyle: { color: '#00d4ff' }
                },
                data: data.categories.map((category, index) => ({
                    value: data.values[index],
                    name: category,
                    itemStyle: {
                        color: getColor(index + 2)
                    }
                }))
            }
        ]
    };
    
    occupationChart.setOption(option);
}

// 渲染高潜力客户画像图表（雷达图）
function renderProfileChart(data) {
    const option = {
        tooltip: {
            trigger: 'item',
            backgroundColor: 'rgba(0, 30, 60, 0.9)',
            borderColor: '#00d4ff',
            textStyle: { color: '#fff' }
        },
        legend: {
            data: ['高潜力客户', '平均水平'],
            textStyle: { color: '#a0c4ff' },
            top: 0
        },
        radar: {
            indicator: data.indicators.map(indicator => ({
                name: indicator,
                max: 100
            })),
            center: ['50%', '55%'],
            radius: '60%',
            axisName: {
                color: '#00d4ff',
                fontSize: 12
            },
            splitLine: {
                lineStyle: {
                    color: 'rgba(0, 212, 255, 0.2)'
                }
            },
            splitArea: {
                show: true,
                areaStyle: {
                    color: [
                        'rgba(0, 212, 255, 0.05)',
                        'rgba(0, 212, 255, 0.1)'
                    ]
                }
            },
            axisLine: {
                lineStyle: { color: 'rgba(0, 212, 255, 0.3)' }
            }
        },
        series: [
            {
                name: '客户画像对比',
                type: 'radar',
                data: [
                    {
                        value: data.high_potential_values,
                        name: '高潜力客户',
                        itemStyle: {
                            color: '#00d4ff'
                        },
                        areaStyle: {
                            color: 'rgba(0, 212, 255, 0.3)'
                        }
                    },
                    {
                        value: data.average_values,
                        name: '平均水平',
                        itemStyle: {
                            color: '#ff9900'
                        },
                        areaStyle: {
                            color: 'rgba(255, 153, 0, 0.2)'
                        }
                    }
                ]
            }
        ]
    };
    
    profileChart.setOption(option);
}

// 渲染营销趋势图表（多折线图）
function renderTrendChart(data) {
    const option = {
        tooltip: {
            trigger: 'axis',
            backgroundColor: 'rgba(0, 30, 60, 0.9)',
            borderColor: '#00d4ff',
            textStyle: { color: '#fff' }
        },
        legend: {
            data: ['成功', '失败', '考虑中', '未接通'],
            textStyle: { color: '#a0c4ff' },
            top: 0,
            textStyle: { color: '#a0c4ff', fontSize: 10 }
        },
        grid: {
            left: '3%',
            right: '4%',
            bottom: '3%',
            top: '15%',
            containLabel: true
        },
        xAxis: {
            type: 'category',
            boundaryGap: false,
            data: data.months,
            axisLine: {
                lineStyle: { color: '#00d4ff' }
            },
            axisLabel: {
                color: '#a0c4ff',
                fontSize: 10
            }
        },
        yAxis: {
            type: 'value',
            axisLine: {
                lineStyle: { color: '#00d4ff' }
            },
            axisLabel: {
                color: '#a0c4ff',
                fontSize: 10
            },
            splitLine: {
                lineStyle: { color: 'rgba(0, 212, 255, 0.1)' }
            }
        },
        series: [
            {
                name: '成功',
                type: 'line',
                smooth: true,
                data: data.success_values,
                itemStyle: {
                    color: '#00ff88'
                },
                lineStyle: {
                    width: 2
                },
                areaStyle: {
                    color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
                        { offset: 0, color: 'rgba(0, 255, 136, 0.3)' },
                        { offset: 1, color: 'rgba(0, 255, 136, 0.05)' }
                    ])
                }
            },
            {
                name: '失败',
                type: 'line',
                smooth: true,
                data: data.failure_values,
                itemStyle: {
                    color: '#ff4444'
                },
                lineStyle: {
                    width: 2
                }
            },
            {
                name: '考虑中',
                type: 'line',
                smooth: true,
                data: data.considering_values,
                itemStyle: {
                    color: '#ffaa00'
                },
                lineStyle: {
                    width: 2
                }
            },
            {
                name: '未接通',
                type: 'line',
                smooth: true,
                data: data.not_connected_values,
                itemStyle: {
                    color: '#888888'
                },
                lineStyle: {
                    width: 2,
                    type: 'dashed'
                }
            }
        ]
    };
    
    trendChart.setOption(option);
}

// 数字动画效果
function animateNumber(elementId, targetValue, isDecimal = false) {
    const element = document.getElementById(elementId);
    const startValue = 0;
    const duration = 1500;
    const startTime = performance.now();
    
    function update(currentTime) {
        const elapsed = currentTime - startTime;
        const progress = Math.min(elapsed / duration, 1);
        
        const easeProgress = 1 - Math.pow(1 - progress, 3);
        
        let currentValue;
        if (isDecimal) {
            currentValue = (startValue + (parseFloat(targetValue.replace(/,/g, '')) - startValue) * easeProgress).toFixed(2);
        } else {
            currentValue = Math.floor(startValue + (parseInt(targetValue) - startValue) * easeProgress);
        }
        
        if (isDecimal) {
            element.textContent = formatNumber(parseFloat(currentValue));
        } else {
            element.textContent = currentValue.toLocaleString();
        }
        
        if (progress < 1) {
            requestAnimationFrame(update);
        }
    }
    
    requestAnimationFrame(update);
}

// 格式化数字（添加千分位分隔符）
function formatNumber(num) {
    return num.toLocaleString('zh-CN', {
        minimumFractionDigits: 2,
        maximumFractionDigits: 2
    });
}

// 获取颜色
function getColor(index) {
    const colors = [
        '#00d4ff',
        '#0099ff',
        '#0066cc',
        '#00ff88',
        '#ffaa00',
        '#ff66b2',
        '#9966ff',
        '#66cc99',
        '#ff9966',
        '#6699ff'
    ];
    return colors[index % colors.length];
}
