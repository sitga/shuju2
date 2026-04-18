"""
连锁超市会员消费数据分析系统
功能：模拟会员消费数据，进行数据清洗、统计分析和可视化
技术栈：Python + Pandas + Matplotlib
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import random
import warnings
warnings.filterwarnings('ignore')

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 常量定义
MEMBER_LEVELS = ['普通', '银卡', '金卡', '钻石']
PRODUCT_CATEGORIES = ['生鲜', '食品', '日用品', '家电', '服装']
PAYMENT_METHODS = ['现金', '支付宝', '微信', '银行卡', '信用卡']
TOTAL_RECORDS = 120000
MONTHS = 6


def generate_member_data():
    """
    生成会员基础数据
    返回：会员ID列表和对应的会员等级
    """
    # 假设有约20000名会员
    num_members = 20000
    member_ids = [f'M{str(i).zfill(6)}' for i in range(1, num_members + 1)]
    
    # 会员等级分布：普通50%，银卡30%，金卡15%，钻石5%
    level_weights = [0.50, 0.30, 0.15, 0.05]
    member_levels = np.random.choice(MEMBER_LEVELS, size=num_members, p=level_weights)
    
    member_dict = dict(zip(member_ids, member_levels))
    return member_dict


def generate_consumption_data(member_dict):
    """
    生成消费记录数据
    参数：member_dict - 会员字典
    返回：DataFrame格式的消费数据
    """
    print("正在生成消费数据...")
    
    # 定义各会员等级的消费特征
    level_features = {
        '普通': {'amount_range': (20, 200), 'freq_weight': 0.3, 'coupon_prob': 0.4},
        '银卡': {'amount_range': (50, 500), 'freq_weight': 0.3, 'coupon_prob': 0.5},
        '金卡': {'amount_range': (100, 1000), 'freq_weight': 0.25, 'coupon_prob': 0.6},
        '钻石': {'amount_range': (200, 3000), 'freq_weight': 0.15, 'coupon_prob': 0.7}
    }
    
    # 商品类别消费金额分布权重
    category_amount_weights = {
        '生鲜': (10, 150),
        '食品': (20, 300),
        '日用品': (30, 400),
        '家电': (200, 5000),
        '服装': (50, 1000)
    }
    
    # 生成数据
    data = []
    end_date = datetime.now()
    start_date = end_date - timedelta(days=180)  # 近6个月
    
    member_ids = list(member_dict.keys())
    member_levels = list(member_dict.values())
    
    for i in range(TOTAL_RECORDS):
        # 随机选择会员（根据会员等级权重）
        level_weights = [level_features[level]['freq_weight'] for level in member_levels]
        level_weights = np.array(level_weights) / sum(level_weights)
        member_idx = np.random.choice(len(member_ids), p=level_weights)
        member_id = member_ids[member_idx]
        member_level = member_levels[member_idx]
        
        # 生成消费日期
        random_days = random.randint(0, 180)
        consumption_date = start_date + timedelta(days=random_days)
        
        # 生成商品类别
        category = np.random.choice(PRODUCT_CATEGORIES, p=[0.25, 0.30, 0.20, 0.10, 0.15])
        
        # 生成消费金额（基于会员等级和商品类别）
        level_min, level_max = level_features[member_level]['amount_range']
        cat_min, cat_max = category_amount_weights[category]
        min_amount = max(level_min, cat_min)
        max_amount = min(level_max, cat_max)
        amount = round(random.uniform(min_amount, max_amount), 2)
        
        # 生成支付方式
        payment = np.random.choice(PAYMENT_METHODS, p=[0.10, 0.35, 0.35, 0.10, 0.10])
        
        # 生成是否使用优惠券
        use_coupon = np.random.choice([True, False], 
                                      p=[level_features[member_level]['coupon_prob'],
                                         1 - level_features[member_level]['coupon_prob']])
        
        data.append({
            '会员ID': member_id,
            '会员等级': member_level,
            '消费日期': consumption_date.strftime('%Y-%m-%d'),
            '消费金额': amount,
            '商品类别': category,
            '支付方式': payment,
            '是否使用优惠券': use_coupon
        })
        
        if (i + 1) % 20000 == 0:
            print(f"已生成 {(i + 1)}/{TOTAL_RECORDS} 条数据")
    
    df = pd.DataFrame(data)
    print(f"数据生成完成，共 {len(df)} 条记录")
    return df


def add_dirty_data(df):
    """
    添加脏数据用于测试清洗功能
    参数：df - 原始DataFrame
    返回：包含脏数据的DataFrame
    """
    print("添加脏数据用于测试...")
    df_dirty = df.copy()
    
    # 添加1%的缺失值
    n_missing = int(len(df_dirty) * 0.01)
    for _ in range(n_missing):
        idx = random.randint(0, len(df_dirty) - 1)
        col = random.choice(['消费金额', '商品类别', '支付方式'])
        df_dirty.loc[idx, col] = np.nan
    
    # 添加0.5%的异常值（负金额）
    n_negative = int(len(df_dirty) * 0.005)
    for _ in range(n_negative):
        idx = random.randint(0, len(df_dirty) - 1)
        df_dirty.loc[idx, '消费金额'] = random.uniform(-500, -10)
    
    # 添加0.5%的异常日期
    n_bad_date = int(len(df_dirty) * 0.005)
    for _ in range(n_bad_date):
        idx = random.randint(0, len(df_dirty) - 1)
        # 生成超出范围的日期（6个月前或未来）
        if random.random() > 0.5:
            bad_date = (datetime.now() - timedelta(days=300)).strftime('%Y-%m-%d')
        else:
            bad_date = (datetime.now() + timedelta(days=30)).strftime('%Y-%m-%d')
        df_dirty.loc[idx, '消费日期'] = bad_date
    
    # 添加0.3%的重复记录
    n_duplicate = int(len(df_dirty) * 0.003)
    duplicates = df_dirty.sample(n=n_duplicate)
    df_dirty = pd.concat([df_dirty, duplicates], ignore_index=True)
    
    print(f"添加了 {n_missing} 条缺失值, {n_negative} 条负金额, {n_bad_date} 条异常日期, {n_duplicate} 条重复记录")
    return df_dirty


def clean_data(df):
    """
    数据清洗函数
    处理：缺失值、异常值（负金额、异常日期）、重复记录
    参数：df - 原始DataFrame
    返回：清洗后的DataFrame
    """
    print("\n开始数据清洗...")
    original_count = len(df)
    print(f"原始数据量: {original_count}")
    
    # 1. 删除完全重复的记录
    df_clean = df.drop_duplicates()
    duplicate_removed = original_count - len(df_clean)
    print(f"删除重复记录: {duplicate_removed} 条")
    
    # 2. 处理缺失值
    missing_before = df_clean.isnull().sum().sum()
    # 删除关键字段缺失的记录
    df_clean = df_clean.dropna(subset=['会员ID', '消费日期'])
    # 对消费金额缺失的，用该会员等级的平均值填充
    for level in MEMBER_LEVELS:
        mask = (df_clean['会员等级'] == level) & (df_clean['消费金额'].isnull())
        if mask.sum() > 0:
            level_mean = df_clean[df_clean['会员等级'] == level]['消费金额'].mean()
            df_clean.loc[mask, '消费金额'] = level_mean
    # 对其他缺失值用众数填充
    df_clean['商品类别'] = df_clean['商品类别'].fillna(df_clean['商品类别'].mode()[0])
    df_clean['支付方式'] = df_clean['支付方式'].fillna(df_clean['支付方式'].mode()[0])
    print(f"处理缺失值: {missing_before} 个")
    
    # 3. 处理异常值 - 消费金额为负
    negative_count = (df_clean['消费金额'] < 0).sum()
    df_clean = df_clean[df_clean['消费金额'] > 0]
    print(f"删除负金额记录: {negative_count} 条")
    
    # 4. 处理异常日期
    df_clean['消费日期'] = pd.to_datetime(df_clean['消费日期'], errors='coerce')
    end_date = datetime.now()
    start_date = end_date - timedelta(days=180)
    
    date_invalid = df_clean['消费日期'].isnull().sum()
    df_clean = df_clean.dropna(subset=['消费日期'])
    
    date_out_of_range = ((df_clean['消费日期'] < start_date) | (df_clean['消费日期'] > end_date)).sum()
    df_clean = df_clean[(df_clean['消费日期'] >= start_date) & (df_clean['消费日期'] <= end_date)]
    print(f"删除无效日期: {date_invalid} 条, 超出范围日期: {date_out_of_range} 条")
    
    # 5. 数据类型转换
    df_clean['消费金额'] = pd.to_numeric(df_clean['消费金额'], errors='coerce')
    df_clean = df_clean.dropna(subset=['消费金额'])
    
    final_count = len(df_clean)
    print(f"清洗后数据量: {final_count}")
    print(f"清洗比例: {(original_count - final_count) / original_count * 100:.2f}%")
    
    return df_clean


def analyze_member_level(df):
    """
    分析不同会员等级的消费特征
    参数：df - 清洗后的DataFrame
    返回：会员等级分析结果字典
    """
    print("\n=== 会员等级分析 ===")
    
    results = {}
    
    for level in MEMBER_LEVELS:
        level_data = df[df['会员等级'] == level]
        
        if len(level_data) == 0:
            continue
        
        # 消费频次（平均每人消费次数）
        member_count = level_data['会员ID'].nunique()
        total_orders = len(level_data)
        freq = total_orders / member_count if member_count > 0 else 0
        
        # 客单价
        avg_amount = level_data['消费金额'].mean()
        
        # 总消费金额
        total_amount = level_data['消费金额'].sum()
        
        # 复购率（近3个月消费≥2次的会员占比）
        three_months_ago = datetime.now() - timedelta(days=90)
        recent_data = level_data[level_data['消费日期'] >= three_months_ago]
        member_purchase_count = recent_data.groupby('会员ID').size()
        repurchase_members = (member_purchase_count >= 2).sum()
        repurchase_rate = repurchase_members / member_count if member_count > 0 else 0
        
        results[level] = {
            '会员数': member_count,
            '订单数': total_orders,
            '消费频次': round(freq, 2),
            '客单价': round(avg_amount, 2),
            '总消费金额': round(total_amount, 2),
            '复购率': round(repurchase_rate * 100, 2)
        }
        
        print(f"\n【{level}会员】")
        print(f"  会员数: {member_count}")
        print(f"  消费频次: {freq:.2f} 次/人")
        print(f"  客单价: ¥{avg_amount:.2f}")
        print(f"  总消费金额: ¥{total_amount:.2f}")
        print(f"  复购率: {repurchase_rate * 100:.2f}%")
    
    return results


def analyze_product_category(df):
    """
    分析不同商品类别的销售情况
    参数：df - 清洗后的DataFrame
    返回：商品类别分析结果
    """
    print("\n=== 商品类别分析 ===")
    
    category_stats = df.groupby('商品类别').agg({
        '消费金额': ['sum', 'mean', 'count']
    }).round(2)
    category_stats.columns = ['销售额', '平均客单价', '销量']
    category_stats = category_stats.sort_values('销售额', ascending=False)
    
    # 计算销售额占比
    total_sales = category_stats['销售额'].sum()
    category_stats['销售额占比'] = (category_stats['销售额'] / total_sales * 100).round(2)
    
    print(category_stats)
    
    return category_stats


def analyze_coupon_effect(df):
    """
    分析优惠券使用情况对客单价的影响
    参数：df - 清洗后的DataFrame
    返回：优惠券分析结果
    """
    print("\n=== 优惠券使用分析 ===")
    
    coupon_stats = df.groupby('是否使用优惠券')['消费金额'].agg(['mean', 'count']).round(2)
    coupon_stats.columns = ['平均客单价', '订单数']
    
    print(coupon_stats)
    
    # 计算提升效果
    with_coupon = coupon_stats.loc[True, '平均客单价'] if True in coupon_stats.index else 0
    without_coupon = coupon_stats.loc[False, '平均客单价'] if False in coupon_stats.index else 0
    
    if without_coupon > 0:
        lift = (with_coupon - without_coupon) / without_coupon * 100
        print(f"\n优惠券对客单价的提升: {lift:.2f}%")
    
    return coupon_stats


def analyze_monthly_trend(df):
    """
    分析月度消费趋势
    参数：df - 清洗后的DataFrame
    返回：月度趋势数据
    """
    print("\n=== 月度消费趋势分析 ===")
    
    df['月份'] = df['消费日期'].dt.to_period('M')
    
    monthly_stats = df.groupby('月份').agg({
        '消费金额': ['sum', 'mean', 'count']
    }).round(2)
    monthly_stats.columns = ['总消费金额', '平均客单价', '订单数']
    
    print(monthly_stats)
    
    return monthly_stats


def create_visualizations(df, member_analysis, category_stats, coupon_stats, monthly_stats):
    """
    创建可视化图表
    参数：
        df - 清洗后的DataFrame
        member_analysis - 会员等级分析结果
        category_stats - 商品类别分析结果
        coupon_stats - 优惠券分析结果
        monthly_stats - 月度趋势数据
    """
    print("\n正在生成可视化图表...")
    
    # 创建输出目录
    import os
    output_dir = 'output'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 1. 堆叠柱状图：不同会员等级的月度消费金额（按商品类别堆叠）
    fig1, ax1 = plt.subplots(figsize=(14, 8))
    
    df['月份'] = df['消费日期'].dt.to_period('M').astype(str)
    pivot_data = df.groupby(['月份', '会员等级', '商品类别'])['消费金额'].sum().unstack(fill_value=0)
    
    # 为每个会员等级创建一个子图
    fig1, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    for idx, level in enumerate(MEMBER_LEVELS):
        ax = axes[idx]
        level_data = df[df['会员等级'] == level]
        if len(level_data) > 0:
            monthly_category = level_data.groupby(['月份', '商品类别'])['消费金额'].sum().unstack(fill_value=0)
            monthly_category.plot(kind='bar', stacked=True, ax=ax, colormap='Set3')
            ax.set_title(f'{level}会员 - 月度消费金额（按商品类别）', fontsize=12, fontweight='bold')
            ax.set_xlabel('月份', fontsize=10)
            ax.set_ylabel('消费金额（元）', fontsize=10)
            ax.legend(title='商品类别', bbox_to_anchor=(1.05, 1), loc='upper left')
            ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/stacked_bar_monthly.png', dpi=300, bbox_inches='tight')
    print(f"图表1已保存: {output_dir}/stacked_bar_monthly.png")
    plt.close()
    
    # 2. 箱线图：不同会员等级的客单价分布
    fig2, ax2 = plt.subplots(figsize=(12, 8))
    
    box_data = []
    box_labels = []
    for level in MEMBER_LEVELS:
        level_amounts = df[df['会员等级'] == level]['消费金额'].values
        if len(level_amounts) > 0:
            box_data.append(level_amounts)
            box_labels.append(level)
    
    bp = ax2.boxplot(box_data, labels=box_labels, patch_artist=True)
    colors = ['#FF9999', '#66B2FF', '#99FF99', '#FFCC99']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    
    ax2.set_title('不同会员等级的客单价分布', fontsize=14, fontweight='bold')
    ax2.set_xlabel('会员等级', fontsize=12)
    ax2.set_ylabel('消费金额（元）', fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/boxplot_member_level.png', dpi=300, bbox_inches='tight')
    print(f"图表2已保存: {output_dir}/boxplot_member_level.png")
    plt.close()
    
    # 3. 饼图：商品类别销售额占比
    fig3, ax3 = plt.subplots(figsize=(10, 8))
    
    sales_by_category = df.groupby('商品类别')['消费金额'].sum().sort_values(ascending=False)
    colors_pie = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8']
    
    wedges, texts, autotexts = ax3.pie(sales_by_category.values, 
                                        labels=sales_by_category.index,
                                        autopct='%1.1f%%',
                                        colors=colors_pie,
                                        explode=[0.05 if i == 0 else 0 for i in range(len(sales_by_category))],
                                        shadow=True,
                                        startangle=90)
    
    ax3.set_title('商品类别销售额占比', fontsize=14, fontweight='bold')
    
    # 添加图例
    ax3.legend(wedges, [f'{cat}: ¥{val:,.0f}' for cat, val in sales_by_category.items()],
               title="销售额",
               loc="center left",
               bbox_to_anchor=(1, 0, 0.5, 1))
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/pie_category.png', dpi=300, bbox_inches='tight')
    print(f"图表3已保存: {output_dir}/pie_category.png")
    plt.close()
    
    # 4. 分组柱状图：是否使用优惠券的平均客单价对比
    fig4, ax4 = plt.subplots(figsize=(10, 6))
    
    coupon_comparison = df.groupby(['会员等级', '是否使用优惠券'])['消费金额'].mean().unstack()
    
    x = np.arange(len(MEMBER_LEVELS))
    width = 0.35
    
    bars1 = ax4.bar(x - width/2, coupon_comparison[False].values, width, 
                     label='未使用优惠券', color='#FF6B6B', alpha=0.8)
    bars2 = ax4.bar(x + width/2, coupon_comparison[True].values, width,
                     label='使用优惠券', color='#4ECDC4', alpha=0.8)
    
    ax4.set_title('是否使用优惠券的平均客单价对比', fontsize=14, fontweight='bold')
    ax4.set_xlabel('会员等级', fontsize=12)
    ax4.set_ylabel('平均客单价（元）', fontsize=12)
    ax4.set_xticks(x)
    ax4.set_xticklabels(MEMBER_LEVELS)
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis='y')
    
    # 在柱子上添加数值标签
    for bar in bars1:
        height = bar.get_height()
        ax4.annotate(f'¥{height:.0f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)
    
    for bar in bars2:
        height = bar.get_height()
        ax4.annotate(f'¥{height:.0f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/bar_coupon_comparison.png', dpi=300, bbox_inches='tight')
    print(f"图表4已保存: {output_dir}/bar_coupon_comparison.png")
    plt.close()
    
    print(f"\n所有图表已保存到 {output_dir}/ 目录")


def generate_report(member_analysis, category_stats, coupon_stats, monthly_stats):
    """
    生成分析报告
    """
    print("\n" + "="*60)
    print("连锁超市会员消费数据分析报告")
    print("="*60)
    
    print("\n【一、会员等级消费特征】")
    for level, stats in member_analysis.items():
        print(f"\n{level}会员:")
        print(f"  - 会员数量: {stats['会员数']} 人")
        print(f"  - 人均消费频次: {stats['消费频次']} 次")
        print(f"  - 平均客单价: ¥{stats['客单价']}")
        print(f"  - 总消费金额: ¥{stats['总消费金额']:,.2f}")
        print(f"  - 近3个月复购率: {stats['复购率']}%")
    
    print("\n【二、商品类别销售情况】")
    for category in category_stats.index:
        stats = category_stats.loc[category]
        print(f"\n{category}:")
        print(f"  - 销售额: ¥{stats['销售额']:,.2f} (占比 {stats['销售额占比']}%)")
        print(f"  - 销量: {stats['销量']} 单")
        print(f"  - 平均客单价: ¥{stats['平均客单价']}")
    
    print("\n【三、优惠券使用效果】")
    for use_coupon in coupon_stats.index:
        status = "使用" if use_coupon else "未使用"
        stats = coupon_stats.loc[use_coupon]
        print(f"\n{status}优惠券:")
        print(f"  - 平均客单价: ¥{stats['平均客单价']}")
        print(f"  - 订单数: {stats['订单数']} 单")
    
    if True in coupon_stats.index and False in coupon_stats.index:
        lift = (coupon_stats.loc[True, '平均客单价'] - coupon_stats.loc[False, '平均客单价']) / coupon_stats.loc[False, '平均客单价'] * 100
        print(f"\n优惠券对客单价的提升效果: {lift:.2f}%")
    
    print("\n【四、月度消费趋势】")
    for month in monthly_stats.index:
        stats = monthly_stats.loc[month]
        print(f"\n{month}:")
        print(f"  - 总消费金额: ¥{stats['总消费金额']:,.2f}")
        print(f"  - 订单数: {stats['订单数']} 单")
        print(f"  - 平均客单价: ¥{stats['平均客单价']}")
    
    print("\n【五、业务建议】")
    
    # 根据分析结果生成建议
    best_category = category_stats.index[0]
    print(f"1. 商品策略: {best_category}是销售额最高的品类，建议增加该品类促销力度")
    
    # 找出复购率最高的会员等级
    best_repurchase = max(member_analysis.items(), key=lambda x: x[1]['复购率'])
    print(f"2. 会员运营: {best_repurchase[0]}会员复购率最高({best_repurchase[1]['复购率']}%)，可作为重点维护对象")
    
    # 优惠券建议
    if True in coupon_stats.index and False in coupon_stats.index:
        if coupon_stats.loc[True, '平均客单价'] > coupon_stats.loc[False, '平均客单价']:
            print("3. 促销策略: 优惠券能有效提升客单价，建议加大优惠券发放力度")
    
    print("\n" + "="*60)


def main():
    """
    主函数：执行完整的数据分析流程
    """
    print("="*60)
    print("连锁超市会员消费数据分析系统")
    print("="*60)
    
    # 设置随机种子以保证结果可复现
    random.seed(42)
    np.random.seed(42)
    
    # 1. 生成会员数据
    member_dict = generate_member_data()
    
    # 2. 生成消费数据
    df_raw = generate_consumption_data(member_dict)
    
    # 3. 添加脏数据（用于测试清洗功能）
    df_dirty = add_dirty_data(df_raw)
    
    # 4. 数据清洗
    df_clean = clean_data(df_dirty)
    
    # 5. 统计分析
    member_analysis = analyze_member_level(df_clean)
    category_stats = analyze_product_category(df_clean)
    coupon_stats = analyze_coupon_effect(df_clean)
    monthly_stats = analyze_monthly_trend(df_clean)
    
    # 6. 可视化
    create_visualizations(df_clean, member_analysis, category_stats, coupon_stats, monthly_stats)
    
    # 7. 生成报告
    generate_report(member_analysis, category_stats, coupon_stats, monthly_stats)
    
    # 8. 保存清洗后的数据
    df_clean.to_csv('output/cleaned_data.csv', index=False, encoding='utf-8-sig')
    print("\n清洗后的数据已保存到: output/cleaned_data.csv")
    
    print("\n分析完成！")


if __name__ == '__main__':
    main()
