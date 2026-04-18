# -*- coding: utf-8 -*-
"""
连锁超市会员消费数据分析系统
功能：数据生成、清洗、统计分析、可视化
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import random

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def generate_member_data(num_records=120000, num_members=8000):
    """
    生成模拟会员消费数据
    
    参数:
        num_records: 消费记录数量
        num_members: 会员数量
    
    返回:
        DataFrame: 包含会员消费数据的DataFrame
    """
    np.random.seed(42)
    random.seed(42)
    
    member_levels = ['普通', '银卡', '金卡', '钻石']
    level_weights = [0.5, 0.3, 0.15, 0.05]
    
    categories = ['生鲜', '食品', '日用品', '家电', '服装']
    category_weights = [0.25, 0.30, 0.20, 0.15, 0.10]
    
    payment_methods = ['现金', '微信', '支付宝', '银行卡']
    payment_weights = [0.15, 0.40, 0.35, 0.10]
    
    member_ids = [f'M{str(i).zfill(5)}' for i in range(1, num_members + 1)]
    member_level_map = dict(zip(member_ids, np.random.choice(member_levels, num_members, p=level_weights)))
    
    end_date = datetime(2024, 12, 31)
    start_date = end_date - timedelta(days=180)
    date_range = (end_date - start_date).days
    
    data = []
    for _ in range(num_records):
        member_id = random.choice(member_ids)
        member_level = member_level_map[member_id]
        
        consume_date = start_date + timedelta(days=random.randint(0, date_range))
        
        if member_level == '普通':
            base_amount = np.random.exponential(80)
        elif member_level == '银卡':
            base_amount = np.random.exponential(120)
        elif member_level == '金卡':
            base_amount = np.random.exponential(180)
        else:
            base_amount = np.random.exponential(300)
        
        consume_amount = round(base_amount + 20, 2)
        
        category = np.random.choice(categories, p=category_weights)
        
        if category == '家电':
            consume_amount = round(consume_amount * np.random.uniform(1.5, 3.0), 2)
        elif category == '服装':
            consume_amount = round(consume_amount * np.random.uniform(1.2, 2.0), 2)
        elif category == '生鲜':
            consume_amount = round(consume_amount * np.random.uniform(0.5, 1.0), 2)
        
        payment = np.random.choice(payment_methods, p=payment_weights)
        
        use_coupon = np.random.choice([True, False], p=[0.35, 0.65])
        
        data.append({
            '会员ID': member_id,
            '会员等级': member_level,
            '消费日期': consume_date,
            '消费金额': consume_amount,
            '商品类别': category,
            '支付方式': payment,
            '是否使用优惠券': use_coupon
        })
    
    df = pd.DataFrame(data)
    df = df.sort_values('消费日期').reset_index(drop=True)
    
    return df


def add_noise_data(df, noise_ratio=0.02):
    """
    添加噪声数据（缺失值、异常值、重复记录）用于演示数据清洗
    
    参数:
        df: 原始DataFrame
        noise_ratio: 噪声比例
    
    返回:
        DataFrame: 包含噪声的DataFrame
    """
    df_noisy = df.copy()
    n_noise = int(len(df_noisy) * noise_ratio)
    
    missing_indices = np.random.choice(df_noisy.index, n_noise // 3, replace=False)
    for idx in missing_indices:
        col = np.random.choice(['消费金额', '商品类别', '支付方式'])
        df_noisy.loc[idx, col] = np.nan
    
    negative_indices = np.random.choice(df_noisy.index, n_noise // 3, replace=False)
    df_noisy.loc[negative_indices, '消费金额'] = -np.abs(np.random.uniform(10, 100, len(negative_indices)))
    
    duplicate_indices = np.random.choice(df_noisy.index, n_noise // 3, replace=False)
    duplicates = df_noisy.loc[duplicate_indices].copy()
    df_noisy = pd.concat([df_noisy, duplicates], ignore_index=True)
    
    return df_noisy


def clean_data(df):
    """
    数据清洗：处理缺失值、异常值、重复记录
    
    参数:
        df: 原始DataFrame
    
    返回:
        DataFrame: 清洗后的DataFrame
    """
    df_clean = df.copy()
    
    print(f"原始数据量: {len(df_clean)} 条")
    
    before_missing = len(df_clean)
    df_clean = df_clean.dropna(subset=['消费金额', '商品类别', '支付方式'])
    print(f"删除缺失值: {before_missing - len(df_clean)} 条")
    
    before_negative = len(df_clean)
    df_clean = df_clean[df_clean['消费金额'] > 0]
    print(f"删除异常金额(<=0): {before_negative - len(df_clean)} 条")
    
    end_date = datetime(2024, 12, 31)
    start_date = end_date - timedelta(days=180)
    before_date = len(df_clean)
    df_clean = df_clean[(df_clean['消费日期'] >= start_date) & (df_clean['消费日期'] <= end_date)]
    print(f"删除日期异常: {before_date - len(df_clean)} 条")
    
    before_duplicate = len(df_clean)
    df_clean = df_clean.drop_duplicates()
    print(f"删除重复记录: {before_duplicate - len(df_clean)} 条")
    
    print(f"清洗后数据量: {len(df_clean)} 条")
    
    return df_clean.reset_index(drop=True)


def calculate_statistics(df):
    """
    统计分析：计算各项指标
    
    参数:
        df: 清洗后的DataFrame
    
    返回:
        dict: 包含各项统计结果的字典
    """
    stats = {}
    
    level_stats = df.groupby('会员等级').agg({
        '消费金额': ['count', 'sum', 'mean']
    }).reset_index()
    level_stats.columns = ['会员等级', '消费次数', '总消费金额', '平均客单价']
    level_stats['会员数'] = df.groupby('会员等级')['会员ID'].nunique().values
    level_stats['客单价中位数'] = df.groupby('会员等级')['消费金额'].median().values
    
    member_purchase_count = df.groupby('会员ID').size()
    repeat_members = (member_purchase_count >= 2).sum()
    total_members = len(member_purchase_count)
    overall_repeat_rate = repeat_members / total_members * 100
    
    end_date = df['消费日期'].max()
    recent_3_months = end_date - timedelta(days=90)
    recent_df = df[df['消费日期'] >= recent_3_months]
    recent_member_count = recent_df.groupby('会员ID').size()
    recent_repeat_members = (recent_member_count >= 2).sum()
    recent_total_members = len(recent_member_count)
    recent_repeat_rate = recent_repeat_members / recent_total_members * 100 if recent_total_members > 0 else 0
    
    level_repeat_rates = {}
    for level in ['普通', '银卡', '金卡', '钻石']:
        level_recent_df = recent_df[recent_df['会员等级'] == level]
        if len(level_recent_df) > 0:
            level_member_count = level_recent_df.groupby('会员ID').size()
            level_repeat = (level_member_count >= 2).sum()
            level_total = len(level_member_count)
            level_repeat_rates[level] = level_repeat / level_total * 100 if level_total > 0 else 0
        else:
            level_repeat_rates[level] = 0
    
    stats['会员等级统计'] = level_stats
    stats['整体复购率'] = overall_repeat_rate
    stats['近3月复购率'] = recent_repeat_rate
    stats['各等级复购率'] = level_repeat_rates
    
    category_stats = df.groupby('商品类别').agg({
        '消费金额': ['sum', 'count', 'mean']
    }).reset_index()
    category_stats.columns = ['商品类别', '销售额', '销量', '平均单价']
    category_stats['销售额占比'] = category_stats['销售额'] / category_stats['销售额'].sum() * 100
    category_stats = category_stats.sort_values('销售额', ascending=False)
    
    stats['商品类别统计'] = category_stats
    
    coupon_stats = df.groupby('是否使用优惠券').agg({
        '消费金额': ['mean', 'median', 'sum', 'count']
    }).reset_index()
    coupon_stats.columns = ['是否使用优惠券', '平均客单价', '客单价中位数', '总消费', '消费次数']
    coupon_stats['是否使用优惠券'] = coupon_stats['是否使用优惠券'].map({True: '使用优惠券', False: '未使用优惠券'})
    
    stats['优惠券统计'] = coupon_stats
    
    df['月份'] = df['消费日期'].dt.to_period('M')
    monthly_stats = df.groupby('月份').agg({
        '消费金额': ['sum', 'mean', 'count'],
        '会员ID': 'nunique'
    }).reset_index()
    monthly_stats.columns = ['月份', '月度消费总额', '平均客单价', '消费次数', '消费会员数']
    monthly_stats['月份'] = monthly_stats['月份'].astype(str)
    
    stats['月度统计'] = monthly_stats
    
    monthly_category = df.groupby(['月份', '商品类别'])['消费金额'].sum().unstack(fill_value=0)
    monthly_category.index = monthly_category.index.astype(str)
    
    stats['月度商品类别消费'] = monthly_category
    
    return stats


def create_visualizations(df, stats, output_dir='.'):
    """
    创建可视化图表
    
    参数:
        df: 清洗后的DataFrame
        stats: 统计结果字典
        output_dir: 输出目录
    """
    level_order = ['普通', '银卡', '金卡', '钻石']
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6']
    
    monthly_category = stats['月度商品类别消费']
    monthly_by_level = df.groupby([df['消费日期'].dt.to_period('M').astype(str), '会员等级'])['消费金额'].sum().unstack(fill_value=0)
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    x = np.arange(len(monthly_by_level.index))
    width = 0.2
    
    for i, level in enumerate(level_order):
        if level in monthly_by_level.columns:
            bottom = np.zeros(len(monthly_by_level.index))
            for j, category in enumerate(['生鲜', '食品', '日用品', '家电', '服装']):
                category_data = df[(df['会员等级'] == level)].groupby(df['消费日期'].dt.to_period('M').astype(str))['消费金额'].sum()
                category_data = category_data.reindex(monthly_by_level.index, fill_value=0)
                ax.bar(x + i * width, category_data, width, label=f'{level}-{category}' if i == 0 else '', 
                       bottom=bottom, color=colors[j], alpha=0.8)
                bottom += category_data
    
    ax.set_xlabel('月份', fontsize=12)
    ax.set_ylabel('消费金额（元）', fontsize=12)
    ax.set_title('不同会员等级的月度消费金额（按商品类别堆叠）', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(monthly_by_level.index, rotation=45)
    
    legend_elements = [plt.Rectangle((0,0),1,1, facecolor=colors[i], label=cat) for i, cat in enumerate(['生鲜', '食品', '日用品', '家电', '服装'])]
    ax.legend(handles=legend_elements, loc='upper left', title='商品类别')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/stacked_bar_monthly_level.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("已保存: stacked_bar_monthly_level.png")
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    box_data = [df[df['会员等级'] == level]['消费金额'].values for level in level_order]
    
    bp = ax.boxplot(box_data, tick_labels=level_order, patch_artist=True)
    
    box_colors = ['#3498db', '#95a5a6', '#f1c40f', '#9b59b6']
    for patch, color in zip(bp['boxes'], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax.set_xlabel('会员等级', fontsize=12)
    ax.set_ylabel('客单价（元）', fontsize=12)
    ax.set_title('不同会员等级的客单价分布', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    for i, level in enumerate(level_order):
        median = np.median(box_data[i])
        ax.text(i + 1, median, f'{median:.0f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/boxplot_customer_price.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("已保存: boxplot_customer_price.png")
    
    fig, ax = plt.subplots(figsize=(10, 10))
    
    category_stats = stats['商品类别统计']
    sizes = category_stats['销售额'].values
    labels = [f"{cat}\n{pct:.1f}%" for cat, pct in zip(category_stats['商品类别'], category_stats['销售额占比'])]
    
    explode = [0.05, 0.02, 0.02, 0.02, 0.02]
    
    wedges, texts, autotexts = ax.pie(sizes, labels=labels, colors=colors, explode=explode,
                                       autopct='', startangle=90, shadow=True)
    
    for text in texts:
        text.set_fontsize(11)
    
    ax.set_title('商品类别销售额占比', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/pie_category_sales.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("已保存: pie_category_sales.png")
    
    fig, ax = plt.subplots(figsize=(10, 7))
    
    coupon_stats = stats['优惠券统计']
    x = np.arange(len(coupon_stats))
    width = 0.5
    
    bars = ax.bar(x, coupon_stats['平均客单价'], width, color=['#e74c3c', '#2ecc71'], alpha=0.8)
    
    ax.set_xlabel('优惠券使用情况', fontsize=12)
    ax.set_ylabel('平均客单价（元）', fontsize=12)
    ax.set_title('是否使用优惠券的平均客单价对比', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(coupon_stats['是否使用优惠券'])
    ax.grid(axis='y', alpha=0.3)
    
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}元',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/grouped_bar_coupon.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("已保存: grouped_bar_coupon.png")


def print_statistics_report(stats):
    """
    打印统计分析报告
    
    参数:
        stats: 统计结果字典
    """
    print("\n" + "="*60)
    print("连锁超市会员消费数据分析报告")
    print("="*60)
    
    print("\n【一、会员等级分析】")
    print("-"*60)
    level_stats = stats['会员等级统计']
    print(level_stats.to_string(index=False))
    print(f"\n整体复购率: {stats['整体复购率']:.2f}%")
    print(f"近3个月复购率: {stats['近3月复购率']:.2f}%")
    print("\n各会员等级近3个月复购率:")
    for level, rate in stats['各等级复购率'].items():
        print(f"  {level}: {rate:.2f}%")
    
    print("\n【二、商品类别分析】")
    print("-"*60)
    category_stats = stats['商品类别统计']
    print(category_stats.to_string(index=False))
    
    print("\n【三、优惠券使用分析】")
    print("-"*60)
    coupon_stats = stats['优惠券统计']
    print(coupon_stats.to_string(index=False))
    
    print("\n【四、月度消费趋势】")
    print("-"*60)
    monthly_stats = stats['月度统计']
    print(monthly_stats.to_string(index=False))


def main():
    """
    主函数：执行完整的数据分析流程
    """
    print("="*60)
    print("开始执行超市会员消费数据分析")
    print("="*60)
    
    print("\n[步骤1] 生成模拟数据...")
    df_raw = generate_member_data(num_records=120000, num_members=8000)
    print(f"生成原始数据: {len(df_raw)} 条")
    
    print("\n[步骤2] 添加噪声数据（模拟真实数据质量问题）...")
    df_noisy = add_noise_data(df_raw, noise_ratio=0.02)
    print(f"添加噪声后数据: {len(df_noisy)} 条")
    
    print("\n[步骤3] 数据清洗...")
    df_clean = clean_data(df_noisy)
    
    print("\n[步骤4] 统计分析...")
    stats = calculate_statistics(df_clean)
    
    print_statistics_report(stats)
    
    print("\n[步骤5] 生成可视化图表...")
    create_visualizations(df_clean, stats)
    
    print("\n[步骤6] 保存清洗后的数据...")
    df_clean.to_csv('cleaned_member_data.csv', index=False, encoding='utf-8-sig')
    print("已保存: cleaned_member_data.csv")
    
    print("\n" + "="*60)
    print("分析完成！")
    print("="*60)
    print("\n生成的文件:")
    print("  1. stacked_bar_monthly_level.png - 堆叠柱状图")
    print("  2. boxplot_customer_price.png - 箱线图")
    print("  3. pie_category_sales.png - 饼图")
    print("  4. grouped_bar_coupon.png - 分组柱状图")
    print("  5. cleaned_member_data.csv - 清洗后的数据")


if __name__ == '__main__':
    main()
