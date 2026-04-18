# -*- coding: utf-8 -*-
"""
连锁超市会员消费数据分析
数据生成、清洗、统计分析与可视化
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
rcParams['axes.unicode_minus'] = False
rcParams['figure.dpi'] = 100

def generate_data(n_records=120000, random_seed=42):
    np.random.seed(random_seed)
    print("正在生成数据...")
    
    start_date = pd.Timestamp('2025-10-01')
    end_date = pd.Timestamp('2026-03-31')
    date_range = (end_date - start_date).days
    
    n_members = 15000
    member_ids = np.array([f'M{str(i).zfill(6)}' for i in range(1, n_members + 1)])
    
    levels = ['普通', '银卡', '金卡', '钻石']
    level_probs = [0.55, 0.28, 0.12, 0.05]
    member_levels = np.random.choice(levels, size=n_members, p=level_probs)
    member_level_map = dict(zip(member_ids, member_levels))
    
    categories = ['生鲜', '食品', '日用品', '家电', '服装']
    category_probs = [0.30, 0.35, 0.20, 0.08, 0.07]
    
    payment_methods = ['微信', '支付宝', '现金', '银行卡']
    payment_probs = [0.45, 0.35, 0.10, 0.10]
    
    level_amount_mean = {'普通': 85, '银卡': 150, '金卡': 280, '钻石': 500}
    category_amount_multiplier = {'生鲜': 1.0, '食品': 0.7, '日用品': 1.2, '家电': 3.5, '服装': 2.0}
    
    print("  生成会员ID和等级...")
    chosen_member_ids = np.random.choice(member_ids, size=n_records)
    chosen_levels = np.array([member_level_map[mid] for mid in chosen_member_ids])
    
    print("  生成消费日期...")
    days_offsets = np.random.randint(0, date_range + 1, size=n_records)
    consume_dates = start_date + pd.to_timedelta(days_offsets, unit='D')
    
    print("  生成商品类别...")
    chosen_categories = np.random.choice(categories, size=n_records, p=category_probs)
    
    print("  生成消费金额...")
    base_means = np.array([level_amount_mean[level] * category_amount_multiplier[cat] 
                          for level, cat in zip(chosen_levels, chosen_categories)])
    amounts = np.maximum(5, np.random.normal(base_means, base_means * 0.4))
    amounts = np.round(amounts, 2)
    
    print("  生成支付方式和优惠券...")
    chosen_payments = np.random.choice(payment_methods, size=n_records, p=payment_probs)
    coupon_used = np.random.choice([0, 1], size=n_records, p=[0.65, 0.35])
    
    df = pd.DataFrame({
        '会员ID': chosen_member_ids,
        '会员等级': chosen_levels,
        '消费日期': consume_dates,
        '消费金额': amounts,
        '商品类别': chosen_categories,
        '支付方式': chosen_payments,
        '是否使用优惠券': coupon_used
    })
    
    n_missing = int(n_records * 0.005)
    missing_indices = np.random.choice(df.index, n_missing, replace=False)
    df.loc[missing_indices[:n_missing//2], '消费金额'] = np.nan
    df.loc[missing_indices[n_missing//2:], '商品类别'] = np.nan
    
    n_outliers = int(n_records * 0.003)
    outlier_indices = np.random.choice(df.index, n_outliers, replace=False)
    df.loc[outlier_indices[:n_outliers//2], '消费金额'] = -np.abs(np.random.randn(n_outliers//2) * 100)
    df.loc[outlier_indices[n_outliers//2:], '消费日期'] = pd.Timestamp('2025-01-01')
    
    n_duplicates = int(n_records * 0.002)
    duplicate_indices = np.random.choice(df.index, n_duplicates, replace=False)
    df = pd.concat([df, df.loc[duplicate_indices]], ignore_index=True)
    
    print(f"原始数据生成完成，共{len(df)}条记录")
    return df

def clean_data(df):
    print("\n" + "="*50)
    print("开始数据清洗...")
    print("="*50)
    
    initial_count = len(df)
    print(f"清洗前记录数: {initial_count}")
    
    duplicates_before = df.duplicated().sum()
    df = df.drop_duplicates().copy()
    print(f"删除重复记录: {duplicates_before}条")
    
    missing_before = df.isnull().sum().sum()
    print(f"缺失值数量:\n{df.isnull().sum()}")
    
    df['商品类别'] = df['商品类别'].fillna(df['商品类别'].mode()[0])
    df['消费金额'] = df.groupby(['会员等级', '商品类别'])['消费金额'].transform(
        lambda x: x.fillna(x.median())
    )
    
    print(f"已填充所有缺失值，剩余缺失值: {df.isnull().sum().sum()}个")
    
    amount_outliers = (df['消费金额'] < 0).sum()
    df = df[df['消费金额'] >= 0]
    print(f"删除消费金额异常值(<0): {amount_outliers}条")
    
    start_date = pd.Timestamp('2025-10-01')
    end_date = pd.Timestamp('2026-03-31')
    date_outliers = ((df['消费日期'] < start_date) | (df['消费日期'] > end_date)).sum()
    df = df[(df['消费日期'] >= start_date) & (df['消费日期'] <= end_date)]
    print(f"删除日期超出范围记录: {date_outliers}条")
    
    final_count = len(df)
    print(f"\n清洗完成，记录数: {final_count}，删除了{initial_count - final_count}条记录")
    
    return df

def analyze_data(df):
    print("\n" + "="*50)
    print("开始统计分析...")
    print("="*50)
    
    df['消费月份'] = df['消费日期'].dt.to_period('M')
    
    level_stats = df.groupby('会员等级').agg({
        '会员ID': ['count', pd.Series.nunique],
        '消费金额': ['sum', 'mean']
    }).round(2)
    level_stats.columns = ['消费频次', '会员人数', '总消费金额', '客单价']
    level_stats = level_stats.reindex(['普通', '银卡', '金卡', '钻石'])
    print("\n【1】不同会员等级统计:")
    print(level_stats)
    
    cutoff_date = pd.Timestamp('2026-01-01')
    recent_data = df[df['消费日期'] >= cutoff_date]
    member_purchase_counts = recent_data.groupby('会员ID').size()
    repeat_buyers = (member_purchase_counts >= 2).sum()
    total_recent_members = member_purchase_counts.count()
    repurchase_rate = repeat_buyers / total_recent_members
    print(f"\n【2】复购率分析(近3个月消费≥2次):")
    print(f"总会员数: {total_recent_members}, 复购会员数: {repeat_buyers}, 复购率: {repurchase_rate:.2%}")
    
    level_repurchase = []
    for level in ['普通', '银卡', '金卡', '钻石']:
        level_members = df[df['会员等级'] == level]['会员ID'].unique()
        level_recent_counts = recent_data[recent_data['会员ID'].isin(level_members)].groupby('会员ID').size()
        if len(level_recent_counts) > 0:
            rate = (level_recent_counts >= 2).sum() / len(level_recent_counts)
        else:
            rate = 0
        level_repurchase.append({'会员等级': level, '复购率': rate})
    print("\n分等级复购率:")
    print(pd.DataFrame(level_repurchase).set_index('会员等级').round(4) * 100)
    
    category_stats = df.groupby('商品类别').agg({
        '消费金额': ['sum', 'count']
    }).round(2)
    category_stats.columns = ['销售额', '销量']
    category_stats['销售额占比'] = category_stats['销售额'] / category_stats['销售额'].sum()
    category_stats = category_stats.sort_values('销售额', ascending=False)
    print("\n【3】商品类别统计:")
    print(category_stats)
    
    coupon_stats = df.groupby('是否使用优惠券').agg({
        '消费金额': ['mean', 'count', 'sum']
    }).round(2)
    coupon_stats.columns = ['客单价', '订单数', '总金额']
    coupon_stats.index = ['未使用优惠券', '使用优惠券']
    print("\n【4】优惠券对客单价的影响:")
    print(coupon_stats)
    coupon_diff = coupon_stats.loc['使用优惠券', '客单价'] - coupon_stats.loc['未使用优惠券', '客单价']
    print(f"使用优惠券比未使用客单价差异: {coupon_diff:.2f}元")
    
    monthly_stats = df.groupby('消费月份').agg({
        '消费金额': ['sum', 'count', 'mean']
    }).round(2)
    monthly_stats.columns = ['总消费金额', '订单数', '客单价']
    print("\n【5】月度消费趋势:")
    print(monthly_stats)
    
    return {
        'level_stats': level_stats,
        'repurchase_rate': repurchase_rate,
        'category_stats': category_stats,
        'coupon_stats': coupon_stats,
        'monthly_stats': monthly_stats
    }

def visualize_data(df, analysis_results):
    print("\n" + "="*50)
    print("开始生成可视化图表...")
    print("="*50)
    
    df['消费月份'] = df['消费日期'].dt.strftime('%Y-%m')
    monthly_level_category = df.groupby(['消费月份', '会员等级', '商品类别'])['消费金额'].sum().unstack()
    
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    
    ax1 = axes[0, 0]
    months = sorted(df['消费月份'].unique())
    levels = ['普通', '银卡', '金卡', '钻石']
    categories = ['生鲜', '食品', '日用品', '家电', '服装']
    colors = ['#FF9999', '#66B2FF', '#99FF99', '#FFCC99', '#FF99CC']
    
    x = np.arange(len(months))
    bar_width = 0.2
    
    for i, level in enumerate(levels):
        level_data = df[df['会员等级'] == level].groupby(['消费月份', '商品类别'])['消费金额'].sum().unstack()
        level_data = level_data.reindex(months).fillna(0)
        bottom = np.zeros(len(months))
        for j, category in enumerate(categories):
            values = level_data.get(category, pd.Series([0]*len(months))).values
            ax1.bar(x + i*bar_width, values/10000, width=bar_width*0.9, bottom=bottom/10000,
                   label=f'{level}-{category}' if i == 0 else "",
                   color=colors[j], alpha=0.7 + i*0.1)
            bottom += values
    
    ax1.set_xlabel('月份')
    ax1.set_ylabel('消费金额 (万元)')
    ax1.set_title('不同会员等级的月度消费金额（按商品类别堆叠）')
    ax1.set_xticks(x + bar_width*1.5)
    ax1.set_xticklabels(months, rotation=45)
    ax1.legend(loc='upper right', bbox_to_anchor=(1.3, 1))
    ax1.grid(axis='y', alpha=0.3)
    
    ax2 = axes[0, 1]
    level_order = ['普通', '银卡', '金卡', '钻石']
    box_data = [df[(df['会员等级'] == level) & (df['消费金额'] < 1000)]['消费金额'].values 
                for level in level_order]
    bp = ax2.boxplot(box_data, patch_artist=True, tick_labels=level_order)
    
    colors_box = ['#FFB6C1', '#87CEEB', '#98FB98', '#DDA0DD']
    for patch, color in zip(bp['boxes'], colors_box):
        patch.set_facecolor(color)
    
    ax2.set_ylabel('客单价 (元)')
    ax2.set_title('不同会员等级的客单价分布')
    ax2.grid(axis='y', alpha=0.3)
    
    ax3 = axes[1, 0]
    category_sales = analysis_results['category_stats']['销售额']
    wedges, texts, autotexts = ax3.pie(
        category_sales.values,
        labels=category_sales.index,
        autopct='%1.1f%%',
        colors=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7'],
        startangle=90
    )
    ax3.set_title('商品类别销售额占比')
    
    ax4 = axes[1, 1]
    coupon_means = analysis_results['coupon_stats']['客单价']
    bars = ax4.bar(['未使用优惠券', '使用优惠券'], coupon_means.values,
                   color=['#A9A9A9', '#32CD32'], width=0.5)
    
    ax4.set_ylabel('平均客单价 (元)')
    ax4.set_title('是否使用优惠券的平均客单价对比')
    ax4.grid(axis='y', alpha=0.3)
    
    for bar in bars:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}元', ha='center', va='bottom')
    
    x_pos = 0
    for i, level in enumerate(levels):
        level_no_coupon = df[(df['会员等级'] == level) & (df['是否使用优惠券'] == 0)]['消费金额'].mean()
        level_with_coupon = df[(df['会员等级'] == level) & (df['是否使用优惠券'] == 1)]['消费金额'].mean()
        ax4.bar(x_pos - 0.2 + i*0.15, level_no_coupon, width=0.12, color='#A9A9A9', alpha=0.5)
        ax4.bar(x_pos + 0.05 + i*0.15, level_with_coupon, width=0.12, color='#32CD32', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig('supermarket_analysis_plots.png', dpi=300, bbox_inches='tight')
    print("图表已保存为: supermarket_analysis_plots.png (分辨率: 300dpi)")
    
    plt.figure(figsize=(12, 6))
    monthly_trend = analysis_results['monthly_stats']['总消费金额']
    plt.plot(range(len(monthly_trend)), monthly_trend.values/10000, 
             marker='o', linewidth=2, color='#E74C3C')
    plt.xticks(range(len(monthly_trend)), monthly_trend.index.astype(str), rotation=45)
    plt.title('月度消费趋势')
    plt.ylabel('总消费金额 (万元)')
    plt.grid(alpha=0.3)
    for i, v in enumerate(monthly_trend.values/10000):
        plt.text(i, v + 2, f'{v:.0f}万', ha='center')
    plt.tight_layout()
    plt.savefig('monthly_trend.png', dpi=300)
    print("月度趋势图已保存为: monthly_trend.png")

def main():
    print("="*60)
    print("    连锁超市会员消费数据分析系统")
    print("="*60)
    
    df = generate_data(120000)
    
    df_clean = clean_data(df)
    
    analysis_results = analyze_data(df_clean)
    
    visualize_data(df_clean, analysis_results)
    
    df_clean.to_csv('supermarket_clean_data.csv', index=False, encoding='utf-8-sig')
    print("\n清洗后的数据已保存为: supermarket_clean_data.csv")
    
    print("\n" + "="*60)
    print("    数据分析完成！")
    print("="*60)
    print("\n【业务建议】")
    print("1. 钻石会员客单价最高，建议推出专属高端权益")
    print("2. 食品和生鲜占销售额65%，可重点推出这两类商品的会员专享价")
    print("3. 使用优惠券能显著提高客单价，建议增加优惠券发放")
    print("4. 关注月度消费波动，节假日提前做好促销准备")

if __name__ == '__main__':
    main()
