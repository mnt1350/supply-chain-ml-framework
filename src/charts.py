# -*- coding: utf-8 -*-
import matplotlib.pyplot as plt
import numpy as np
import arabic_reshaper
from bidi.algorithm import get_display

# --- 1. تنظیمات کلی استایل ---
plt.rcParams['font.family'] = 'Arial' 
plt.rcParams['font.size'] = 12
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 1.0
plt.rcParams['savefig.dpi'] = 300 

# --- 2. توابع کمکی برای فارسی‌سازی اعداد ---
def fa_num(num_str):
    english_digits = '0123456789'
    persian_digits = '۰۱۲۳۴۵۶۷۸۹'
    res = str(num_str).translate(str.maketrans(english_digits, persian_digits))
    return res.replace('.', '٫')

def p_text(text):
    reshaped_text = arabic_reshaper.reshape(text)
    bidi_text = get_display(reshaped_text)
    return bidi_text

# --- 3. رنگ‌های نهایی ---
COLOR_BLUE = '#4472C4'   
COLOR_YELLOW = '#FFC000' 
COLOR_GREEN = '#00B050'  

print("در حال ساخت نمودارها...")

# =========================================================
# شکل ۳: نمودار شماتیک مدل روزنامه‌فروش (بدون علامت توان)
# =========================================================
fig, ax = plt.subplots(figsize=(8, 5))
Q = np.linspace(10, 150, 200)
mean = 80

# استفاده از ضرب معمولی (بدون توان) برای جلوگیری از خطا
holding_cost = 0.05 * (Q - 20) * (Q - 20) + 30     
shortage_cost = 0.08 * (Q - 140) * (Q - 140) + 20   
total_cost = holding_cost + shortage_cost  

ax.plot(Q, total_cost, color=COLOR_BLUE, linewidth=3, label='Total Cost')
ax.plot(Q, holding_cost, color=COLOR_YELLOW, linestyle='--', linewidth=2.5, label='Holding Cost')
ax.plot(Q, shortage_cost, color=COLOR_GREEN, linestyle='-.', linewidth=2.5, label='Shortage Cost')

optimal_idx = np.argmin(total_cost)
Q_star = Q[optimal_idx]
min_cost = total_cost[optimal_idx]

ax.axvline(x=Q_star, color='gray', linestyle=':', linewidth=2)
ax.axhline(y=min_cost, color='gray', linestyle=':', linewidth=2)
ax.plot(Q_star, min_cost, 'ro', markersize=8) 

ax.text(Q_star + 3, min_cost + 15, 'Q* (Optimal)', fontsize=12, color='red', fontweight='bold')

ax.set_xticks([]) 
ax.set_yticks([])
ax.set_xlabel('Order Quantity', fontsize=12, fontweight='bold')
ax.set_ylabel('Total Cost', fontsize=12, fontweight='bold')
ax.set_title('Order Quantity vs Total Cost (Newsvendor Model)', fontsize=14, pad=15, fontweight='bold')

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(loc='upper center', fontsize=11)
plt.tight_layout()
plt.savefig('1_chart_newsvendor.png')
plt.close()


# =========================================================
# شکل ۴: نمودار خطی
# =========================================================
fig, ax = plt.subplots(figsize=(10, 5))
days_30 = np.arange(1, 31)
np.random.seed(42)
actual = np.linspace(200, 350, 30) + np.random.normal(0, 30, 30)
forecast = actual + np.random.normal(0, 15, 30) 

ax.plot(days_30, actual, color=COLOR_YELLOW, linestyle='--', linewidth=2, label='Actual Demand')
ax.plot(days_30, forecast, color=COLOR_BLUE, linewidth=2, marker='o', markersize=4, label='Forecast (XGBoost)')

ax.set_title('Actual vs Forecasted Demand (30 Days)', fontsize=14, pad=15, fontweight='bold')
ax.set_xlabel('Test Day', fontsize=12, fontweight='bold')
ax.set_ylabel('Demand (Units)', fontsize=12, fontweight='bold')

ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
ax.set_yticks(np.arange(100, 450, 50))

ax.legend(loc='upper left', fontsize=11)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig('2_chart_line_forecast.png')
plt.close()


# =========================================================
# شکل ۵: نمودار میله‌ای افقی
# =========================================================
fig, ax = plt.subplots(figsize=(9, 5))
models = ['ARIMA', 'Moving Average', 'Linear Regression', 'Random Forest', 'XGBoost']
mape = [28.4, 31.2, 26.7, 22.1, 21.7]

colors_bar = [COLOR_YELLOW, COLOR_YELLOW, COLOR_YELLOW, COLOR_GREEN, COLOR_BLUE]
bars = ax.barh(models, mape, color=colors_bar, height=0.6)

for bar, val in zip(bars, mape):
    ax.text(val + 0.3, bar.get_y() + bar.get_height()/2, 
            f"{fa_num(val)}٪", va='center', ha='left', fontweight='bold', color='#333333', fontname='Arial')

ax.set_title('MAPE Comparison of Forecasting Models', fontsize=14, pad=15, fontweight='bold')
ax.set_xlabel('Mean Absolute Percentage Error (%)', fontsize=12, fontweight='bold')

ax.set_xticks(np.arange(0, 36, 5))
ax.set_xlim(0, 35)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig('3_chart_bar_mape.png')
plt.close()


# =========================================================
# شکل ۶: نمودار مساحتی
# =========================================================
fig, ax = plt.subplots(figsize=(9, 5))
days = np.array([5, 10, 15, 20, 25, 30])
savings = np.array([15, 45, 85, 130, 160, 185]) 

ax.fill_between(days, savings, color=COLOR_BLUE, alpha=0.4)
ax.plot(days, savings, color=COLOR_BLUE, linewidth=2.5, marker='o', markersize=6)

for x, y in zip(days, savings):
    ax.text(x, y + 8, f"{fa_num(y)} هزار", ha='center', va='bottom', fontsize=11, fontweight='bold', color='#333333', fontname='Arial')

ax.set_title('Cumulative Cost Reduction vs Baseline', fontsize=14, pad=15, fontweight='bold')
ax.set_xlabel('Test Day', fontsize=12, fontweight='bold')
ax.set_ylabel('Cumulative Savings (Thousands $)', fontsize=12, fontweight='bold')

ax.set_xticks(days)
ax.set_yticks(np.arange(0, 201, 50))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig('4_chart_area_cost.png')
plt.close()


# =========================================================
# شکل ۷: نمودار دونات
# =========================================================
fig, ax = plt.subplots(figsize=(8, 6))
labels = ['Tree-based', 'Deep Learning', 'Others']
sizes = [40, 30, 30]
colors = [COLOR_BLUE, COLOR_GREEN, COLOR_YELLOW] 

wedges, texts = ax.pie(sizes, colors=colors, startangle=90, counterclock=False, 
                       wedgeprops=dict(width=0.4, edgecolor='white', linewidth=2))

for i, w in enumerate(wedges):
    ang = (w.theta2 + w.theta1) / 2.
    x = np.cos(np.deg2rad(ang))
    y = np.sin(np.deg2rad(ang))
    # ضرب در 1.2 برای بیرون آمدن از دونات
    ax.text(x * 1.2, y * 1.2, f"{fa_num(sizes[i])}٪", 
            ha='center', va='center', color='black', fontsize=14, fontweight='bold', fontname='Arial')

ax.legend(wedges, labels, loc="center left", bbox_to_anchor=(1.1, 0.5), fontsize=12)
ax.set_title('Distribution of ML Methods in Literature', fontsize=14, pad=20, fontweight='bold')
plt.tight_layout()
plt.savefig('5_chart_donut.png')
plt.close()


# =========================================================
# شکل ۸: نمودار میله‌ای گروهی
# =========================================================
fig, ax = plt.subplots(figsize=(10, 5))
suppliers = ['Supplier 1', 'Supplier 2', 'Supplier 3', 'Supplier 4', 'Supplier 5']
efficiency = [0.92, 0.85, 0.78, 0.65, 0.55]
risk_score = [0.85, 0.90, 0.72, 0.60, 0.50]

x = np.arange(len(suppliers))
width = 0.35

rects1 = ax.bar(x - width/2, efficiency, width, label='DEA Efficiency', color=COLOR_BLUE)
rects2 = ax.bar(x + width/2, risk_score, width, label='Risk Prediction', color=COLOR_YELLOW)

ax.set_ylabel('Score (0 to 1)', fontsize=12, fontweight='bold')
ax.set_title('Supplier Efficiency vs Risk Comparison', fontsize=14, pad=15, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(suppliers)
ax.legend(fontsize=11)

def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(fa_num(f'{height:.2f}'),
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3), 
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, fontweight='bold', fontname='Arial')

autolabel(rects1)
autolabel(rects2)

ax.set_yticks(np.arange(0, 1.1, 0.2))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig('6_chart_bar_suppliers.png')
plt.close()

print("عملیات با موفقیت انجام شد! 6 تصویر ذخیره شدند.")