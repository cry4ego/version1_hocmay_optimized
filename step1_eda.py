# ============================================================
#  BƯỚC 1: KHÁM PHÁ DỮ LIỆU (EDA)
#  Dataset: UIT-VSFC - Vietnamese Students Feedback
# ============================================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset

# Tạo thư mục lưu biểu đồ nếu chưa có
os.makedirs("outputs/figures", exist_ok=True)

# ── 1. LOAD DỮ LIỆU ──────────────────────────────────────────
print("=" * 55)
print("  ĐANG TẢI DỮ LIỆU TỪ HUGGINGFACE...")
print("=" * 55)

dataset = load_dataset("uitnlp/vietnamese_students_feedback")

df_train = pd.DataFrame(dataset['train'])
df_val   = pd.DataFrame(dataset['validation'])
df_test  = pd.DataFrame(dataset['test'])

# ── 2. CẤU TRÚC DỮ LIỆU ──────────────────────────────────────
print("\n📦 KÍCH THƯỚC CÁC TẬP:")
print(f"  Train      : {len(df_train):,} mẫu")
print(f"  Validation : {len(df_val):,} mẫu")
print(f"  Test       : {len(df_test):,} mẫu")
print(f"  Tổng cộng  : {len(df_train)+len(df_val)+len(df_test):,} mẫu")

print("\n📋 KIỂU DỮ LIỆU:")
print(df_train.dtypes)

print("\n👀 5 DÒNG ĐẦU:")
print(df_train.head())

# ── 3. MAPPING NHÃN ──────────────────────────────────────────
sentiment_map = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}
topic_map     = {0: 'Lecturer', 1: 'Training Program',
                 2: 'Facility', 3: 'Others'}

df_train['sentiment_label'] = df_train['sentiment'].map(sentiment_map)
df_train['topic_label']     = df_train['topic'].map(topic_map)

# ── 4. PHÂN PHỐI NHÃN SENTIMENT ──────────────────────────────
print("\n📊 PHÂN PHỐI SENTIMENT (Train):")
counts = df_train['sentiment_label'].value_counts()
pct    = (counts / len(df_train) * 100).round(2)
summary = pd.DataFrame({'Số lượng': counts, 'Tỉ lệ (%)': pct})
print(summary)

# ── 5. KIỂM TRA DỮ LIỆU BẨN ─────────────────────────────────
print("\n🔍 KIỂM TRA DỮ LIỆU BẨN:")
print(f"  Giá trị null     : {df_train.isnull().sum().sum()}")
print(f"  Câu trùng lặp    : {df_train['sentence'].duplicated().sum()}")
print(f"  Câu rỗng         : {(df_train['sentence'].str.strip() == '').sum()}")

df_train['word_count'] = df_train['sentence'].apply(lambda x: len(x.split()))
print(f"  Câu < 2 từ       : {(df_train['word_count'] < 2).sum()}")

# ── 6. THỐNG KÊ ĐỘ DÀI VĂN BẢN ──────────────────────────────
print("\n📏 THỐNG KÊ ĐỘ DÀI CÂU (số từ):")
print(df_train.groupby('sentiment_label')['word_count']
      .describe()[['mean','min','50%','max']].round(2))

# ── 7. VÍ DỤ CÂU TỪNG NHÃN ───────────────────────────────────
print("\n💬 MẪU CÂU THEO TỪNG NHÃN:")
for label in ['Negative', 'Neutral', 'Positive']:
    print(f"\n  [{label}]")
    samples = df_train[df_train['sentiment_label'] == label] \
              ['sentence'].sample(3, random_state=42)
    for s in samples:
        print(f"    • {s}")

# ── 8. VẼ BIỂU ĐỒ ────────────────────────────────────────────
print("\n🎨 ĐANG VẼ BIỂU ĐỒ...")
color_map = {'Negative': '#e74c3c', 'Neutral': '#f39c12', 'Positive': '#2ecc71'}
colors    = [color_map[l] for l in counts.index]

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('EDA - UIT-VSFC Sentiment Dataset', fontsize=15, fontweight='bold')

# Biểu đồ 1: Cột phân phối nhãn
axes[0].bar(counts.index, counts.values, color=colors, edgecolor='black', width=0.5)
axes[0].set_title('Phân phối nhãn Sentiment')
axes[0].set_xlabel('Nhãn')
axes[0].set_ylabel('Số lượng mẫu')
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 30, str(v), ha='center', fontweight='bold')

# Biểu đồ 2: Tròn tỉ lệ %
axes[1].pie(counts.values, labels=counts.index, colors=colors,
            autopct='%1.1f%%', startangle=90, textprops={'fontsize': 11})
axes[1].set_title('Tỉ lệ % các nhãn')

# Biểu đồ 3: Phân phối độ dài câu
for label, color in color_map.items():
    subset = df_train[df_train['sentiment_label'] == label]['word_count']
    axes[2].hist(subset, bins=30, alpha=0.6, color=color, label=label)
axes[2].set_title('Độ dài câu theo nhãn (số từ)')
axes[2].set_xlabel('Số từ')
axes[2].set_ylabel('Số lượng')
axes[2].legend()

plt.tight_layout()
save_path = "outputs/figures/step1_eda.png"
plt.savefig(save_path, dpi=150, bbox_inches='tight')
print(f"  ✅ Đã lưu biểu đồ: {save_path}")
plt.show()

print("\n✅ HOÀN THÀNH BƯỚC 1 - EDA!")
print("=" * 55)
