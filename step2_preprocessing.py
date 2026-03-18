# ============================================================
#  BƯỚC 2: TIỀN XỬ LÝ VĂN BẢN
#  Dataset: UIT-VSFC - Vietnamese Students Feedback
# ============================================================

import os
import re
import pandas as pd
import matplotlib.pyplot as plt
from datasets import load_dataset

os.makedirs("outputs/figures", exist_ok=True)
os.makedirs("outputs/data", exist_ok=True)

# ── 1. LOAD DỮ LIỆU ──────────────────────────────────────────
print("=" * 55)
print("  ĐANG TẢI DỮ LIỆU...")
print("=" * 55)

dataset = load_dataset("uitnlp/vietnamese_students_feedback")

df_train = pd.DataFrame(dataset['train'])
df_val   = pd.DataFrame(dataset['validation'])
df_test  = pd.DataFrame(dataset['test'])

sentiment_map = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}
for df in [df_train, df_val, df_test]:
    df['sentiment_label'] = df['sentiment'].map(sentiment_map)

print(f"Train: {len(df_train)} | Val: {len(df_val)} | Test: {len(df_test)}")

# ── 2. STOPWORDS TIẾNG VIỆT ───────────────────────────────────
# LƯU Ý: Chỉ giữ các từ THỰC SỰ không mang nghĩa cảm xúc.
# Các từ bị xóa khỏi danh sách:
#   "không"  → từ phủ định quan trọng (đảo nghĩa câu nếu xóa)
#   "rất"    → từ tăng cường cảm xúc ("rất hay" ≠ "hay")
#   "hay"    → mang nghĩa tích cực/trung lập tùy ngữ cảnh
#   "thầy", "cô", "môn", "học", "sinh", "viên", "lớp", "bài"
#              → chủ thể đặc thù của dataset phản hồi sinh viên
STOPWORDS_VI = set([
    "và", "của", "là", "thì", "mà", "nhưng", "rằng", "với",
    "các", "những", "một", "này", "đó", "để", "trong", "có",
    "được", "cho", "về", "như", "đã", "sẽ", "đang",
    "bị", "tại", "từ", "theo", "hoặc", "nếu", "vì",
    "khi", "còn", "cũng", "vẫn", "hơn",
    "đây", "họ", "chúng", "tôi", "em", "anh", "chị",
    "giờ", "buổi", "tiết", "năm", "kỳ",
    "nên", "lại", "ra", "vào", "lên", "xuống", "đi", "đến",
    "qua", "lúc", "sau", "trước", "nữa", "thôi", "mình",
    "mọi", "ai", "gì", "sao", "thế", "vậy", "ạ", "ơi"
])

# ── 3. HÀM TIỀN XỬ LÝ ───────────────────────────────────────
def clean_basic(text: str) -> str:
    """
    Làm sạch cơ bản dùng cho Sentence Embeddings:
    - Lowercase
    - Xóa ký tự đặc biệt, số, dấu câu
    - Xóa khoảng trắng thừa
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'\d+', ' ', text)
    text = re.sub(r'[^\w\sàáảãạăắằẳẵặâấầẩẫậđèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵ]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def clean_with_stopwords(text: str) -> str:
    """
    Làm sạch đầy đủ dùng cho BoW và TF-IDF:
    - Áp dụng clean_basic trước
    - Xóa thêm stopwords tiếng Việt
    """
    text = clean_basic(text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS_VI and len(t) > 1]
    return ' '.join(tokens)

# ── 4. XÓA DUPLICATE ─────────────────────────────────────────
print("\n🗑️  XÓA CÂU TRÙNG LẶP:")
for name, df in [("Train", df_train), ("Val", df_val), ("Test", df_test)]:
    before = len(df)
    df.drop_duplicates(subset='sentence', keep='first', inplace=True)
    df.reset_index(drop=True, inplace=True)
    after = len(df)
    print(f"  {name}: {before} → {after} mẫu (xóa {before - after} dòng)")

# ── 5. ÁP DỤNG TIỀN XỬ LÝ ───────────────────────────────────
print("\n⚙️  ĐANG TIỀN XỬ LÝ...")

for df in [df_train, df_val, df_test]:
    df['sentence_raw']   = df['sentence'].apply(clean_basic)
    df['sentence_clean'] = df['sentence'].apply(clean_with_stopwords)

print("  ✅ Hoàn thành!")

# ── 6. XỬ LÝ 16 CÂU RỖNG SAU STOPWORDS ──────────────────────
# FIX: Câu nào bị rỗng sau khi xóa stopwords → dùng sentence_raw thay thế
for df in [df_train, df_val, df_test]:
    mask = df['sentence_clean'].str.strip() == ''
    df.loc[mask, 'sentence_clean'] = df.loc[mask, 'sentence_raw']

print("\n🔧 XỬ LÝ CÂU RỖNG SAU STOPWORDS:")
empty_after_fix = (df_train['sentence_clean'].str.strip() == '').sum()
print(f"  Số câu rỗng còn lại sau fix: {empty_after_fix} ✅")

# ── 7. KIỂM TRA KẾT QUẢ ──────────────────────────────────────
print("\n🔍 SO SÁNH TRƯỚC / SAU TIỀN XỬ LÝ:")
print("-" * 80)

samples = df_train.sample(5, random_state=42)[
    ['sentence', 'sentence_raw', 'sentence_clean', 'sentiment_label']
]

for _, row in samples.iterrows():
    print(f"\n  Nhãn        : [{row['sentiment_label']}]")
    print(f"  Gốc         : {row['sentence']}")
    print(f"  sentence_raw: {row['sentence_raw']}")
    print(f"  sent_clean  : {row['sentence_clean']}")
    print("-" * 80)

# ── 8. THỐNG KÊ SAU TIỀN XỬ LÝ ──────────────────────────────
print("\n📏 THỐNG KÊ ĐỘ DÀI SAU TIỀN XỬ LÝ (Train):")
df_train['len_raw']   = df_train['sentence_raw'].apply(lambda x: len(x.split()))
df_train['len_clean'] = df_train['sentence_clean'].apply(lambda x: len(x.split()))

stats = df_train.groupby('sentiment_label')[['len_raw', 'len_clean']].mean().round(2)
stats.columns = ['Avg từ (sentence_raw)', 'Avg từ (sentence_clean)']
print(stats)

empty_raw   = (df_train['sentence_raw'].str.strip() == '').sum()
empty_clean = (df_train['sentence_clean'].str.strip() == '').sum()
print(f"\n  Câu rỗng sau clean_basic     : {empty_raw}")
print(f"  Câu rỗng sau clean_stopwords : {empty_clean}")

# ── 9. LƯU DỮ LIỆU RA FILE CSV ───────────────────────────────
print("\n💾 ĐANG LƯU DỮ LIỆU ĐÃ XỬ LÝ...")

df_train.to_csv("outputs/data/train_processed.csv", index=False, encoding='utf-8-sig')
df_val.to_csv("outputs/data/val_processed.csv",     index=False, encoding='utf-8-sig')
df_test.to_csv("outputs/data/test_processed.csv",   index=False, encoding='utf-8-sig')

print("  ✅ Đã lưu:")
print("     outputs/data/train_processed.csv")
print("     outputs/data/val_processed.csv")
print("     outputs/data/test_processed.csv")

# ── 10. VẼ BIỂU ĐỒ SO SÁNH ĐỘ DÀI ───────────────────────────
print("\n🎨 ĐANG VẼ BIỂU ĐỒ...")

color_map = {'Negative': '#e74c3c', 'Neutral': '#f39c12', 'Positive': '#2ecc71'}

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Bước 2 - So sánh độ dài câu trước/sau tiền xử lý',
             fontsize=13, fontweight='bold')

# FIX: đổi 'word_count' → 'len_raw'
for ax, col, title in zip(
    axes,
    ['len_raw', 'len_clean'],
    ['Trước tiền xử lý (sentence_raw)', 'Sau tiền xử lý (sentence_clean)']
):
    for label, color in color_map.items():
        subset = df_train[df_train['sentiment_label'] == label][col]
        ax.hist(subset, bins=30, alpha=0.6, color=color, label=label)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel('Số từ')
    ax.set_ylabel('Số lượng câu')
    ax.legend()
    ax.set_xlim(0, 80)

plt.tight_layout()
save_path = "outputs/figures/step2_preprocessing.png"
plt.savefig(save_path, dpi=150, bbox_inches='tight')
print(f"  ✅ Đã lưu biểu đồ: {save_path}")
plt.show()

print("\n✅ HOÀN THÀNH BƯỚC 2 - TIỀN XỬ LÝ!")
print("=" * 55)
print("📁 File đã lưu tại: outputs/data/")
print("   → Bước 3 sẽ đọc trực tiếp từ các file CSV này")
print("=" * 55)
