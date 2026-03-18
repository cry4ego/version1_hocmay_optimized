# ============================================================
#  BƯỚC 3: VECTOR HÓA VĂN BẢN
#  Dataset: UIT-VSFC - Vietnamese Students Feedback
#  Phương pháp: BoW | TF-IDF | Sentence Embeddings
# ============================================================

import os
import pickle
import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sentence_transformers import SentenceTransformer

os.makedirs("outputs/features", exist_ok=True)
os.makedirs("outputs/figures", exist_ok=True)

# ── 1. LOAD DỮ LIỆU ĐÃ XỬ LÝ ────────────────────────────────
print("=" * 55)
print("  BƯỚC 3: VECTOR HÓA VĂN BẢN")
print("=" * 55)

print("\n📂 ĐANG ĐỌC DỮ LIỆU ĐÃ XỬ LÝ...")
df_train = pd.read_csv("outputs/data/train_processed.csv")
df_val   = pd.read_csv("outputs/data/val_processed.csv")
df_test  = pd.read_csv("outputs/data/test_processed.csv")

# Điền giá trị rỗng phòng trường hợp
df_train['sentence_clean'] = df_train['sentence_clean'].fillna('')
df_train['sentence_raw']   = df_train['sentence_raw'].fillna('')
df_val['sentence_clean']   = df_val['sentence_clean'].fillna('')
df_val['sentence_raw']     = df_val['sentence_raw'].fillna('')
df_test['sentence_clean']  = df_test['sentence_clean'].fillna('')
df_test['sentence_raw']    = df_test['sentence_raw'].fillna('')

# Lấy nhãn
y_train = df_train['sentiment'].values
y_val   = df_val['sentiment'].values
y_test  = df_test['sentiment'].values

print(f"  Train : {len(df_train)} mẫu")
print(f"  Val   : {len(df_val)} mẫu")
print(f"  Test  : {len(df_test)} mẫu")

# ── 2. PHƯƠNG PHÁP 1: BAG-OF-WORDS ───────────────────────────
print("\n" + "=" * 55)
print("  📦 PHƯƠNG PHÁP 1: BAG-OF-WORDS (BoW)")
print("=" * 55)

bow_vectorizer = CountVectorizer(
    max_features=10000,   # Giới hạn 10,000 từ phổ biến nhất
    min_df=2,             # Bỏ từ xuất hiện < 2 lần (quá hiếm)
    max_df=0.95,          # Bỏ từ xuất hiện trong > 95% câu (quá phổ biến)
    ngram_range=(1, 2)    # Dùng unigram + bigram
)

# Fit trên train, transform cả 3 tập
X_bow_train = bow_vectorizer.fit_transform(df_train['sentence_clean'])
X_bow_val   = bow_vectorizer.transform(df_val['sentence_clean'])
X_bow_test  = bow_vectorizer.transform(df_test['sentence_clean'])

print(f"  Kích thước từ điển : {len(bow_vectorizer.vocabulary_):,} từ/cụm từ")
print(f"  Shape X_bow_train  : {X_bow_train.shape}")
print(f"  Shape X_bow_val    : {X_bow_val.shape}")
print(f"  Shape X_bow_test   : {X_bow_test.shape}")
print(f"  Mật độ vector      : {X_bow_train.nnz / (X_bow_train.shape[0] * X_bow_train.shape[1]) * 100:.3f}% (thưa)")

# Top 10 từ phổ biến nhất
vocab = bow_vectorizer.vocabulary_
top10 = sorted(vocab.items(), key=lambda x: x[1])[:10]
print(f"\n  Top 10 features đầu tiên:")
for word, idx in top10:
    print(f"    [{idx:5d}] {word}")

# Lưu
sp.save_npz("outputs/features/X_bow_train.npz", X_bow_train)
sp.save_npz("outputs/features/X_bow_val.npz",   X_bow_val)
sp.save_npz("outputs/features/X_bow_test.npz",  X_bow_test)
with open("outputs/features/bow_vectorizer.pkl", "wb") as f:
    pickle.dump(bow_vectorizer, f)
print("\n  ✅ Đã lưu BoW features + vectorizer")

# ── 3. PHƯƠNG PHÁP 2: TF-IDF ─────────────────────────────────
print("\n" + "=" * 55)
print("  📊 PHƯƠNG PHÁP 2: TF-IDF")
print("=" * 55)

tfidf_vectorizer = TfidfVectorizer(
    max_features=10000,   # Giới hạn 10,000 từ
    min_df=2,             # Bỏ từ quá hiếm
    max_df=0.95,          # Bỏ từ quá phổ biến
    ngram_range=(1, 2),   # Unigram + bigram
    sublinear_tf=True     # Dùng log(tf) thay tf → giảm ảnh hưởng từ lặp nhiều
)

X_tfidf_train = tfidf_vectorizer.fit_transform(df_train['sentence_clean'])
X_tfidf_val   = tfidf_vectorizer.transform(df_val['sentence_clean'])
X_tfidf_test  = tfidf_vectorizer.transform(df_test['sentence_clean'])

print(f"  Kích thước từ điển : {len(tfidf_vectorizer.vocabulary_):,} từ/cụm từ")
print(f"  Shape X_tfidf_train: {X_tfidf_train.shape}")
print(f"  Shape X_tfidf_val  : {X_tfidf_val.shape}")
print(f"  Shape X_tfidf_test : {X_tfidf_test.shape}")
print(f"  Mật độ vector      : {X_tfidf_train.nnz / (X_tfidf_train.shape[0] * X_tfidf_train.shape[1]) * 100:.3f}% (thưa)")

# Top 10 từ có IDF cao nhất (đặc trưng nhất)
feature_names = tfidf_vectorizer.get_feature_names_out()
idf_scores    = tfidf_vectorizer.idf_
top10_idf_idx = np.argsort(idf_scores)[-10:][::-1]
print(f"\n  Top 10 từ có IDF cao nhất (đặc trưng nhất):")
for idx in top10_idf_idx:
    print(f"    IDF={idf_scores[idx]:.3f}  →  '{feature_names[idx]}'")

# Lưu
sp.save_npz("outputs/features/X_tfidf_train.npz", X_tfidf_train)
sp.save_npz("outputs/features/X_tfidf_val.npz",   X_tfidf_val)
sp.save_npz("outputs/features/X_tfidf_test.npz",  X_tfidf_test)
with open("outputs/features/tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(tfidf_vectorizer, f)
print("\n  ✅ Đã lưu TF-IDF features + vectorizer")

# ── 4. PHƯƠNG PHÁP 3: SENTENCE EMBEDDINGS ────────────────────
print("\n" + "=" * 55)
print("  🤖 PHƯƠNG PHÁP 3: SENTENCE EMBEDDINGS")
print("  Model: keepitreal/vietnamese-sbert")
print("=" * 55)

# ── CACHE: Nếu file .npy đã tồn tại → load ngay, bỏ qua encode ──
# Lý do: Mỗi lần encode SBERT mất 10-30 phút. Nếu không thay đổi
# dữ liệu đầu vào, không cần chạy lại. Xóa file .npy nếu muốn re-encode.
EMB_TRAIN_PATH = "outputs/features/X_emb_train.npy"
EMB_VAL_PATH   = "outputs/features/X_emb_val.npy"
EMB_TEST_PATH  = "outputs/features/X_emb_test.npy"

if (os.path.exists(EMB_TRAIN_PATH) and
        os.path.exists(EMB_VAL_PATH) and
        os.path.exists(EMB_TEST_PATH)):
    print("\n  ⚡ CACHE: Phát hiện file .npy đã tồn tại → Load từ cache")
    print("  (Xóa outputs/features/X_emb_*.npy nếu muốn encode lại)\n")
    X_emb_train = np.load(EMB_TRAIN_PATH)
    X_emb_val   = np.load(EMB_VAL_PATH)
    X_emb_test  = np.load(EMB_TEST_PATH)
    print(f"  ✅ Đã load từ cache — Shape train: {X_emb_train.shape}")
else:
    print("\n  ⏳ Đang tải model (lần đầu ~500MB, có thể mất vài phút)...")
    model = SentenceTransformer('keepitreal/vietnamese-sbert')
    print("  ✅ Tải model thành công!")
    print(f"  Embedding dimension: 768 chiều")

    print("\n  ⏳ Đang encode Train set...")
    X_emb_train = model.encode(
        df_train['sentence_raw'].tolist(),
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    print("\n  ⏳ Đang encode Validation set...")
    X_emb_val = model.encode(
        df_val['sentence_raw'].tolist(),
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    print("\n  ⏳ Đang encode Test set...")
    X_emb_test = model.encode(
        df_test['sentence_raw'].tolist(),
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    # Lưu vào cache
    np.save(EMB_TRAIN_PATH, X_emb_train)
    np.save(EMB_VAL_PATH,   X_emb_val)
    np.save(EMB_TEST_PATH,  X_emb_test)
    print("\n  ✅ Đã encode và lưu cache Embedding features")

print(f"\n  Shape X_emb_train : {X_emb_train.shape}")
print(f"  Shape X_emb_val   : {X_emb_val.shape}")
print(f"  Shape X_emb_test  : {X_emb_test.shape}")
print(f"  Mật độ vector     : 100% (dày đặc - dense)")

# Kiểm tra cosine similarity 2 câu tương tự
from sklearn.metrics.pairwise import cosine_similarity
idx_pos = df_train[df_train['sentiment'] == 2].index[0]
idx_neg = df_train[df_train['sentiment'] == 0].index[0]
sim_same = cosine_similarity([X_emb_train[idx_pos]], [X_emb_train[idx_pos+1]])[0][0]
sim_diff = cosine_similarity([X_emb_train[idx_pos]], [X_emb_train[idx_neg]])[0][0]
print(f"\n  Kiểm tra cosine similarity:")
print(f"    2 câu Positive gần nhau : {sim_same:.4f}")
print(f"    Positive vs Negative    : {sim_diff:.4f}")


# ── 5. LƯU NHÃN ──────────────────────────────────────────────
np.save("outputs/features/y_train.npy", y_train)
np.save("outputs/features/y_val.npy",   y_val)
np.save("outputs/features/y_test.npy",  y_test)
print("\n  ✅ Đã lưu nhãn y_train / y_val / y_test")

# ── 6. TỔNG HỢP SO SÁNH 3 PHƯƠNG PHÁP ───────────────────────
print("\n" + "=" * 55)
print("  📋 TỔNG HỢP SO SÁNH 3 PHƯƠNG PHÁP")
print("=" * 55)

summary = {
    'Phương pháp': ['BoW', 'TF-IDF', 'Sentence Embeddings'],
    'Số chiều': [
        X_bow_train.shape[1],
        X_tfidf_train.shape[1],
        X_emb_train.shape[1]
    ],
    'Loại vector': ['Thưa (sparse)', 'Thưa (sparse)', 'Dày đặc (dense)'],
    'Input': ['sentence_clean', 'sentence_clean', 'sentence_raw'],
}
df_summary = pd.DataFrame(summary)
print(df_summary.to_string(index=False))

# ── 7. VẼ BIỂU ĐỒ SO SÁNH ───────────────────────────────────
print("\n🎨 ĐANG VẼ BIỂU ĐỒ...")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Bước 3 - So sánh 3 phương pháp Vector hóa', 
             fontsize=14, fontweight='bold')

methods    = ['BoW', 'TF-IDF', 'Sentence\nEmbeddings']
dims       = [X_bow_train.shape[1], X_tfidf_train.shape[1], X_emb_train.shape[1]]
densities  = [
    X_bow_train.nnz   / (X_bow_train.shape[0]   * X_bow_train.shape[1])   * 100,
    X_tfidf_train.nnz / (X_tfidf_train.shape[0] * X_tfidf_train.shape[1]) * 100,
    100.0
]
colors = ['#3498db', '#e67e22', '#9b59b6']

# Biểu đồ 1: Số chiều vector
axes[0].bar(methods, dims, color=colors, edgecolor='black', width=0.5)
axes[0].set_title('Số chiều vector', fontsize=12)
axes[0].set_ylabel('Số chiều')
for i, v in enumerate(dims):
    axes[0].text(i, v + 50, f'{v:,}', ha='center', fontweight='bold', fontsize=10)

# Biểu đồ 2: Mật độ vector (%)
bars = axes[1].bar(methods, densities, color=colors, edgecolor='black', width=0.5)
axes[1].set_title('Mật độ vector (%)', fontsize=12)
axes[1].set_ylabel('Mật độ (%)')
axes[1].set_ylim(0, 120)
for i, v in enumerate(densities):
    axes[1].text(i, v + 1, f'{v:.3f}%', ha='center', fontweight='bold', fontsize=10)

# Biểu đồ 3: So sánh đặc điểm
categories  = ['Hiểu\nngữ nghĩa', 'Hiểu\nthứ tự từ', 'Tốc độ\n(1=nhanh)', 'Chất lượng\n(1=tốt)']
scores_bow  = [1, 1, 5, 2]
scores_tfidf= [2, 1, 5, 3]
scores_emb  = [5, 5, 2, 5]

x = np.arange(len(categories))
w = 0.25
axes[2].bar(x - w, scores_bow,   w, label='BoW',          color=colors[0], edgecolor='black')
axes[2].bar(x,     scores_tfidf, w, label='TF-IDF',       color=colors[1], edgecolor='black')
axes[2].bar(x + w, scores_emb,   w, label='Embeddings',   color=colors[2], edgecolor='black')
axes[2].set_title('Đánh giá đặc điểm (1-5)', fontsize=12)
axes[2].set_xticks(x)
axes[2].set_xticklabels(categories, fontsize=9)
axes[2].set_ylabel('Điểm (1=thấp, 5=cao)')
axes[2].set_ylim(0, 6)
axes[2].legend(fontsize=9)

plt.tight_layout()
save_path = "outputs/figures/step3_vectorization.png"
plt.savefig(save_path, dpi=150, bbox_inches='tight')
print(f"  ✅ Đã lưu biểu đồ: {save_path}")
plt.show()

# ── 8. TỔNG KẾT FILES ────────────────────────────────────────
print("\n✅ HOÀN THÀNH BƯỚC 3 - VECTOR HÓA!")
print("=" * 55)
print("📁 Files đã lưu tại outputs/features/:")
print("   BoW        → X_bow_train/val/test.npz")
print("   TF-IDF     → X_tfidf_train/val/test.npz")
print("   Embeddings → X_emb_train/val/test.npy")
print("   Nhãn       → y_train/val/test.npy")
print("   Vectorizer → bow_vectorizer.pkl, tfidf_vectorizer.pkl")
print("=" * 55)
print("→ Bước 4 sẽ đọc trực tiếp từ outputs/features/")
print("=" * 55)
