# ============================================================
#  BƯỚC 5: ĐÁNH GIÁ & PHÂN TÍCH KẾT QUẢ
#  Dataset: UIT-VSFC - Vietnamese Students Feedback
# ============================================================

import pickle
import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import (accuracy_score, f1_score,
                             classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

# ── 1. LOAD DỮ LIỆU & MÔ HÌNH ────────────────────────────────
print("=" * 60)
print("  BƯỚC 5: ĐÁNH GIÁ & PHÂN TÍCH KẾT QUẢ")
print("=" * 60)

print("\n📂 ĐANG ĐỌC DỮ LIỆU...")

# Đặc trưng
X_bow_test   = sp.load_npz("outputs/features/X_bow_test.npz")
X_tfidf_test = sp.load_npz("outputs/features/X_tfidf_test.npz")
X_emb_test   = np.load("outputs/features/X_emb_test.npy")
y_test       = np.load("outputs/features/y_test.npy")

# Dữ liệu gốc (để phân tích câu sai)
df_test = pd.read_csv("outputs/data/test_processed.csv")

label_names   = ['Negative', 'Neutral', 'Positive']
label_colors  = {'Negative': '#e74c3c', 'Neutral': '#f39c12', 'Positive': '#2ecc71'}

# Load tất cả model
with open("outputs/models/nb_model.pkl",           "rb") as f: nb_model  = pickle.load(f)
with open("outputs/models/dt_DT_BoW.pkl",          "rb") as f: dt_bow    = pickle.load(f)
with open("outputs/models/dt_DT_TF-IDF.pkl",       "rb") as f: dt_tfidf  = pickle.load(f)
with open("outputs/models/dt_DT_Embeddings.pkl",   "rb") as f: dt_emb    = pickle.load(f)
with open("outputs/models/knn_KNN_BoW.pkl",        "rb") as f: knn_bow   = pickle.load(f)
with open("outputs/models/knn_KNN_TF-IDF.pkl",     "rb") as f: knn_tfidf = pickle.load(f)
with open("outputs/models/knn_KNN_Embeddings.pkl", "rb") as f: knn_emb   = pickle.load(f)

print("  ✅ Đã load đầy đủ model và dữ liệu")

# ── 2. DỰ ĐOÁN TẤT CẢ MÔ HÌNH ───────────────────────────────
print("\n⚙️  ĐANG DỰ ĐOÁN...")

predictions = {
    "NB (BoW)":         nb_model.predict(X_bow_test),
    "DT (BoW)":         dt_bow.predict(X_bow_test),
    "DT (TF-IDF)":      dt_tfidf.predict(X_tfidf_test),
    "DT (Embeddings)":  dt_emb.predict(X_emb_test),
    "KNN (BoW)":        knn_bow.predict(X_bow_test),
    "KNN (TF-IDF)":     knn_tfidf.predict(X_tfidf_test),
    "KNN (Embeddings)": knn_emb.predict(X_emb_test),
}

# ── 3. TỔNG HỢP KẾT QUẢ ─────────────────────────────────────
print("\n" + "=" * 60)
print("  📊 PHẦN 1: BẢNG TỔNG HỢP KẾT QUẢ")
print("=" * 60)

rows = []
for name, y_pred in predictions.items():
    acc = accuracy_score(y_test, y_pred)
    f1m = f1_score(y_test, y_pred, average='macro')
    f1w = f1_score(y_test, y_pred, average='weighted')
    f1_per_class = f1_score(y_test, y_pred, average=None)
    rows.append({
        'Mô hình'       : name,
        'Vector hóa'    : 'BoW' if 'BoW' in name else ('TF-IDF' if 'TF-IDF' in name else 'Embeddings'),
        'Thuật toán'    : 'Naive Bayes' if 'NB' in name else ('Decision Tree' if 'DT' in name else 'KNN'),
        'Accuracy'      : round(acc, 4),
        'F1-macro'      : round(f1m, 4),
        'F1-weighted'   : round(f1w, 4),
        'F1-Negative'   : round(f1_per_class[0], 4),
        'F1-Neutral'    : round(f1_per_class[1], 4),
        'F1-Positive'   : round(f1_per_class[2], 4),
    })

df_results = pd.DataFrame(rows).sort_values('F1-macro', ascending=False).reset_index(drop=True)
df_results.index += 1

print(df_results[['Mô hình', 'Accuracy', 'F1-macro',
                   'F1-Negative', 'F1-Neutral', 'F1-Positive']].to_string())

df_results.to_csv("outputs/results/step5_ket_qua_chi_tiet.csv",
                  index=True, encoding='utf-8-sig')
print("\n  ✅ Đã lưu: outputs/results/step5_ket_qua_chi_tiet.csv")

# ── 4. PHÂN TÍCH THEO VECTOR HÓA ─────────────────────────────
print("\n" + "=" * 60)
print("  📊 PHẦN 2: SO SÁNH PHƯƠNG PHÁP VECTOR HÓA")
print("=" * 60)

vec_group = df_results.groupby('Vector hóa')['F1-macro'].mean().round(4)
print("\n  F1-macro trung bình theo phương pháp vector hóa:")
for vec, score in vec_group.sort_values(ascending=False).items():
    bar = "█" * int(score * 50)
    print(f"  {vec:12s}: {score:.4f}  {bar}")

# ── 5. PHÂN TÍCH THEO THUẬT TOÁN ─────────────────────────────
print("\n" + "=" * 60)
print("  📊 PHẦN 3: SO SÁNH THUẬT TOÁN")
print("=" * 60)

algo_group = df_results.groupby('Thuật toán')['F1-macro'].mean().round(4)
print("\n  F1-macro trung bình theo thuật toán:")
for algo, score in algo_group.sort_values(ascending=False).items():
    bar = "█" * int(score * 50)
    print(f"  {algo:15s}: {score:.4f}  {bar}")

# ── 6. PHÂN TÍCH SÂU MÔ HÌNH TỐT NHẤT ───────────────────────
print("\n" + "=" * 60)
print("  📊 PHẦN 4: PHÂN TÍCH SÂU — KNN (Embeddings)")
print("=" * 60)

y_pred_best = predictions["KNN (Embeddings)"]
print("\n  Classification Report chi tiết:")
print(classification_report(y_test, y_pred_best, target_names=label_names))

# ── 7. PHÂN TÍCH CÂU DỰ ĐOÁN SAI ────────────────────────────
print("\n" + "=" * 60)
print("  📊 PHẦN 5: PHÂN TÍCH CÂU DỰ ĐOÁN SAI")
print("=" * 60)

df_analysis = df_test.copy().reset_index(drop=True)
df_analysis['y_true']      = y_test
df_analysis['y_pred']      = y_pred_best
df_analysis['true_label']  = df_analysis['y_true'].map({0:'Negative',1:'Neutral',2:'Positive'})
df_analysis['pred_label']  = df_analysis['y_pred'].map({0:'Negative',1:'Neutral',2:'Positive'})
df_analysis['is_correct']  = df_analysis['y_true'] == df_analysis['y_pred']

wrong = df_analysis[~df_analysis['is_correct']]
total_wrong = len(wrong)
print(f"\n  Tổng câu sai: {total_wrong}/{len(df_test)} ({total_wrong/len(df_test)*100:.1f}%)")

# Phân tích lỗi theo loại nhầm lẫn
print("\n  Phân tích loại nhầm lẫn:")
error_types = wrong.groupby(['true_label', 'pred_label']).size().reset_index(name='count')
error_types = error_types.sort_values('count', ascending=False)
for _, row in error_types.iterrows():
    pct = row['count'] / total_wrong * 100
    print(f"    {row['true_label']:10s} → {row['pred_label']:10s}: {row['count']:4d} câu ({pct:.1f}%)")

# Ví dụ câu Neutral bị sai (quan trọng nhất)
print("\n  📌 Ví dụ câu Neutral bị dự đoán sai:")
neutral_wrong = wrong[wrong['true_label'] == 'Neutral'].head(5)
for _, row in neutral_wrong.iterrows():
    print(f"    Câu    : {row['sentence']}")
    print(f"    Thật   : {row['true_label']}  →  Đoán: {row['pred_label']}")
    print()

# Lưu toàn bộ câu sai
wrong[['sentence', 'true_label', 'pred_label']].to_csv(
    "outputs/results/step5_cau_du_doan_sai.csv",
    index=False, encoding='utf-8-sig')
print("  ✅ Đã lưu: outputs/results/step5_cau_du_doan_sai.csv")

# ── 8. VẼ BIỂU ĐỒ ────────────────────────────────────────────
print("\n🎨 ĐANG VẼ BIỂU ĐỒ...")

fig = plt.figure(figsize=(20, 18))
fig.suptitle('Bước 5 - Đánh giá & Phân tích kết quả\nUIT-VSFC Vietnamese Students Feedback',
             fontsize=15, fontweight='bold', y=0.98)

# ── Biểu đồ 1: Heatmap F1-macro (thuật toán × vector hóa) ────
ax1 = fig.add_subplot(3, 3, 1)
heat_data = df_results.pivot_table(
    index='Thuật toán', columns='Vector hóa', values='F1-macro', aggfunc='first')
sns.heatmap(heat_data, annot=True, fmt='.4f', cmap='YlOrRd',
            ax=ax1, linewidths=0.5, cbar_kws={'shrink': 0.8},
            annot_kws={'size': 10, 'weight': 'bold'})
ax1.set_title('Heatmap F1-macro\n(Thuật toán × Vector hóa)', fontsize=11, fontweight='bold')
ax1.set_xlabel('Phương pháp Vector hóa', fontsize=9)
ax1.set_ylabel('Thuật toán', fontsize=9)

# ── Biểu đồ 2: So sánh F1-macro theo Vector hóa ──────────────
ax2 = fig.add_subplot(3, 3, 2)
algos      = df_results['Thuật toán'].unique()
vec_methods= ['BoW', 'TF-IDF', 'Embeddings']
vec_colors = ['#3498db', '#e67e22', '#9b59b6']
x          = np.arange(len(algos))
width      = 0.25

for i, (vec, color) in enumerate(zip(vec_methods, vec_colors)):
    vals = []
    for algo in algos:
        row = df_results[(df_results['Thuật toán'] == algo) &
                         (df_results['Vector hóa'] == vec)]
        vals.append(row['F1-macro'].values[0] if len(row) > 0 else 0)
    bars = ax2.bar(x + i*width, vals, width, label=vec, color=color,
                   edgecolor='black', alpha=0.85)
    for bar, v in zip(bars, vals):
        if v > 0:
            ax2.text(bar.get_x() + bar.get_width()/2, v + 0.005,
                     f'{v:.3f}', ha='center', va='bottom', fontsize=7, fontweight='bold')

ax2.set_title('F1-macro theo Vector hóa\nvà Thuật toán', fontsize=11, fontweight='bold')
ax2.set_xticks(x + width)
ax2.set_xticklabels(algos, fontsize=9)
ax2.set_ylabel('F1-macro')
ax2.set_ylim(0, 0.75)
ax2.legend(fontsize=8)

# ── Biểu đồ 3: F1 từng lớp — mô hình tốt nhất ───────────────
ax3 = fig.add_subplot(3, 3, 3)
f1_per = f1_score(y_test, y_pred_best, average=None)
bars3  = ax3.bar(label_names, f1_per,
                 color=[label_colors[l] for l in label_names],
                 edgecolor='black', width=0.5)
ax3.set_title('F1 từng lớp\nKNN (Embeddings)', fontsize=11, fontweight='bold')
ax3.set_ylabel('F1-score')
ax3.set_ylim(0, 1.05)
for bar, v in zip(bars3, f1_per):
    ax3.text(bar.get_x() + bar.get_width()/2, v + 0.01,
             f'{v:.4f}', ha='center', fontweight='bold', fontsize=10)
ax3.axhline(y=f1_score(y_test, y_pred_best, average='macro'),
            color='black', linestyle='--', linewidth=1.5,
            label=f'F1-macro = {f1_score(y_test, y_pred_best, average="macro"):.4f}')
ax3.legend(fontsize=9)

# ── Biểu đồ 4: So sánh Accuracy vs F1-macro tất cả mô hình ───
ax4 = fig.add_subplot(3, 3, 4)
models_sorted = df_results.sort_values('F1-macro', ascending=False)
x4 = np.arange(len(models_sorted))
w4 = 0.35
ax4.bar(x4 - w4/2, models_sorted['Accuracy'], w4,
        label='Accuracy', color='#5dade2', edgecolor='black', alpha=0.85)
ax4.bar(x4 + w4/2, models_sorted['F1-macro'],  w4,
        label='F1-macro',  color='#e59866', edgecolor='black', alpha=0.85)
ax4.set_title('Accuracy vs F1-macro\ntất cả mô hình', fontsize=11, fontweight='bold')
ax4.set_xticks(x4)
ax4.set_xticklabels(models_sorted['Mô hình'], rotation=30, ha='right', fontsize=8)
ax4.set_ylabel('Score')
ax4.set_ylim(0, 1.05)
ax4.legend(fontsize=9)

# ── Biểu đồ 5: Confusion Matrix — KNN (Embeddings) ───────────
ax5 = fig.add_subplot(3, 3, 5)
cm  = confusion_matrix(y_test, y_pred_best)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax5,
            xticklabels=label_names, yticklabels=label_names,
            linewidths=0.5, annot_kws={'size': 11, 'weight': 'bold'})
ax5.set_title('Confusion Matrix\nKNN (Embeddings)', fontsize=11, fontweight='bold')
ax5.set_xlabel('Predicted Label', fontsize=9)
ax5.set_ylabel('True Label', fontsize=9)

# ── Biểu đồ 6: F1-Neutral tất cả mô hình ─────────────────────
ax6 = fig.add_subplot(3, 3, 6)
neutral_f1 = df_results.sort_values('F1-Neutral', ascending=True)
colors6    = ['#9b59b6' if 'Emb' in n else
              '#e67e22' if 'TF-IDF' in n else
              '#3498db' for n in neutral_f1['Mô hình']]
bars6 = ax6.barh(neutral_f1['Mô hình'], neutral_f1['F1-Neutral'],
                 color=colors6, edgecolor='black', height=0.6)
ax6.set_title('F1-score lớp Neutral\n(lớp khó nhất)', fontsize=11, fontweight='bold')
ax6.set_xlabel('F1-score')
ax6.set_xlim(0, 0.5)
for bar, v in zip(bars6, neutral_f1['F1-Neutral']):
    ax6.text(v + 0.005, bar.get_y() + bar.get_height()/2,
             f'{v:.4f}', va='center', fontsize=9, fontweight='bold')
patches6 = [mpatches.Patch(color='#3498db', label='BoW'),
            mpatches.Patch(color='#e67e22', label='TF-IDF'),
            mpatches.Patch(color='#9b59b6', label='Embeddings')]
ax6.legend(handles=patches6, fontsize=8)

# ── Biểu đồ 7: Phân tích lỗi — loại nhầm lẫn ────────────────
ax7 = fig.add_subplot(3, 3, 7)
error_pivot = error_types.copy()
error_pivot['Loại lỗi'] = error_pivot['true_label'] + '\n→ ' + error_pivot['pred_label']
colors7 = [label_colors[r['true_label']] for _, r in error_pivot.iterrows()]
bars7   = ax7.bar(error_pivot['Loại lỗi'], error_pivot['count'],
                  color=colors7, edgecolor='black', alpha=0.85, width=0.6)
ax7.set_title('Phân tích loại lỗi\nKNN (Embeddings)', fontsize=11, fontweight='bold')
ax7.set_ylabel('Số câu dự đoán sai')
ax7.tick_params(axis='x', labelsize=8)
for bar, v in zip(bars7, error_pivot['count']):
    ax7.text(bar.get_x() + bar.get_width()/2, v + 1,
             str(v), ha='center', fontweight='bold', fontsize=9)

# ── Biểu đồ 8: F1-macro ranking tất cả mô hình ───────────────
ax8 = fig.add_subplot(3, 3, 8)
rank_data  = df_results.sort_values('F1-macro', ascending=True)
colors8    = ['#9b59b6' if 'Emb' in n else
              '#e67e22' if 'TF-IDF' in n else
              '#3498db' for n in rank_data['Mô hình']]
bars8 = ax8.barh(rank_data['Mô hình'], rank_data['F1-macro'],
                 color=colors8, edgecolor='black', height=0.6)
ax8.set_title('Xếp hạng F1-macro\ntất cả mô hình', fontsize=11, fontweight='bold')
ax8.set_xlabel('F1-macro Score')
ax8.set_xlim(0, 0.75)
for bar, v in zip(bars8, rank_data['F1-macro']):
    ax8.text(v + 0.003, bar.get_y() + bar.get_height()/2,
             f'{v:.4f}', va='center', fontsize=9, fontweight='bold')
patches8 = [mpatches.Patch(color='#3498db', label='BoW'),
            mpatches.Patch(color='#e67e22', label='TF-IDF'),
            mpatches.Patch(color='#9b59b6', label='Embeddings')]
ax8.legend(handles=patches8, fontsize=8, loc='lower right')

# ── Biểu đồ 9: So sánh F1 từng lớp — tất cả mô hình ─────────
ax9 = fig.add_subplot(3, 3, 9)
models_list = df_results['Mô hình'].tolist()
x9  = np.arange(len(models_list))
w9  = 0.25
ax9.bar(x9 - w9, df_results['F1-Negative'], w9,
        label='Negative', color='#e74c3c', edgecolor='black', alpha=0.85)
ax9.bar(x9,      df_results['F1-Neutral'],  w9,
        label='Neutral',  color='#f39c12', edgecolor='black', alpha=0.85)
ax9.bar(x9 + w9, df_results['F1-Positive'], w9,
        label='Positive', color='#2ecc71', edgecolor='black', alpha=0.85)
ax9.set_title('F1 từng lớp\ntất cả mô hình', fontsize=11, fontweight='bold')
ax9.set_xticks(x9)
ax9.set_xticklabels(df_results['Mô hình'], rotation=30, ha='right', fontsize=7)
ax9.set_ylabel('F1-score')
ax9.set_ylim(0, 1.05)
ax9.legend(fontsize=8)

plt.tight_layout(rect=[0, 0, 1, 0.96])
save_path = "outputs/figures/step5_evaluation.png"
plt.savefig(save_path, dpi=150, bbox_inches='tight')
print(f"  ✅ Đã lưu biểu đồ: {save_path}")
plt.show()

# ── 9. KẾT LUẬN CUỐI ─────────────────────────────────────────
print("\n" + "=" * 60)
print("  🏆 KẾT LUẬN CUỐI CÙNG")
print("=" * 60)

best = df_results.iloc[0]
worst = df_results.iloc[-1]

print(f"""
  Mô hình TỐT NHẤT : {best['Mô hình']}
    → Accuracy    : {best['Accuracy']:.4f}
    → F1-macro    : {best['F1-macro']:.4f}
    → F1-Negative : {best['F1-Negative']:.4f}
    → F1-Neutral  : {best['F1-Neutral']:.4f}
    → F1-Positive : {best['F1-Positive']:.4f}

  Mô hình KÉM NHẤT : {worst['Mô hình']}
    → F1-macro    : {worst['F1-macro']:.4f}

  Kết luận về Vector hóa:
    Embeddings > BoW ≈ TF-IDF
    → Sentence Embeddings nắm bắt ngữ nghĩa tốt hơn

  Kết luận về Thuật toán:
    KNN > Naive Bayes > Decision Tree
    → KNN phù hợp nhất với không gian vector ngữ nghĩa

  Thách thức chính:
    → Lớp Neutral F1 thấp (0.17) do chỉ chiếm 4% dữ liệu
    → Mất cân bằng lớp là vấn đề cốt lõi cần giải quyết
""")

print("=" * 60)
print("✅ HOÀN THÀNH TOÀN BỘ DỰ ÁN!")
print("=" * 60)
print("📁 Files đã lưu:")
print("   outputs/results/step5_ket_qua_chi_tiet.csv")
print("   outputs/results/step5_cau_du_doan_sai.csv")
print("   outputs/figures/step5_evaluation.png")
print("=" * 60)
