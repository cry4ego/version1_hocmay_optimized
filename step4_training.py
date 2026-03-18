# ============================================================
#  BƯỚC 4: HUẤN LUYỆN MÔ HÌNH
#  Thuật toán: Naive Bayes | Cây Quyết Định | KNN | K-Means
#  Đặc trưng : BoW | TF-IDF | Sentence Embeddings
# ============================================================

import os
import pickle
import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (accuracy_score, f1_score,
                             classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
from sklearn.preprocessing import MinMaxScaler

os.makedirs("outputs/models",  exist_ok=True)
os.makedirs("outputs/figures", exist_ok=True)
os.makedirs("outputs/results", exist_ok=True)

# ── 1. LOAD ĐẶC TRƯNG ────────────────────────────────────────
print("=" * 60)
print("  BƯỚC 4: HUẤN LUYỆN MÔ HÌNH")
print("=" * 60)
print("\n📂 ĐANG ĐỌC ĐẶC TRƯNG...")

# BoW
X_bow_train = sp.load_npz("outputs/features/X_bow_train.npz")
X_bow_val   = sp.load_npz("outputs/features/X_bow_val.npz")
X_bow_test  = sp.load_npz("outputs/features/X_bow_test.npz")

# TF-IDF
X_tfidf_train = sp.load_npz("outputs/features/X_tfidf_train.npz")
X_tfidf_val   = sp.load_npz("outputs/features/X_tfidf_val.npz")
X_tfidf_test  = sp.load_npz("outputs/features/X_tfidf_test.npz")

# Embeddings
X_emb_train = np.load("outputs/features/X_emb_train.npy")
X_emb_val   = np.load("outputs/features/X_emb_val.npy")
X_emb_test  = np.load("outputs/features/X_emb_test.npy")

# Nhãn
y_train = np.load("outputs/features/y_train.npy")
y_val   = np.load("outputs/features/y_val.npy")
y_test  = np.load("outputs/features/y_test.npy")

label_names = ['Negative', 'Neutral', 'Positive']

print(f"  BoW        : {X_bow_train.shape}")
print(f"  TF-IDF     : {X_tfidf_train.shape}")
print(f"  Embeddings : {X_emb_train.shape}")
print(f"  Nhãn train : {np.bincount(y_train)}")

# ── 2. HÀM ĐÁNH GIÁ ──────────────────────────────────────────
def evaluate(name, y_true, y_pred):
    acc  = accuracy_score(y_true, y_pred)
    f1   = f1_score(y_true, y_pred, average='macro')
    f1w  = f1_score(y_true, y_pred, average='weighted')
    return {'Mô hình': name, 'Accuracy': acc, 'F1-macro': f1, 'F1-weighted': f1w}

# Lưu toàn bộ kết quả
all_results = []

# ── 3. NAIVE BAYES (chỉ với BoW) ─────────────────────────────
print("\n" + "=" * 60)
print("  1️⃣  NAIVE BAYES")
print("=" * 60)

# Naive Bayes cần giá trị không âm → dùng BoW
# Shift về [0, inf) bằng MinMaxScaler phòng trường hợp
X_bow_train_nb = X_bow_train  # BoW đã không âm sẵn
X_bow_val_nb   = X_bow_val
X_bow_test_nb  = X_bow_test

nb_model = MultinomialNB(alpha=1.0)  # alpha=1.0: Laplace smoothing
nb_model.fit(X_bow_train_nb, y_train)

y_pred_nb_val  = nb_model.predict(X_bow_val_nb)
y_pred_nb_test = nb_model.predict(X_bow_test_nb)

res_nb = evaluate("Naive Bayes (BoW)", y_test, y_pred_nb_test)
all_results.append(res_nb)

print(f"  Accuracy (val)  : {accuracy_score(y_val, y_pred_nb_val):.4f}")
print(f"  Accuracy (test) : {res_nb['Accuracy']:.4f}")
print(f"  F1-macro (test) : {res_nb['F1-macro']:.4f}")
print(f"\n  Classification Report (test):")
print(classification_report(y_test, y_pred_nb_test, target_names=label_names))

with open("outputs/models/nb_model.pkl", "wb") as f:
    pickle.dump(nb_model, f)
print("  ✅ Đã lưu model: outputs/models/nb_model.pkl")

# ── 4. CÂY QUYẾT ĐỊNH ────────────────────────────────────────
print("\n" + "=" * 60)
print("  2️⃣  CÂY QUYẾT ĐỊNH (Decision Tree)")
print("=" * 60)

configs_dt = [
    ("DT (BoW)",        X_bow_train,   X_bow_val,   X_bow_test),
    ("DT (TF-IDF)",     X_tfidf_train, X_tfidf_val, X_tfidf_test),
    ("DT (Embeddings)", X_emb_train,   X_emb_val,   X_emb_test),
]

dt_models = {}
for name, X_tr, X_v, X_te in configs_dt:
    print(f"\n  🌳 Đang train: {name}...")
    dt = DecisionTreeClassifier(
        max_depth=20,             # Giới hạn tránh overfit
        min_samples_split=5,      # Tối thiểu 5 mẫu mới tách nhánh
        min_samples_leaf=2,       # Tối thiểu 2 mẫu ở lá
        class_weight='balanced',  # Xử lý mất cân bằng Neutral
        random_state=42
    )
    dt.fit(X_tr, y_train)

    y_pred_val  = dt.predict(X_v)
    y_pred_test = dt.predict(X_te)

    res = evaluate(name, y_test, y_pred_test)
    all_results.append(res)
    dt_models[name] = dt

    print(f"    Accuracy (val)  : {accuracy_score(y_val, y_pred_val):.4f}")
    print(f"    Accuracy (test) : {res['Accuracy']:.4f}")
    print(f"    F1-macro (test) : {res['F1-macro']:.4f}")
    print(f"\n    Classification Report (test):")
    print(classification_report(y_test, y_pred_test, target_names=label_names))

    key = name.replace(" ", "_").replace("(", "").replace(")", "")
    with open(f"outputs/models/dt_{key}.pkl", "wb") as f:
        pickle.dump(dt, f)
    print(f"    ✅ Đã lưu model: outputs/models/dt_{key}.pkl")

# ── 5. KNN ────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  3️⃣  K-NEAREST NEIGHBORS (KNN)")
print("=" * 60)

configs_knn = [
    ("KNN (BoW)",        X_bow_train,   X_bow_val,   X_bow_test),
    ("KNN (TF-IDF)",     X_tfidf_train, X_tfidf_val, X_tfidf_test),
    ("KNN (Embeddings)", X_emb_train,   X_emb_val,   X_emb_test),
]

knn_models = {}
for name, X_tr, X_v, X_te in configs_knn:
    print(f"\n  🔍 Đang train: {name}...")
    print(f"     (KNN với dữ liệu lớn có thể mất vài phút...)")

    knn = KNeighborsClassifier(
        n_neighbors=7,      # k=7: lấy 7 hàng xóm gần nhất
        metric='cosine',    # Cosine similarity phù hợp với text
        weights='distance', # Hàng xóm gần hơn → trọng số cao hơn
        n_jobs=-1           # Dùng toàn bộ CPU
    )
    knn.fit(X_tr, y_train)

    y_pred_val  = knn.predict(X_v)
    y_pred_test = knn.predict(X_te)

    res = evaluate(name, y_test, y_pred_test)
    all_results.append(res)
    knn_models[name] = knn

    print(f"    Accuracy (val)  : {accuracy_score(y_val, y_pred_val):.4f}")
    print(f"    Accuracy (test) : {res['Accuracy']:.4f}")
    print(f"    F1-macro (test) : {res['F1-macro']:.4f}")
    print(f"\n    Classification Report (test):")
    print(classification_report(y_test, y_pred_test, target_names=label_names))

    key = name.replace(" ", "_").replace("(", "").replace(")", "")
    with open(f"outputs/models/knn_{key}.pkl", "wb") as f:
        pickle.dump(knn, f)
    print(f"    ✅ Đã lưu model: outputs/models/knn_{key}.pkl")

# ── 6. K-MEANS (phân tích bổ sung) ───────────────────────────
print("\n" + "=" * 60)
print("  4️⃣  K-MEANS (Phân tích bổ sung - dùng Embeddings)")
print("=" * 60)
print("  ⚠️  K-Means là unsupervised → không dùng nhãn khi train")
print("  → Mục tiêu: xem 3 cụm tự tìm có khớp nhãn thật không\n")

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
kmeans.fit(X_emb_train)

# Dự đoán cụm trên test set
cluster_labels = kmeans.predict(X_emb_test)

# Map cụm → nhãn thật (tìm cụm nào khớp nhiều nhất với nhãn nào)
from scipy.stats import mode
cluster_to_label = {}
for c in range(3):
    mask = cluster_labels == c
    if mask.sum() > 0:
        true_labels_in_cluster = y_test[mask]
        mapped_label = mode(true_labels_in_cluster, keepdims=True).mode[0]
        cluster_to_label[c] = mapped_label

y_pred_kmeans = np.array([cluster_to_label[c] for c in cluster_labels])

res_km = evaluate("K-Means (Embeddings)", y_test, y_pred_kmeans)

print(f"  Mapping cụm → nhãn: {cluster_to_label}")
print(f"  Accuracy (test)   : {res_km['Accuracy']:.4f}")
print(f"  F1-macro (test)   : {res_km['F1-macro']:.4f}")
print(f"\n  Classification Report:")
print(classification_report(y_test, y_pred_kmeans, target_names=label_names))
print("  (Kết quả này mang tính tham khảo, không so sánh trực tiếp)")

with open("outputs/models/kmeans_model.pkl", "wb") as f:
    pickle.dump(kmeans, f)
print("  ✅ Đã lưu model: outputs/models/kmeans_model.pkl")

# ── 7. BẢNG TỔNG HỢP KẾT QUẢ ─────────────────────────────────
print("\n" + "=" * 60)
print("  📊 BẢNG TỔNG HỢP KẾT QUẢ (trên Test set)")
print("=" * 60)

df_results = pd.DataFrame(all_results)
df_results = df_results.sort_values('F1-macro', ascending=False).reset_index(drop=True)
df_results.index += 1

df_results['Accuracy']    = df_results['Accuracy'].map('{:.4f}'.format)
df_results['F1-macro']    = df_results['F1-macro'].map('{:.4f}'.format)
df_results['F1-weighted'] = df_results['F1-weighted'].map('{:.4f}'.format)

print(df_results.to_string())

df_results.to_csv("outputs/results/ket_qua_tong_hop.csv",
                  index=True, encoding='utf-8-sig')
print("\n  ✅ Đã lưu bảng kết quả: outputs/results/ket_qua_tong_hop.csv")

# ── 8. VẼ BIỂU ĐỒ SO SÁNH ────────────────────────────────────
print("\n🎨 ĐANG VẼ BIỂU ĐỒ...")

df_plot = pd.DataFrame(all_results).sort_values('F1-macro', ascending=True)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('Bước 4 - So sánh kết quả các mô hình (Test set)',
             fontsize=14, fontweight='bold')

# Màu theo phương pháp vector hóa
def get_color(name):
    if 'BoW'        in name: return '#3498db'
    if 'TF-IDF'     in name: return '#e67e22'
    if 'Embeddings' in name: return '#9b59b6'
    return '#95a5a6'

colors = [get_color(n) for n in df_plot['Mô hình']]

# Biểu đồ 1: F1-macro
bars1 = axes[0].barh(df_plot['Mô hình'], df_plot['F1-macro'],
                     color=colors, edgecolor='black', height=0.6)
axes[0].set_title('F1-macro (Metric chính)', fontsize=12)
axes[0].set_xlabel('F1-macro Score')
axes[0].set_xlim(0, 1.05)
for bar, val in zip(bars1, df_plot['F1-macro']):
    axes[0].text(val + 0.005, bar.get_y() + bar.get_height()/2,
                 f'{val:.4f}', va='center', fontsize=9, fontweight='bold')

# Biểu đồ 2: Accuracy
bars2 = axes[1].barh(df_plot['Mô hình'], df_plot['Accuracy'],
                     color=colors, edgecolor='black', height=0.6)
axes[1].set_title('Accuracy', fontsize=12)
axes[1].set_xlabel('Accuracy Score')
axes[1].set_xlim(0, 1.05)
for bar, val in zip(bars2, df_plot['Accuracy']):
    axes[1].text(val + 0.005, bar.get_y() + bar.get_height()/2,
                 f'{val:.4f}', va='center', fontsize=9, fontweight='bold')

# Legend màu
patches = [
    mpatches.Patch(color='#3498db', label='BoW'),
    mpatches.Patch(color='#e67e22', label='TF-IDF'),
    mpatches.Patch(color='#9b59b6', label='Embeddings'),
]
axes[0].legend(handles=patches, loc='lower right', fontsize=10)
axes[1].legend(handles=patches, loc='lower right', fontsize=10)

plt.tight_layout()
save_path = "outputs/figures/step4_results.png"
plt.savefig(save_path, dpi=150, bbox_inches='tight')
print(f"  ✅ Đã lưu biểu đồ: {save_path}")
plt.show()

# ── 9. CONFUSION MATRIX MÔ HÌNH TỐT NHẤT ─────────────────────
print("\n🎨 VẼ CONFUSION MATRIX MÔ HÌNH TỐT NHẤT...")

# Tìm mô hình tốt nhất theo F1-macro
best_name = pd.DataFrame(all_results).sort_values(
    'F1-macro', ascending=False).iloc[0]['Mô hình']
print(f"  🏆 Mô hình tốt nhất: {best_name}")

# Lấy prediction của mô hình tốt nhất
if 'KNN' in best_name:
    models_dict = knn_models
elif 'DT' in best_name:
    models_dict = dt_models
else:
    models_dict = {}

if best_name in models_dict:
    feat_map = {
        'BoW':        (X_bow_test,   X_bow_train),
        'TF-IDF':     (X_tfidf_test, X_tfidf_train),
        'Embeddings': (X_emb_test,   X_emb_train),
    }
    feat_key = [k for k in feat_map if k in best_name][0]
    X_best_test = feat_map[feat_key][0]
    y_pred_best = models_dict[best_name].predict(X_best_test)

    cm = confusion_matrix(y_test, y_pred_best)
    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=label_names)
    disp.plot(ax=ax, colorbar=True, cmap='Blues')
    ax.set_title(f'Confusion Matrix — {best_name}', fontsize=13, fontweight='bold')
    plt.tight_layout()
    cm_path = "outputs/figures/step4_confusion_matrix.png"
    plt.savefig(cm_path, dpi=150, bbox_inches='tight')
    print(f"  ✅ Đã lưu confusion matrix: {cm_path}")
    plt.show()

print("\n✅ HOÀN THÀNH BƯỚC 4 - HUẤN LUYỆN!")
print("=" * 60)
print("📁 Files đã lưu:")
print("   outputs/models/       ← tất cả model đã train")
print("   outputs/results/      ← bảng kết quả CSV")
print("   outputs/figures/      ← biểu đồ so sánh + confusion matrix")
print("=" * 60)
print("→ Bước 5 sẽ phân tích sâu kết quả và so sánh")
print("=" * 60)
