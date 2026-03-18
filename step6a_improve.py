# ============================================================
#  BƯỚC 6a: CẢI TIẾN
#  1. Xử lý mất cân bằng → SMOTETomek
#  2. Tune hyperparameter → Tìm K tối ưu
# ============================================================

import pickle, warnings, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import (f1_score, accuracy_score,
                             classification_report,
                             confusion_matrix)
from imblearn.over_sampling  import SMOTE, ADASYN
from imblearn.combine        import SMOTETomek
warnings.filterwarnings('ignore')
os.makedirs("outputs/models",  exist_ok=True)
os.makedirs("outputs/figures", exist_ok=True)
os.makedirs("outputs/results", exist_ok=True)

label_names = ['Negative', 'Neutral', 'Positive']

# ── LOAD ─────────────────────────────────────────────────────
print("=" * 60)
print("  BƯỚC 6a: XỬ LÝ MẤT CÂN BẰNG + TUNE KNN")
print("=" * 60)

X_train = np.load("outputs/features/X_emb_train.npy")
X_val   = np.load("outputs/features/X_emb_val.npy")
X_test  = np.load("outputs/features/X_emb_test.npy")
y_train = np.load("outputs/features/y_train.npy")
y_val   = np.load("outputs/features/y_val.npy")
y_test  = np.load("outputs/features/y_test.npy")

# ── PHẦN 1: XỬ LÝ MẤT CÂN BẰNG ─────────────────────────────
print("\n" + "=" * 60)
print("  PHẦN 1: XỬ LÝ MẤT CÂN BẰNG DỮ LIỆU")
print("=" * 60)

print("\n📊 Phân phối TRƯỚC:")
for i, name in enumerate(label_names):
    cnt = np.sum(y_train == i)
    pct = cnt / len(y_train) * 100
    bar = "█" * (cnt // 150)
    print(f"  {name:10s}: {cnt:5d} ({pct:5.1f}%)  {bar}")

# Thử 4 phương pháp xử lý mất cân bằng
# - SMOTE      : tạo mẫu Neutral tổng hợp bằng nội suy
# - SMOTETomek : SMOTE + xóa mẫu nhiễu ở ranh giới
# - SMOTE(k=3) : SMOTE với ít hàng xóm hơn (tốt khi Neutral ít điểm)
# - ADASYN     : sinh mẫu tập trung vùng ranh giới khó (phù hợp Neutral
#                vì Neutral hay bị nhầm sang Negative/Positive)
methods = {
    'SMOTE'      : SMOTE(random_state=42),
    'SMOTETomek' : SMOTETomek(random_state=42),
    'SMOTE (k=3)': SMOTE(k_neighbors=3, random_state=42),
    'ADASYN'     : ADASYN(random_state=42),   # ← MỚI: adaptive sampling
}

print("\n⚙️  Thử 4 phương pháp xử lý mất cân bằng (SMOTE / SMOTETomek / SMOTE k=3 / ADASYN)...")

best_method_name = None
best_method_score = 0
best_X_bal = None
best_y_bal = None

knn_quick = KNeighborsClassifier(n_neighbors=7, metric='cosine',
                                  weights='distance', n_jobs=1)

for method_name, method in methods.items():
    print(f"\n  🔄 {method_name}...")
    try:
        X_bal, y_bal = method.fit_resample(X_train, y_train)
    except ValueError as exc:
        print(f"     ⚠️ Bỏ qua {method_name}: {exc}")
        continue

    dist = [np.sum(y_bal == i) for i in range(3)]
    print(f"     Phân phối sau: Neg={dist[0]}, Neu={dist[1]}, Pos={dist[2]}")

    # Đánh giá nhanh bằng val set
    knn_quick.fit(X_bal, y_bal)
    y_pred_v = knn_quick.predict(X_val)
    f1_v     = f1_score(y_val, y_pred_v, average='macro')
    f1_neu   = f1_score(y_val, y_pred_v, average=None)[1]
    print(f"     F1-macro (val): {f1_v:.4f}  |  F1-Neutral: {f1_neu:.4f}")

    if f1_v > best_method_score:
        best_method_score = f1_v
        best_method_name  = method_name
        best_X_bal        = X_bal
        best_y_bal        = y_bal

print(f"\n  ✅ Phương pháp tốt nhất: {best_method_name} "
      f"(F1-macro val = {best_method_score:.4f})")

X_train_bal = best_X_bal
y_train_bal = best_y_bal

# Quick tuning subset to reduce runtime in constrained environments
rng = np.random.default_rng(42)
tune_size = min(4000, len(X_train_bal))
tune_idx = rng.choice(len(X_train_bal), size=tune_size, replace=False)
X_tune = X_train_bal[tune_idx]
y_tune = y_train_bal[tune_idx]

print(f"\n📊 Phân phối SAU ({best_method_name}):")
for i, name in enumerate(label_names):
    cnt = np.sum(y_train_bal == i)
    pct = cnt / len(y_train_bal) * 100
    bar = "█" * (cnt // 150)
    print(f"  {name:10s}: {cnt:5d} ({pct:5.1f}%)  {bar}")

# ── PHẦN 2: TUNE HYPERPARAMETER KNN ──────────────────────────
print("\n" + "=" * 60)
print("  PHẦN 2: TUNE HYPERPARAMETER KNN")
print("=" * 60)

# 2a. Tìm K tối ưu
print("\n🔍 2a. Tìm K tối ưu (3-fold Cross Validation)...")
print("    (chạy nhanh để phù hợp môi trường hạn chế tài nguyên)\n")

k_values  = [5, 7, 9]
print(f"    Using tune subset: {tune_size} samples\n")
results_k = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k, metric='cosine',
                               weights='distance', n_jobs=1)
    scores = cross_val_score(knn, X_tune, y_tune,
                             cv=3, scoring='f1_macro', n_jobs=1)
    results_k.append({
        'k'       : k,
        'f1_mean' : round(scores.mean(), 4),
        'f1_std'  : round(scores.std(),  4),
    })
    bar = "█" * int(scores.mean() * 80)
    print(f"  k={k:2d}: {scores.mean():.4f} ± {scores.std():.4f}  {bar}")

df_k   = pd.DataFrame(results_k)
best_k = int(df_k.loc[df_k['f1_mean'].idxmax(), 'k'])
print(f"\n  🏆 K tốt nhất: k = {best_k}  "
      f"(CV F1-macro = {df_k['f1_mean'].max():.4f})")

# 2b. Tìm metric khoảng cách tối ưu
print(f"\n🔍 2b. Tìm metric khoảng cách tối ưu (k={best_k})...")
metrics_dist = ['cosine', 'euclidean', 'manhattan']
results_dist = []

for m in metrics_dist:
    knn = KNeighborsClassifier(n_neighbors=best_k, metric=m,
                               weights='distance', n_jobs=1)
    scores = cross_val_score(knn, X_tune, y_tune,
                             cv=3, scoring='f1_macro', n_jobs=1)
    results_dist.append({'metric': m, 'f1_mean': scores.mean()})
    print(f"  {m:12s}: {scores.mean():.4f} ± {scores.std():.4f}")

best_metric = max(results_dist, key=lambda x: x['f1_mean'])['metric']
print(f"\n  🏆 Metric tốt nhất: {best_metric}")

# 2c. Tìm weights tối ưu
print(f"\n🔍 2c. Tìm weights tối ưu (k={best_k}, metric={best_metric})...")
results_w = []

for w in ['uniform', 'distance']:
    knn = KNeighborsClassifier(n_neighbors=best_k, metric=best_metric,
                               weights=w, n_jobs=1)
    scores = cross_val_score(knn, X_tune, y_tune,
                             cv=3, scoring='f1_macro', n_jobs=1)
    results_w.append({'weights': w, 'f1_mean': scores.mean()})
    print(f"  {w:10s}: {scores.mean():.4f} ± {scores.std():.4f}")

best_weights = max(results_w, key=lambda x: x['f1_mean'])['weights']
print(f"\n  🏆 Weights tốt nhất: {best_weights}")

# ── TRAIN MODEL TỐT NHẤT ─────────────────────────────────────
print("\n" + "=" * 60)
print(f"  🚀 TRAIN MODEL TỐI ƯU")
print(f"     k={best_k} | metric={best_metric} | weights={best_weights}")
print(f"     Data: {best_method_name}")
print("=" * 60)

knn_optimized = KNeighborsClassifier(
    n_neighbors=best_k,
    metric=best_metric,
    weights=best_weights,
    n_jobs=1
)
knn_optimized.fit(X_train_bal, y_train_bal)

y_pred_val  = knn_optimized.predict(X_val)
y_pred_test = knn_optimized.predict(X_test)

# ── SO SÁNH KẾT QUẢ ──────────────────────────────────────────
print("\n" + "=" * 60)
print("  📊 KẾT QUẢ SO SÁNH TRƯỚC vs SAU CẢI TIẾN")
print("=" * 60)

knn_old    = pickle.load(open("outputs/models/knn_KNN_Embeddings.pkl","rb"))
y_pred_old = knn_old.predict(X_test)

acc_old    = accuracy_score(y_test, y_pred_old)
f1m_old    = f1_score(y_test, y_pred_old, average='macro')
f1w_old    = f1_score(y_test, y_pred_old, average='weighted')
f1_old_cls = f1_score(y_test, y_pred_old, average=None)

acc_new    = accuracy_score(y_test, y_pred_test)
f1m_new    = f1_score(y_test, y_pred_test, average='macro')
f1w_new    = f1_score(y_test, y_pred_test, average='weighted')
f1_new_cls = f1_score(y_test, y_pred_test, average=None)

def arrow(v): return "✅ +" if v > 0 else ("❌ " if v < 0 else "➡️  ")

print(f"""
  {'Metric':<18} {'Trước':>10} {'Sau':>10} {'Thay đổi':>14}
  {'-'*55}
  {'Accuracy':<18} {acc_old:>10.4f} {acc_new:>10.4f} {arrow(acc_new-acc_old)}{acc_new-acc_old:>+.4f}
  {'F1-macro':<18} {f1m_old:>10.4f} {f1m_new:>10.4f} {arrow(f1m_new-f1m_old)}{f1m_new-f1m_old:>+.4f}
  {'F1-weighted':<18} {f1w_old:>10.4f} {f1w_new:>10.4f} {arrow(f1w_new-f1w_old)}{f1w_new-f1w_old:>+.4f}
  {'F1-Negative':<18} {f1_old_cls[0]:>10.4f} {f1_new_cls[0]:>10.4f} {arrow(f1_new_cls[0]-f1_old_cls[0])}{f1_new_cls[0]-f1_old_cls[0]:>+.4f}
  {'F1-Neutral':<18} {f1_old_cls[1]:>10.4f} {f1_new_cls[1]:>10.4f} {arrow(f1_new_cls[1]-f1_old_cls[1])}{f1_new_cls[1]-f1_old_cls[1]:>+.4f}
  {'F1-Positive':<18} {f1_old_cls[2]:>10.4f} {f1_new_cls[2]:>10.4f} {arrow(f1_new_cls[2]-f1_old_cls[2])}{f1_new_cls[2]-f1_old_cls[2]:>+.4f}
""")

print("  Classification Report (sau cải tiến):")
print(classification_report(y_test, y_pred_test,
                             target_names=label_names))

# Lưu kết quả
pd.DataFrame([{
    'Model'       : f'KNN Optimized (k={best_k},{best_metric},{best_weights},{best_method_name})',
    'Accuracy'    : round(acc_new, 4),
    'F1-macro'    : round(f1m_new, 4),
    'F1-weighted' : round(f1w_new, 4),
    'F1-Negative' : round(f1_new_cls[0], 4),
    'F1-Neutral'  : round(f1_new_cls[1], 4),
    'F1-Positive' : round(f1_new_cls[2], 4),
}]).to_csv("outputs/results/step6a_result.csv",
           index=False, encoding='utf-8-sig')

with open("outputs/models/knn_optimized.pkl", "wb") as f:
    pickle.dump(knn_optimized, f)
print("  ✅ Đã lưu model: outputs/models/knn_optimized.pkl")

# ── VẼ BIỂU ĐỒ ───────────────────────────────────────────────
print("\n🎨 VẼ BIỂU ĐỒ...")

fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle('Bước 6a — Xử lý mất cân bằng + Tune KNN\nUIT-VSFC Vietnamese Sentiment',
             fontsize=14, fontweight='bold')

# 1. Phân phối trước/sau
ax = axes[0, 0]
x = np.arange(3); w = 0.35
b_before = [np.sum(y_train == i) for i in range(3)]
b_after  = [np.sum(y_train_bal == i) for i in range(3)]
colors3  = ['#e74c3c', '#f39c12', '#2ecc71']
ax.bar(x - w/2, b_before, w, label='Trước', color=colors3,
       edgecolor='black', alpha=0.5)
ax.bar(x + w/2, b_after,  w, label=f'Sau ({best_method_name})',
       color=colors3, edgecolor='black', alpha=1.0)
ax.set_title('Phân phối dữ liệu\nTrước vs Sau cân bằng', fontweight='bold')
ax.set_xticks(x); ax.set_xticklabels(label_names)
ax.set_ylabel('Số mẫu'); ax.legend()
for b in ax.patches:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+30,
            str(int(b.get_height())), ha='center', fontsize=8)

# 2. K tuning curve
ax = axes[0, 1]
ax.plot(df_k['k'], df_k['f1_mean'], 'o-',
        color='#667eea', linewidth=2.5, markersize=8, zorder=3)
ax.fill_between(df_k['k'],
                df_k['f1_mean'] - df_k['f1_std'],
                df_k['f1_mean'] + df_k['f1_std'],
                alpha=0.2, color='#667eea')
ax.axvline(x=best_k, color='red', linestyle='--',
           linewidth=2, label=f'K tốt nhất = {best_k}')
ax.scatter([best_k],
           [df_k.loc[df_k['k']==best_k,'f1_mean'].values[0]],
           color='red', s=120, zorder=5)
ax.set_title('K Tuning — Cross Validation\nF1-macro theo K', fontweight='bold')
ax.set_xlabel('K'); ax.set_ylabel('F1-macro (CV)')
ax.legend(); ax.grid(True, alpha=0.3)

# 3. So sánh F1 từng lớp
ax = axes[0, 2]
ax.bar(x - w/2, f1_old_cls, w, label='Trước (k=7, no SMOTE)',
       color='#95a5a6', edgecolor='black', alpha=0.8)
ax.bar(x + w/2, f1_new_cls, w, label=f'Sau (k={best_k}+{best_method_name})',
       color=colors3, edgecolor='black', alpha=0.9)
ax.set_title('F1 từng lớp\nTrước vs Sau cải tiến', fontweight='bold')
ax.set_xticks(x); ax.set_xticklabels(label_names)
ax.set_ylabel('F1-score'); ax.set_ylim(0, 1.1); ax.legend()
for i, (vo, vn) in enumerate(zip(f1_old_cls, f1_new_cls)):
    d = vn - vo
    c = '#27ae60' if d >= 0 else '#c0392b'
    ax.text(i + w/2, vn + 0.02,
            f'{vn:.3f}\n({d:+.3f})',
            ha='center', fontsize=8.5, color=c, fontweight='bold')

# 4. Confusion matrix cũ
ax = axes[1, 0]
sns.heatmap(confusion_matrix(y_test, y_pred_old),
            annot=True, fmt='d', cmap='Reds', ax=ax,
            xticklabels=label_names, yticklabels=label_names,
            annot_kws={'size': 12, 'weight': 'bold'})
ax.set_title('Confusion Matrix — TRƯỚC\n(k=7, không SMOTE)', fontweight='bold')
ax.set_xlabel('Predicted'); ax.set_ylabel('True')

# 5. Confusion matrix mới
ax = axes[1, 1]
sns.heatmap(confusion_matrix(y_test, y_pred_test),
            annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=label_names, yticklabels=label_names,
            annot_kws={'size': 12, 'weight': 'bold'})
ax.set_title(f'Confusion Matrix — SAU\n(k={best_k}+{best_method_name})',
             fontweight='bold')
ax.set_xlabel('Predicted'); ax.set_ylabel('True')

# 6. Bảng tổng hợp cải thiện
ax = axes[1, 2]
metrics_names = ['Accuracy','F1-macro','F1-weighted',
                 'F1-Negative','F1-Neutral','F1-Positive']
old_v = [acc_old, f1m_old, f1w_old,
         f1_old_cls[0], f1_old_cls[1], f1_old_cls[2]]
new_v = [acc_new, f1m_new, f1w_new,
         f1_new_cls[0], f1_new_cls[1], f1_new_cls[2]]
deltas = [n - o for n, o in zip(new_v, old_v)]
c_delta = ['#27ae60' if d >= 0 else '#c0392b' for d in deltas]

y6 = np.arange(len(metrics_names))
ax.barh(y6, deltas, color=c_delta, edgecolor='black', height=0.55)
ax.axvline(x=0, color='black', linewidth=1.2)
ax.set_yticks(y6); ax.set_yticklabels(metrics_names, fontsize=10)
ax.set_title('Mức cải thiện (Sau - Trước)', fontweight='bold')
ax.set_xlabel('Δ Score')
for bar, d, o, n in zip(ax.patches, deltas, old_v, new_v):
    offset = 0.001 if d >= 0 else -0.001
    ha     = 'left' if d >= 0 else 'right'
    ax.text(d + offset, bar.get_y() + bar.get_height()/2,
            f'{d:+.4f}  ({o:.3f}→{n:.3f})',
            va='center', ha=ha, fontsize=8, fontweight='bold')

plt.tight_layout()
plt.savefig("outputs/figures/step6a_improve.png",
            dpi=150, bbox_inches='tight')
print("  ✅ Đã lưu: outputs/figures/step6a_improve.png")
plt.show()

# ── TỔNG KẾT ─────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  🏆 TỔNG KẾT BƯỚC 6a")
print("=" * 60)
print(f"""
  Phương pháp cân bằng : {best_method_name}
  Hyperparameter tốt nhất:
    K          : {best_k}
    Metric     : {best_metric}
    Weights    : {best_weights}

  Kết quả:
    Accuracy  : {acc_old:.4f} → {acc_new:.4f}  ({acc_new-acc_old:+.4f})
    F1-macro  : {f1m_old:.4f} → {f1m_new:.4f}  ({f1m_new-f1m_old:+.4f})
    F1-Neutral: {f1_old_cls[1]:.4f} → {f1_new_cls[1]:.4f}  ({f1_new_cls[1]-f1_old_cls[1]:+.4f})
""")
print("=" * 60)
print("→ Tiếp theo: Bước 6b — Random Forest + XGBoost")
print("=" * 60)
