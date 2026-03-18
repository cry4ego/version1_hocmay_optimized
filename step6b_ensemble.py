# ============================================================
#  BƯỚC 6b: RANDOM FOREST + XGBOOST + SMOTE
# ============================================================

import pickle, warnings, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (f1_score, accuracy_score,
                             classification_report, confusion_matrix)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import warnings
warnings.filterwarnings('ignore')

os.makedirs("outputs/models",  exist_ok=True)
os.makedirs("outputs/figures", exist_ok=True)
os.makedirs("outputs/results", exist_ok=True)

label_names = ['Negative', 'Neutral', 'Positive']

# ── LOAD ─────────────────────────────────────────────────────
print("=" * 60)
print("  BƯỚC 6b: RANDOM FOREST + XGBOOST + SMOTE")
print("=" * 60)

X_train = np.load("outputs/features/X_emb_train.npy")
X_val   = np.load("outputs/features/X_emb_val.npy")
X_test  = np.load("outputs/features/X_emb_test.npy")
y_train = np.load("outputs/features/y_train.npy")
y_val   = np.load("outputs/features/y_val.npy")
y_test  = np.load("outputs/features/y_test.npy")

# Reduce training size for faster execution in constrained environments
rng = np.random.default_rng(42)
train_size = min(6000, len(X_train))
train_idx = rng.choice(len(X_train), size=train_size, replace=False)
X_train_small = X_train[train_idx]
y_train_small = y_train[train_idx]

# SMOTE đã biết là tốt nhất từ 6a
print("\n⚙️  Áp dụng SMOTE...")
smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train_small, y_train_small)
print(f"   Train sau SMOTE: {X_train_bal.shape}")

# Load kết quả cũ để so sánh
knn_old    = pickle.load(open("outputs/models/knn_KNN_Embeddings.pkl","rb"))
knn_smote  = pickle.load(open("outputs/models/knn_optimized.pkl","rb"))
y_pred_old   = knn_old.predict(X_test)
y_pred_smote = knn_smote.predict(X_test)

results = {
    'KNN (gốc, k=7)'         : y_pred_old,
    'KNN (SMOTE, k=3)'       : y_pred_smote,
}

# ── RANDOM FOREST ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("  1️⃣  RANDOM FOREST")
print("=" * 60)

configs_rf = [
    ('RF (no SMOTE)',  X_train_small,     y_train_small,     False),
    ('RF (SMOTE)',     X_train_bal, y_train_bal, True),
]

for name, X_tr, y_tr, use_smote in configs_rf:
    print(f"\n  🌲 Train: {name}...")
    rf = RandomForestClassifier(
        n_estimators=50,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight='balanced',
        random_state=42,
        n_jobs=1
    )
    rf.fit(X_tr, y_tr)
    y_pred = rf.predict(X_test)
    results[name] = y_pred

    f1m = f1_score(y_test, y_pred, average='macro')
    acc = accuracy_score(y_test, y_pred)
    f1c = f1_score(y_test, y_pred, average=None)
    print(f"     Accuracy  : {acc:.4f}")
    print(f"     F1-macro  : {f1m:.4f}")
    print(f"     F1-Neutral: {f1c[1]:.4f}")

    model_key = name.replace(" ","_").replace("(","").replace(")","")
    with open(f"outputs/models/rf_{model_key}.pkl","wb") as f:
        pickle.dump(rf, f)
    print(f"     ✅ Lưu: outputs/models/rf_{model_key}.pkl")

# ── XGBOOST ───────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  2️⃣  XGBOOST")
print("=" * 60)

try:
    from xgboost import XGBClassifier

    # Tính class weight cho XGBoost
    n_samples = len(y_train_small)
    class_counts = np.bincount(y_train_small)
    scale_pos = n_samples / (3 * class_counts)

    configs_xgb = [
        ('XGB (no SMOTE)', X_train_small,     y_train_small),
        ('XGB (SMOTE)',    X_train_bal, y_train_bal),
    ]

    for name, X_tr, y_tr in configs_xgb:
        print(f"\n  ⚡ Train: {name}...")
        xgb = XGBClassifier(
            n_estimators=50,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            # use_label_encoder đã bị xóa từ XGBoost 1.6+ (dùng 3.x)
            eval_metric='mlogloss',
            random_state=42,
            n_jobs=1,
            verbosity=0
        )

        # ─────────────────────────────────────────────────────────
        # Xử lý mất cân bằng bằng sample_weight
        # Lý do: scale_pos được tính ở trên nhưng CHƯA được dùng
        # (bug gốc: gọi xgb.fit(X_tr, y_tr) không có trọng số)
        # ─────────────────────────────────────────────────────────
        if "no SMOTE" in name:
            # Dữ liệu chưa cân bằng → Neutral chỉ 4%
            # → Trọng số = n / (3 × class_count) giúp Neutral ~25x nặng hơn
            sample_weight_fit = np.array([scale_pos[label] for label in y_tr])
            print(f"     Trọng số class (inverse freq):")
            for i, lbl in enumerate(label_names):
                print(f"       {lbl:10s}: {scale_pos[i]:.2f}x")
        else:
            # SMOTE đã cân bằng số lượng mẫu, nhưng Neutral vẫn khó nhất
            # → Boost thêm x1.5 cho Neutral để XGBoost chú ý hơn
            sample_weight_fit = np.ones(len(y_tr))
            sample_weight_fit[y_tr == 1] = 1.5  # Neutral = label 1
            print(f"     SMOTE đã cân bằng + Neutral extra boost x1.5")

        xgb.fit(X_tr, y_tr, sample_weight=sample_weight_fit)
        y_pred = xgb.predict(X_test)
        results[name] = y_pred

        f1m = f1_score(y_test, y_pred, average='macro')
        acc = accuracy_score(y_test, y_pred)
        f1c = f1_score(y_test, y_pred, average=None)
        print(f"     Accuracy  : {acc:.4f}")
        print(f"     F1-macro  : {f1m:.4f}")
        print(f"     F1-Neutral: {f1c[1]:.4f}")

        model_key = name.replace(" ","_").replace("(","").replace(")","")
        with open(f"outputs/models/xgb_{model_key}.pkl","wb") as f:
            pickle.dump(xgb, f)
        print(f"     ✅ Lưu: outputs/models/xgb_{model_key}.pkl")


except ImportError:
    print("  ⚠️  XGBoost chưa cài! Chạy: pip install xgboost")
    print("  → Bỏ qua XGBoost, tiếp tục với Random Forest")

# ── BẢNG TỔNG HỢP ────────────────────────────────────────────
print("\n" + "=" * 60)
print("  📊 BẢNG TỔNG HỢP TẤT CẢ MÔ HÌNH")
print("=" * 60)

rows = []
for name, y_pred in results.items():
    f1c = f1_score(y_test, y_pred, average=None)
    rows.append({
        'Mô hình'    : name,
        'Accuracy'   : round(accuracy_score(y_test, y_pred), 4),
        'F1-macro'   : round(f1_score(y_test, y_pred, average='macro'), 4),
        'F1-Negative': round(f1c[0], 4),
        'F1-Neutral' : round(f1c[1], 4),
        'F1-Positive': round(f1c[2], 4),
    })

df_all = pd.DataFrame(rows).sort_values('F1-macro', ascending=False)
df_all.index = range(1, len(df_all)+1)
print(f"\n{df_all.to_string()}")
df_all.to_csv("outputs/results/step6b_all_results.csv",
              index=True, encoding='utf-8-sig')

best_model_name = df_all.iloc[0]['Mô hình']
best_f1         = df_all.iloc[0]['F1-macro']
print(f"\n  🏆 Mô hình tốt nhất: {best_model_name}")
print(f"     F1-macro: {best_f1:.4f}")

# ── VẼ BIỂU ĐỒ ───────────────────────────────────────────────
print("\n🎨 VẼ BIỂU ĐỒ...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Bước 6b — Random Forest + XGBoost\nSo sánh toàn bộ mô hình (Test set)',
             fontsize=14, fontweight='bold')

colors_map = {
    'KNN (gốc, k=7)'  : '#95a5a6',
    'KNN (SMOTE, k=3)': '#5dade2',
    'RF (no SMOTE)'   : '#a9cce3',
    'RF (SMOTE)'      : '#27ae60',
    'XGB (no SMOTE)'  : '#f0b27a',
    'XGB (SMOTE)'     : '#e67e22',
}

def get_color(name):
    return colors_map.get(name, '#7f8c8d')

# 1. F1-macro ranking
ax = axes[0, 0]
df_sorted = df_all.sort_values('F1-macro', ascending=True)
colors_bar = [get_color(n) for n in df_sorted['Mô hình']]
bars = ax.barh(df_sorted['Mô hình'], df_sorted['F1-macro'],
               color=colors_bar, edgecolor='black', height=0.6)
ax.set_title('Xếp hạng F1-macro\ntất cả mô hình', fontweight='bold')
ax.set_xlabel('F1-macro Score')
ax.set_xlim(0, 0.85)
for bar, v in zip(bars, df_sorted['F1-macro']):
    ax.text(v + 0.005, bar.get_y()+bar.get_height()/2,
            f'{v:.4f}', va='center', fontsize=9, fontweight='bold')
ax.axvline(x=df_all['F1-macro'].max(), color='red',
           linestyle='--', alpha=0.5, label='Best')

# 2. F1-Neutral ranking
ax = axes[0, 1]
df_neu = df_all.sort_values('F1-Neutral', ascending=True)
colors_neu = [get_color(n) for n in df_neu['Mô hình']]
bars2 = ax.barh(df_neu['Mô hình'], df_neu['F1-Neutral'],
                color=colors_neu, edgecolor='black', height=0.6)
ax.set_title('F1-Neutral — lớp khó nhất\nTất cả mô hình', fontweight='bold')
ax.set_xlabel('F1-Neutral Score')
ax.set_xlim(0, 0.7)
for bar, v in zip(bars2, df_neu['F1-Neutral']):
    ax.text(v + 0.005, bar.get_y()+bar.get_height()/2,
            f'{v:.4f}', va='center', fontsize=9, fontweight='bold')

# 3. Accuracy vs F1-macro
ax = axes[1, 0]
x3 = np.arange(len(df_all))
w3 = 0.35
model_names = df_all['Mô hình'].tolist()
bar_acc = ax.bar(x3 - w3/2, df_all['Accuracy'], w3,
                 label='Accuracy', color='#5dade2',
                 edgecolor='black', alpha=0.85)
bar_f1  = ax.bar(x3 + w3/2, df_all['F1-macro'],  w3,
                 label='F1-macro',  color='#e59866',
                 edgecolor='black', alpha=0.85)
ax.set_title('Accuracy vs F1-macro\ntất cả mô hình', fontweight='bold')
ax.set_xticks(x3)
ax.set_xticklabels(model_names, rotation=25, ha='right', fontsize=8)
ax.set_ylim(0, 1.05)
ax.legend()

# 4. F1 từng lớp — top 3 models
ax = axes[1, 1]
top3 = df_all.head(3)
x4   = np.arange(3)  # 3 lớp
w4   = 0.25
colors_top = ['#e74c3c', '#f39c12', '#2ecc71']
for i, (_, row) in enumerate(top3.iterrows()):
    offset = (i - 1) * w4
    vals = [row['F1-Negative'], row['F1-Neutral'], row['F1-Positive']]
    bars4 = ax.bar(x4 + offset, vals, w4,
                   label=row['Mô hình'],
                   edgecolor='black', alpha=0.85)
ax.set_title('F1 từng lớp\nTop 3 mô hình tốt nhất', fontweight='bold')
ax.set_xticks(x4)
ax.set_xticklabels(label_names, fontsize=10)
ax.set_ylabel('F1-score')
ax.set_ylim(0, 1.1)
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig("outputs/figures/step6b_ensemble.png",
            dpi=150, bbox_inches='tight')
print("  ✅ Đã lưu: outputs/figures/step6b_ensemble.png")
plt.show()

print("\n" + "=" * 60)
print("  🏆 KẾT LUẬN BƯỚC 6b")
print("=" * 60)
print(f"\n  Mô hình tốt nhất tổng thể: {best_model_name}")
print(f"  F1-macro: {best_f1:.4f}")
print(f"\n  Top 3:")
for i, row in df_all.head(3).iterrows():
    print(f"  {i}. {row['Mô hình']:25s} "
          f"F1-macro={row['F1-macro']:.4f}  "
          f"F1-Neutral={row['F1-Neutral']:.4f}")
print("\n" + "=" * 60)
print("→ Tiếp theo: Bước 6c — PhoBERT (mạnh nhất!)")
print("=" * 60)
