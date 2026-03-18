# ============================================================
#  BƯỚC 7: TỐI ƯU NGƯỠNG QUYẾT ĐỊNH (THRESHOLD OPTIMIZATION)
#  Mục tiêu: Cải thiện F1-Neutral bằng custom threshold
#
#  VẤN ĐỀ GỐC RỄ:
#  - argmax(proba) luôn chọn class có xác suất CAO NHẤT
#  - Neutral chỉ 4% data → model ít khi dự đoán P(Neutral) cao
#  - Kết quả: Neutral bị nuốt bởi Negative hoặc Positive
#
#  GIẢI PHÁP — Threshold-based Classification:
#  - Đặt ngưỡng riêng cho Neutral: nếu P(Neutral) ≥ t → chọn Neutral
#  - Tìm t tối ưu trên VALIDATION SET (không phải test set!)
#    → Tránh data leakage
#  - Áp dụng t vào app.py và inference
# ============================================================

import pickle
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (f1_score, classification_report,
                             confusion_matrix)

os.makedirs("outputs/results",  exist_ok=True)
os.makedirs("outputs/figures", exist_ok=True)

label_names = ['Negative', 'Neutral', 'Positive']

# ── 1. LOAD MODEL VÀ DỮ LIỆU ─────────────────────────────────
print("=" * 60)
print("  BƯỚC 7: TỐI ƯU NGƯỠNG QUYẾT ĐỊNH CHO CLASS NEUTRAL")
print("=" * 60)

X_val   = np.load("outputs/features/X_emb_val.npy")
X_test  = np.load("outputs/features/X_emb_test.npy")
y_val   = np.load("outputs/features/y_val.npy")
y_test  = np.load("outputs/features/y_test.npy")

xgb_model = pickle.load(open("outputs/models/xgb_XGB_SMOTE.pkl", "rb"))
print("  ✅ Đã load XGB (SMOTE) model")

# ── 2. LẤY XÁC SUẤT (predict_proba) ─────────────────────────
print("\n  ⚙️  Tính xác suất trên Validation set...")
proba_val  = xgb_model.predict_proba(X_val)   # shape: (n_val, 3)
proba_test = xgb_model.predict_proba(X_test)  # shape: (n_test, 3)

# Baseline: argmax thông thường
y_pred_baseline = np.argmax(proba_val, axis=1)
f1_base = f1_score(y_val, y_pred_baseline, average='macro')
f1_neu_base = f1_score(y_val, y_pred_baseline, average=None)[1]
print(f"\n  📊 Baseline (argmax) trên val:")
print(f"     F1-macro  : {f1_base:.4f}")
print(f"     F1-Neutral: {f1_neu_base:.4f}")

# ── 3. QUÉT NGƯỠNG NEUTRAL ────────────────────────────────────
print("\n" + "=" * 60)
print("  QUÉT NGƯỠNG NEUTRAL (t = 0.05 → 0.50)")
print("  Logic: if P(Neutral) >= t → predict Neutral")
print("         else              → dùng argmax bình thường")
print("=" * 60)

thresholds   = np.arange(0.05, 0.51, 0.01)
records      = []

for t in thresholds:
    # Áp dụng ngưỡng: ưu tiên Neutral nếu P(Neutral) >= t
    y_pred = []
    for proba in proba_val:
        if proba[1] >= t:         # P(Neutral) đủ lớn
            y_pred.append(1)      # → chọn Neutral
        else:
            y_pred.append(int(np.argmax(proba)))  # → argmax bình thường
    y_pred = np.array(y_pred)

    f1m   = f1_score(y_val, y_pred, average='macro')
    f1_cls = f1_score(y_val, y_pred, average=None)
    records.append({
        'threshold'   : round(t, 2),
        'F1-macro'    : round(f1m, 4),
        'F1-Negative' : round(f1_cls[0], 4),
        'F1-Neutral'  : round(f1_cls[1], 4),
        'F1-Positive' : round(f1_cls[2], 4),
    })

df_thresh = pd.DataFrame(records)

# ── 4. CHỌN NGƯỠNG TỐI ƯU ────────────────────────────────────
# Chiến lược: maximize F1-Neutral với điều kiện F1-macro không giảm
# quá 2% so với baseline (trade-off chấp nhận được)
F1_MACRO_MIN = f1_base - 0.02   # cho phép giảm tối đa 2%

df_valid = df_thresh[df_thresh['F1-macro'] >= F1_MACRO_MIN]
if len(df_valid) == 0:
    # Fallback: lấy điểm tốt nhất F1-Neutral không điều kiện
    best_row = df_thresh.loc[df_thresh['F1-Neutral'].idxmax()]
else:
    best_row = df_valid.loc[df_valid['F1-Neutral'].idxmax()]

BEST_THRESHOLD = best_row['threshold']

print(f"\n  Kết quả quét:")
print(df_thresh[['threshold','F1-macro','F1-Neutral']].to_string(index=False))

print(f"\n  🏆 Ngưỡng tối ưu: t = {BEST_THRESHOLD}")
print(f"     F1-macro  : {best_row['F1-macro']:.4f}  (baseline: {f1_base:.4f})")
print(f"     F1-Neutral: {best_row['F1-Neutral']:.4f}  (baseline: {f1_neu_base:.4f})")

# ── 5. ĐÁNH GIÁ TRÊN TEST SET ────────────────────────────────
print("\n" + "=" * 60)
print(f"  ĐÁNH GIÁ TRÊN TEST SET (t = {BEST_THRESHOLD})")
print("=" * 60)

def predict_with_threshold(proba, threshold):
    """Dự đoán có threshold cho Neutral."""
    results = []
    for p in proba:
        if p[1] >= threshold:
            results.append(1)
        else:
            results.append(int(np.argmax(p)))
    return np.array(results)

y_pred_baseline_test = np.argmax(proba_test, axis=1)
y_pred_tuned_test    = predict_with_threshold(proba_test, BEST_THRESHOLD)

f1c_base  = f1_score(y_test, y_pred_baseline_test, average=None)
f1c_tuned = f1_score(y_test, y_pred_tuned_test,    average=None)
f1m_base  = f1_score(y_test, y_pred_baseline_test, average='macro')
f1m_tuned = f1_score(y_test, y_pred_tuned_test,    average='macro')

def arrow(v): return "✅ +" if v > 0 else ("❌ " if v < 0 else "➡️  ")

print(f"""
  {'Metric':<18} {'Baseline':>10} {'Tuned':>10} {'Thay đổi':>12}
  {'-'*53}
  {'F1-macro':<18} {f1m_base:>10.4f} {f1m_tuned:>10.4f} {arrow(f1m_tuned-f1m_base)}{f1m_tuned-f1m_base:>+.4f}
  {'F1-Negative':<18} {f1c_base[0]:>10.4f} {f1c_tuned[0]:>10.4f} {arrow(f1c_tuned[0]-f1c_base[0])}{f1c_tuned[0]-f1c_base[0]:>+.4f}
  {'F1-Neutral':<18} {f1c_base[1]:>10.4f} {f1c_tuned[1]:>10.4f} {arrow(f1c_tuned[1]-f1c_base[1])}{f1c_tuned[1]-f1c_base[1]:>+.4f}
  {'F1-Positive':<18} {f1c_base[2]:>10.4f} {f1c_tuned[2]:>10.4f} {arrow(f1c_tuned[2]-f1c_base[2])}{f1c_tuned[2]-f1c_base[2]:>+.4f}
""")

print("  Classification Report (Threshold tuned):")
print(classification_report(y_test, y_pred_tuned_test, target_names=label_names))

# ── 6. LƯU NGƯỠNG TỐI ƯU ─────────────────────────────────────
threshold_path = "outputs/models/neutral_threshold.txt"
with open(threshold_path, "w") as f:
    f.write(str(BEST_THRESHOLD))
print(f"\n  ✅ Đã lưu ngưỡng: {threshold_path} (t = {BEST_THRESHOLD})")

# ── 7. VẼ BIỂU ĐỒ ────────────────────────────────────────────
print("\n🎨 VẼ BIỂU ĐỒ...")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle(f'Bước 7 — Threshold Optimization cho Class Neutral\n'
             f'Model: XGBoost + SMOTE  |  Ngưỡng tối ưu: t = {BEST_THRESHOLD}',
             fontsize=13, fontweight='bold')

# Biểu đồ 1: F1-Neutral và F1-macro theo threshold
ax = axes[0]
ax.plot(df_thresh['threshold'], df_thresh['F1-Neutral'],
        'o-', color='#f39c12', linewidth=2.5, markersize=5, label='F1-Neutral')
ax.plot(df_thresh['threshold'], df_thresh['F1-macro'],
        's--', color='#3498db', linewidth=2, markersize=4, label='F1-macro')
ax.axvline(x=BEST_THRESHOLD, color='red', linestyle='--', linewidth=2,
           label=f'Ngưỡng tối ưu = {BEST_THRESHOLD}')
ax.scatter([BEST_THRESHOLD], [best_row['F1-Neutral']],
           color='red', s=120, zorder=5)
ax.axhline(y=f1_neu_base, color='#f39c12', linestyle=':', alpha=0.5,
           label=f'Baseline F1-Neutral={f1_neu_base:.3f}')
ax.set_title('F1-score theo Neutral Threshold', fontweight='bold')
ax.set_xlabel('Neutral Threshold (t)')
ax.set_ylabel('F1-score')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
ax.set_ylim(0, 1.05)

# Biểu đồ 2: So sánh F1 từng class
ax = axes[1]
x = np.arange(3)
w = 0.35
ax.bar(x - w/2, [f1c_base[0],  f1c_base[1],  f1c_base[2]],  w,
       label='Baseline (argmax)',  color=['#e74c3c50','#f39c1250','#2ecc7150'],
       edgecolor='black', linewidth=1.2)
ax.bar(x + w/2, [f1c_tuned[0], f1c_tuned[1], f1c_tuned[2]], w,
       label=f'Threshold t={BEST_THRESHOLD}', color=['#e74c3c','#f39c12','#2ecc71'],
       edgecolor='black')
for i, (vb, vt) in enumerate(zip([f1c_base[0],f1c_base[1],f1c_base[2]],
                                   [f1c_tuned[0],f1c_tuned[1],f1c_tuned[2]])):
    d = vt - vb
    c = '#27ae60' if d >= 0 else '#c0392b'
    ax.text(i + w/2, vt + 0.01, f'{vt:.3f}\n({d:+.3f})',
            ha='center', fontsize=8, color=c, fontweight='bold')
ax.set_title('F1 từng class\nBaseline vs Threshold tuned', fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(label_names)
ax.set_ylabel('F1-score')
ax.set_ylim(0, 1.15)
ax.legend(fontsize=9)

# Biểu đồ 3: Confusion Matrix sau tuning
ax = axes[2]
import seaborn as sns
cm = confusion_matrix(y_test, y_pred_tuned_test)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=label_names, yticklabels=label_names,
            annot_kws={'size': 12, 'weight': 'bold'})
ax.set_title(f'Confusion Matrix\nThreshold t={BEST_THRESHOLD}', fontweight='bold')
ax.set_xlabel('Predicted Label')
ax.set_ylabel('True Label')

plt.tight_layout()
plt.savefig("outputs/figures/step7_threshold.png", dpi=150, bbox_inches='tight')
print("  ✅ Đã lưu: outputs/figures/step7_threshold.png")
plt.show()

print("\n" + "=" * 60)
print("  ✅ HOÀN THÀNH BƯỚC 7 — THRESHOLD OPTIMIZATION")
print("=" * 60)
print(f"""
  Ngưỡng tối ưu    : t = {BEST_THRESHOLD}
  Logic inference  :
    if P(Neutral) >= {BEST_THRESHOLD}  → predict Neutral
    else                → predict argmax(proba)

  File đã lưu:
    outputs/models/neutral_threshold.txt  ← đọc trong app.py
    outputs/figures/step7_threshold.png   ← biểu đồ phân tích
""")
print("=" * 60)
