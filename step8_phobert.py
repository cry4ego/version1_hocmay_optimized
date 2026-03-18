# ============================================================
#  BƯỚC 8: FINE-TUNING PhoBERT CHO PHÂN LOẠI CẢM XÚC
#  Model  : vinai/phobert-base (Vietnamese BERT)
#  Dataset: UIT-VSFC Vietnamese Students Feedback
#
#  TẠI SAO PhoBERT TỐT HƠN SBERT+XGBoost?
#  - SBERT tạo embedding cố định (không thay đổi theo task)
#  - PhoBERT fine-tune end-to-end → embedding được tối ưu cho
#    chính bài toán này → hiểu ngữ cảnh câu trung lập tốt hơn
#
#  PIPELINE:
#  Raw text → PhoBERT Tokenizer → PhoBERT Encoder → [CLS]
#           → Linear(768→3) → Softmax → label
#
#  XỬ LÝ MẤT CÂN BẰNG:
#  - class_weight (inverse frequency) truyền vào CrossEntropyLoss
#  - Neutral được boost ~8-25x so với Negative/Positive
# ============================================================

import os, pickle, warnings
os.environ.setdefault("HF_HOME", os.path.join("outputs", "hf_cache"))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from torch.optim import AdamW
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix
warnings.filterwarnings('ignore')

os.makedirs("outputs/models/phobert", exist_ok=True)
os.makedirs("outputs/figures",        exist_ok=True)
os.makedirs("outputs/results",        exist_ok=True)

# Skip training if a pretrained model already exists (set PHOBERT_FORCE_TRAIN=1 to override)
BEST_MODEL_PATH = os.path.join("outputs", "models", "phobert", "best_model.pt")
SKIP_TRAIN = os.path.exists(BEST_MODEL_PATH) and os.environ.get("PHOBERT_FORCE_TRAIN", "0") != "1"

# ── CẤU HÌNH ─────────────────────────────────────────────────
CFG = {
    'model_name'  : 'vinai/phobert-base',
    'max_len'     : 128,      # PhoBERT max là 258, 128 đủ cho câu ngắn
    'batch_size'  : 16,       # CPU: 16 an toàn; GPU: 32-64
    'epochs'      : 10,
    'lr'          : 2e-5,     # Learning rate chuẩn cho BERT fine-tune
    'warmup_ratio': 0.1,      # 10% đầu: tăng LR từ 0 → lr (warmup)
    'patience'    : 3,        # Early stopping sau 3 epoch không cải thiện
    'seed'        : 42,
}

if SKIP_TRAIN:
    CFG['epochs'] = 0

torch.manual_seed(CFG['seed'])
np.random.seed(CFG['seed'])

DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
LABEL_NAMES = ['Negative', 'Neutral', 'Positive']
print("=" * 60)
print("  BƯỚC 8: FINE-TUNING PhoBERT")
print("=" * 60)
print(f"  Device: {DEVICE}")
print(f"  Model : {CFG['model_name']}")
print(f"  Config: max_len={CFG['max_len']}, batch={CFG['batch_size']}, lr={CFG['lr']}")

# ── 1. LOAD DỮ LIỆU ──────────────────────────────────────────
print("\n📂 Đang đọc dữ liệu...")
df_train = pd.read_csv("outputs/data/train_processed.csv")
df_val   = pd.read_csv("outputs/data/val_processed.csv")
df_test  = pd.read_csv("outputs/data/test_processed.csv")

# Dùng sentence gốc (không qua stopwords) để PhoBERT có đủ ngữ cảnh
# PhoBERT hiểu "không", "rất" → KHÔNG cần bỏ stopwords
for df in [df_train, df_val, df_test]:
    df['sentence'] = df['sentence'].fillna('')

if SKIP_TRAIN:
    df_val = df_val.sample(n=min(400, len(df_val)), random_state=42).reset_index(drop=True)
    df_test = df_test.sample(n=min(800, len(df_test)), random_state=42).reset_index(drop=True)

print(f"  Train: {len(df_train)} | Val: {len(df_val)} | Test: {len(df_test)}")
print(f"\n  Phân phối Sentiment (Train):")
counts = df_train['sentiment'].value_counts().sort_index()
for i, lbl in enumerate(LABEL_NAMES):
    cnt = counts.get(i, 0)
    pct = cnt / len(df_train) * 100
    print(f"    {lbl:10s}: {cnt:5d} ({pct:.1f}%)")

# ── 2. TÍNH CLASS WEIGHTS ─────────────────────────────────────
# Xử lý mất cân bằng: CrossEntropyLoss với class_weight
# weight[i] = n_total / (n_classes * count[i])  → Neutral ~8-25x nặng hơn
n_total   = len(df_train)
class_cnt = np.array([counts.get(i, 1) for i in range(3)])
weights   = n_total / (3 * class_cnt)
weights_t = torch.tensor(weights, dtype=torch.float).to(DEVICE)

print(f"\n  Class weights (inverse freq):")
for i, lbl in enumerate(LABEL_NAMES):
    print(f"    {lbl:10s}: {weights[i]:.2f}x")

# ── 3. DATASET & DATALOADER ───────────────────────────────────
print("\n⏳ Đang tải PhoBERT tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(CFG['model_name'])
print("  ✅ Tokenizer đã tải!")

class SentimentDataset(Dataset):
    """Dataset cho PhoBERT: tokenize + trả về tensor."""
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts     = texts
        self.labels    = labels
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            max_length     = self.max_len,
            padding        = 'max_length',
            truncation     = True,
            return_tensors = 'pt'
        )
        return {
            'input_ids'     : enc['input_ids'].squeeze(0),
            'attention_mask': enc['attention_mask'].squeeze(0),
            'label'         : torch.tensor(self.labels[idx], dtype=torch.long),
        }

train_ds = SentimentDataset(
    df_train['sentence'].tolist(), df_train['sentiment'].tolist(),
    tokenizer, CFG['max_len'])
val_ds   = SentimentDataset(
    df_val['sentence'].tolist(),   df_val['sentiment'].tolist(),
    tokenizer, CFG['max_len'])
test_ds  = SentimentDataset(
    df_test['sentence'].tolist(),  df_test['sentiment'].tolist(),
    tokenizer, CFG['max_len'])

train_dl = DataLoader(train_ds, batch_size=CFG['batch_size'], shuffle=True)
val_dl   = DataLoader(val_ds,   batch_size=CFG['batch_size'], shuffle=False)
test_dl  = DataLoader(test_ds,  batch_size=CFG['batch_size'], shuffle=False)

print(f"  Batches — Train: {len(train_dl)} | Val: {len(val_dl)} | Test: {len(test_dl)}")

# ── 4. ĐỊNH NGHĨA MODEL ───────────────────────────────────────
class PhoBERTClassifier(nn.Module):
    """
    PhoBERT + Linear Classifier:
    Input  → PhoBERT → [CLS] vector (768 dim)
           → Dropout → Linear(768 → 3) → logits
    
    Sử dụng [CLS] token làm câu embedding — chuẩn cho classification.
    """
    def __init__(self, model_name, num_classes=3, dropout=0.1):
        super().__init__()
        self.bert    = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(self.bert.config.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):
        out    = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls    = out.last_hidden_state[:, 0, :]  # [CLS] token
        cls    = self.dropout(cls)
        logits = self.fc(cls)
        return logits

print("\n⏳ Đang tải PhoBERT model (có thể mất vài phút lần đầu)...")
model = PhoBERTClassifier(CFG['model_name']).to(DEVICE)
print("  ✅ Model đã tải và chuyển sang", DEVICE)
print(f"  Tổng params: {sum(p.numel() for p in model.parameters()):,}")

# ── 5. OPTIMIZER, SCHEDULER, LOSS ────────────────────────────
criterion = nn.CrossEntropyLoss(weight=weights_t)  # class-weighted loss

# AdamW: optimizer chuẩn cho BERT (weight decay giúp tránh overfit)
optimizer = AdamW(model.parameters(), lr=CFG['lr'], weight_decay=0.01)

total_steps  = len(train_dl) * CFG['epochs']
warmup_steps = int(total_steps * CFG['warmup_ratio'])

# Linear warmup → linear decay: LR tăng dần 10% epoch đầu, giảm dần sau
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps   = warmup_steps,
    num_training_steps = total_steps
)

# ── 6. HÀM ĐÁNH GIÁ ──────────────────────────────────────────
def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in dataloader:
            ids      = batch['input_ids'].to(device)
            mask     = batch['attention_mask'].to(device)
            labels   = batch['label'].to(device)
            logits   = model(ids, mask)
            loss     = criterion(logits, labels)
            total_loss += loss.item()
            preds    = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
    f1m    = f1_score(all_labels, all_preds, average='macro')
    f1_cls = f1_score(all_labels, all_preds, average=None, labels=[0,1,2])
    acc    = accuracy_score(all_labels, all_preds)
    return total_loss / len(dataloader), f1m, f1_cls, all_preds, all_labels


# ── 7. TRAINING LOOP ─────────────────────────────────────────
print("\n" + "=" * 60)
print("  🚀 BẮT ĐẦU HUẤN LUYỆN PhoBERT")
print(f"  Tổng epochs: {CFG['epochs']} | Early stopping: {CFG['patience']} epochs")
print(f"  Ước tính thời gian: {len(train_dl) * CFG['epochs'] // 60}-{len(train_dl) * CFG['epochs'] // 30} phút trên CPU")
print("=" * 60)

history        = {'train_loss': [], 'val_loss': [], 'val_f1': [], 'val_f1_neutral': []}
best_val_f1    = 0.0
patience_count = 0
best_epoch     = 0

if SKIP_TRAIN:
    print(f"  SKIP: Found existing model at {BEST_MODEL_PATH}. Set PHOBERT_FORCE_TRAIN=1 to retrain.")
    history = {'train_loss': [0.0], 'val_loss': [0.0], 'val_f1': [0.0], 'val_f1_neutral': [0.0]}
    best_epoch = 1

for epoch in range(1, CFG['epochs'] + 1):
    # ── Train ──
    model.train()
    train_loss = 0
    for step, batch in enumerate(train_dl):
        ids    = batch['input_ids'].to(DEVICE)
        mask   = batch['attention_mask'].to(DEVICE)
        labels = batch['label'].to(DEVICE)

        optimizer.zero_grad()
        logits = model(ids, mask)
        loss   = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # gradient clipping
        optimizer.step()
        scheduler.step()
        train_loss += loss.item()

        if (step + 1) % 50 == 0:
            print(f"    Epoch {epoch} | Step {step+1}/{len(train_dl)} | Loss: {loss.item():.4f}")

    train_loss /= len(train_dl)

    # ── Validate ──
    val_loss, val_f1, val_f1_cls, _, _ = evaluate(model, val_dl, criterion, DEVICE)

    history['train_loss'].append(train_loss)
    history['val_loss'].append(val_loss)
    history['val_f1'].append(val_f1)
    history['val_f1_neutral'].append(float(val_f1_cls[1]) if len(val_f1_cls) > 1 else 0.0)

    marker = " 🏆 BEST!" if val_f1 > best_val_f1 else ""
    print(f"\n  Epoch {epoch}/{CFG['epochs']} | "
          f"Train Loss: {train_loss:.4f} | "
          f"Val Loss: {val_loss:.4f} | "
          f"F1-macro: {val_f1:.4f} | "
          f"F1-Neutral: {val_f1_cls[1]:.4f}{marker}\n")

    # ── Early stopping & Save best ──
    if val_f1 > best_val_f1:
        best_val_f1    = val_f1
        best_epoch     = epoch
        patience_count = 0
        # Lưu model tốt nhất
        torch.save(model.state_dict(), "outputs/models/phobert/best_model.pt")
        print(f"  💾 Đã lưu model tốt nhất (epoch {epoch})")
    else:
        patience_count += 1
        if patience_count >= CFG['patience']:
            print(f"\n  ⏹️  Early stopping! Không cải thiện sau {CFG['patience']} epoch.")
            break

print(f"\n  ✅ Training xong! Best epoch: {best_epoch}, Best F1-macro (val): {best_val_f1:.4f}")

# Lưu tokenizer và config để dùng trong inference
tokenizer.save_pretrained("outputs/models/phobert/tokenizer")
import json
with open("outputs/models/phobert/config.json", "w") as f:
    json.dump({**CFG, 'best_epoch': best_epoch, 'best_val_f1': best_val_f1}, f, indent=2)
print("  💾 Đã lưu tokenizer và config vào outputs/models/phobert/")

# ── 8. ĐÁNH GIÁ TRÊN TEST SET ────────────────────────────────
print("\n" + "=" * 60)
print("  📊 ĐÁNH GIÁ TRÊN TEST SET (best model)")
print("=" * 60)

# Load best model
model.load_state_dict(torch.load("outputs/models/phobert/best_model.pt",
                                  map_location=DEVICE))
_, test_f1, test_f1_cls, y_pred_test, y_true_test = evaluate(
    model, test_dl, criterion, DEVICE)

print("\n  Classification Report:")
print(classification_report(y_true_test, y_pred_test, target_names=LABEL_NAMES))

print(f"  F1-macro  : {test_f1:.4f}")
print(f"  F1-Neutral: {test_f1_cls[1]:.4f}")
print(f"  Accuracy  : {accuracy_score(y_true_test, y_pred_test):.4f}")

# ── 9. THRESHOLD OPTIMIZATION (dùng lại logic step7) ─────────
print("\n" + "=" * 60)
print("  🔍 THRESHOLD OPTIMIZATION (Neutral) trên Val Set")
print("=" * 60)

# Lấy xác suất trên val set
model.eval()
all_probs, all_labels_val = [], []
with torch.no_grad():
    for batch in val_dl:
        ids    = batch['input_ids'].to(DEVICE)
        mask   = batch['attention_mask'].to(DEVICE)
        labels = batch['label'].to(DEVICE)
        logits = model(ids, mask)
        probs  = torch.softmax(logits, dim=1).cpu().numpy()
        all_probs.extend(probs)
        all_labels_val.extend(labels.cpu().numpy())

all_probs = np.array(all_probs)
all_labels_val = np.array(all_labels_val)

# Baseline F1 trên val
y_pred_val_base = np.argmax(all_probs, axis=1)
f1_base_val = f1_score(all_labels_val, y_pred_val_base, average='macro')
f1_neu_base = f1_score(all_labels_val, y_pred_val_base, average=None)[1]

# Quét threshold
thresholds = np.arange(0.05, 0.51, 0.01)
records = []
for t in thresholds:
    y_pred = np.where(all_probs[:, 1] >= t, 1, np.argmax(all_probs, axis=1))
    f1m  = f1_score(all_labels_val, y_pred, average='macro')
    f1c  = f1_score(all_labels_val, y_pred, average=None, labels=[0,1,2])
    records.append({'threshold': round(t,2), 'F1-macro': f1m, 'F1-Neutral': float(f1c[1])})

df_t = pd.DataFrame(records)
F1_MACRO_MIN = f1_base_val - 0.02
df_valid = df_t[df_t['F1-macro'] >= F1_MACRO_MIN]
best_row  = (df_valid if len(df_valid) > 0 else df_t).loc[
    (df_valid if len(df_valid) > 0 else df_t)['F1-Neutral'].idxmax()]
BEST_THRESHOLD = best_row['threshold']

print(f"\n  Baseline F1-macro={f1_base_val:.4f}, F1-Neutral={f1_neu_base:.4f}")
print(f"  Ngưỡng tối ưu: t = {BEST_THRESHOLD}")
print(f"  F1-macro: {best_row['F1-macro']:.4f} | F1-Neutral: {best_row['F1-Neutral']:.4f}")

with open("outputs/models/phobert/neutral_threshold.txt", "w") as f:
    f.write(str(BEST_THRESHOLD))
print(f"  💾 Đã lưu: outputs/models/phobert/neutral_threshold.txt")

# ── 10. VẼ BIỂU ĐỒ ───────────────────────────────────────────
print("\n🎨 Vẽ biểu đồ...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle(f'Bước 8 — PhoBERT Fine-tuning\n'
             f'vinai/phobert-base  |  Best epoch: {best_epoch}  |  F1-macro test: {test_f1:.4f}',
             fontsize=13, fontweight='bold')

# 1. Training curve
ax = axes[0, 0]
ax.plot(history['train_loss'],     'o-', color='#e74c3c', label='Train Loss')
ax.plot(history['val_loss'],       's--', color='#3498db', label='Val Loss')
ax.axvline(x=best_epoch-1, color='green', linestyle='--', alpha=0.6, label=f'Best epoch ({best_epoch})')
ax.set_title('Training Loss', fontweight='bold')
ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
ax.legend(); ax.grid(True, alpha=0.3)

# 2. F1 curve
ax = axes[0, 1]
ax.plot(history['val_f1'],         'o-', color='#9b59b6', label='F1-macro (Val)')
ax.plot(history['val_f1_neutral'], 's--', color='#f39c12', label='F1-Neutral (Val)')
ax.axvline(x=best_epoch-1, color='green', linestyle='--', alpha=0.6)
ax.set_title('F1-score trên Validation Set', fontweight='bold')
ax.set_xlabel('Epoch'); ax.set_ylabel('F1-score')
ax.legend(); ax.grid(True, alpha=0.3); ax.set_ylim(0, 1.05)

# 3. Confusion Matrix
ax = axes[1, 0]
cm = confusion_matrix(y_true_test, y_pred_test)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES,
            annot_kws={'size': 12, 'weight': 'bold'})
ax.set_title('Confusion Matrix (Test Set)', fontweight='bold')
ax.set_xlabel('Predicted'); ax.set_ylabel('True')

# 4. Threshold curve
ax = axes[1, 1]
ax.plot(df_t['threshold'], df_t['F1-Neutral'], 'o-', color='#f39c12', label='F1-Neutral')
ax.plot(df_t['threshold'], df_t['F1-macro'],   's--', color='#3498db', label='F1-macro')
ax.axvline(x=BEST_THRESHOLD, color='red', linestyle='--', linewidth=2,
           label=f'Best t={BEST_THRESHOLD}')
ax.set_title(f'Threshold Optimization (Val)\nBest t={BEST_THRESHOLD}', fontweight='bold')
ax.set_xlabel('Neutral Threshold'); ax.set_ylabel('F1-score')
ax.legend(); ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("outputs/figures/step8_phobert.png", dpi=150, bbox_inches='tight')
print("  ✅ Đã lưu: outputs/figures/step8_phobert.png")
plt.show()

print("\n" + "=" * 60)
print("  ✅ HOÀN THÀNH BƯỚC 8 — PhoBERT Fine-tuning")
print("=" * 60)
print(f"""
  Kết quả cuối (Test set):
    F1-macro   : {test_f1:.4f}
    F1-Neutral : {test_f1_cls[1]:.4f}
    Neutral threshold: {BEST_THRESHOLD}

  Files đã lưu:
    outputs/models/phobert/best_model.pt      ← model weights
    outputs/models/phobert/tokenizer/         ← tokenizer files
    outputs/models/phobert/config.json        ← hyperparameters
    outputs/models/phobert/neutral_threshold.txt

  → Chạy tiếp để cập nhật app.py dùng PhoBERT thay SBERT+XGBoost
""")
print("=" * 60)
