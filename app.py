# ============================================================
#  WEB APP: DEMO DỰ ĐOÁN CẢM XÚC SINH VIÊN
#  Model   : PhoBERT (nếu đã train) hoặc XGBoost + SBERT
#  Framework: Flask
# ============================================================

import os
import pickle
import numpy as np
import re
from flask import Flask, request, jsonify, render_template_string

# Đường dẫn tuyệt đối đến thư mục chứa app.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)

# ── AUTO-DETECT: DÙNG PhoBERT NẾU ĐÃ TRAIN, NGƯỢC LẠI XGBoost ──
_phobert_model_path = os.path.join(BASE_DIR, "outputs", "models", "phobert", "best_model.pt")
USE_PHOBERT = os.path.exists(_phobert_model_path)

if USE_PHOBERT:
    # ── CHẾ ĐỘ PhoBERT ──────────────────────────────────────
    import torch
    import torch.nn as nn
    from transformers import AutoTokenizer, AutoModel

    print("⏳ Đang tải PhoBERT model...")

    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    import json
    _cfg_path = os.path.join(BASE_DIR, "outputs", "models", "phobert", "config.json")
    with open(_cfg_path) as f:
        _cfg = json.load(f)
    MAX_LEN = _cfg.get('max_len', 128)

    _tok_path = os.path.join(BASE_DIR, "outputs", "models", "phobert", "tokenizer")
    pho_tokenizer = AutoTokenizer.from_pretrained(_tok_path)

    class PhoBERTClassifier(nn.Module):
        def __init__(self, model_name='vinai/phobert-base', num_classes=3, dropout=0.1):
            super().__init__()
            self.bert    = AutoModel.from_pretrained(model_name)
            self.dropout = nn.Dropout(dropout)
            self.fc      = nn.Linear(self.bert.config.hidden_size, num_classes)
        def forward(self, input_ids, attention_mask):
            out    = self.bert(input_ids=input_ids, attention_mask=attention_mask)
            cls    = self.dropout(out.last_hidden_state[:, 0, :])
            return self.fc(cls)

    pho_model = PhoBERTClassifier().to(DEVICE)
    pho_model.load_state_dict(
        torch.load(_phobert_model_path, map_location=DEVICE))
    pho_model.eval()

    # Đọc threshold tối ưu của PhoBERT (từ step8)
    _thresh_path = os.path.join(BASE_DIR, "outputs", "models", "phobert", "neutral_threshold.txt")
    try:
        NEUTRAL_THRESHOLD = float(open(_thresh_path).read().strip())
    except FileNotFoundError:
        NEUTRAL_THRESHOLD = 0.35

    print(f"✅ PhoBERT sẵn sàng! (device={DEVICE}, threshold={NEUTRAL_THRESHOLD})")

else:
    # ── CHẾ ĐỘ XGBoost + SBERT (fallback) ───────────────────
    from sentence_transformers import SentenceTransformer

    print("⏳ Đang tải XGBoost + SBERT model...")
    _xgb_path = os.path.join(BASE_DIR, "outputs", "models", "xgb_XGB_SMOTE.pkl")
    xgb_model = pickle.load(open(_xgb_path, "rb"))
    sbert     = SentenceTransformer('keepitreal/vietnamese-sbert')

    _thresh_path = os.path.join(BASE_DIR, "outputs", "models", "neutral_threshold.txt")
    try:
        NEUTRAL_THRESHOLD = float(open(_thresh_path).read().strip())
    except FileNotFoundError:
        NEUTRAL_THRESHOLD = 0.36

    print(f"✅ XGBoost+SBERT sẵn sàng! (threshold={NEUTRAL_THRESHOLD})")

LABEL_MAP = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}
LABEL_VI  = {0: 'Tiêu cực', 1: 'Trung lập', 2: 'Tích cực'}
LABEL_EMO = {0: '😞',       1: '😐',        2: '😊'}
LABEL_COLOR = {
    0: '#e74c3c',
    1: '#f39c12',
    2: '#2ecc71',
}

# ── HÀM TIỀN XỬ LÝ ──────────────────────────────────────────
def clean_basic(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'\d+', ' ', text)
    text = re.sub(
        r'[^\w\sàáảãạăắằẳẵặâấầẩẫậđèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵ]',
        ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ── DỰ ĐOÁN ──────────────────────────────────────────────────
def predict(text: str):
    cleaned = clean_basic(text)

    if USE_PHOBERT:
        # ── Inference với PhoBERT ──────────────────────────────
        import torch
        enc = pho_tokenizer(
            cleaned,
            max_length     = MAX_LEN,
            padding        = 'max_length',
            truncation     = True,
            return_tensors = 'pt'
        )
        with torch.no_grad():
            logits = pho_model(
                enc['input_ids'].to(DEVICE),
                enc['attention_mask'].to(DEVICE)
            )
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    else:
        # ── Inference với XGBoost + SBERT ─────────────────────
        embedding = sbert.encode([cleaned], convert_to_numpy=True)
        probs     = xgb_model.predict_proba(embedding)[0]

    # ── THRESHOLD-BASED CLASSIFICATION ───────────────────────
    # Ưu tiên Neutral khi P(Neutral) ≥ NEUTRAL_THRESHOLD
    # Ngưỡng tối ưu từ validation set (step7/step8)
    if probs[1] >= NEUTRAL_THRESHOLD:
        pred_label = 1
    else:
        pred_label = int(np.argmax(probs))

    return {
        'label_en'   : LABEL_MAP[pred_label],
        'label_vi'   : LABEL_VI[pred_label],
        'emoji'      : LABEL_EMO[pred_label],
        'color'      : LABEL_COLOR[pred_label],
        'probs'      : {
            'Tiêu cực (Negative)': round(float(probs[0]) * 100, 1),
            'Trung lập (Neutral)': round(float(probs[1]) * 100, 1),
            'Tích cực (Positive)': round(float(probs[2]) * 100, 1),
        },
        'confidence' : round(float(probs[pred_label]) * 100, 1),
        'cleaned'    : cleaned,
        'model_used' : 'PhoBERT' if USE_PHOBERT else 'XGBoost+SBERT',
    }

# ── HTML TEMPLATE ─────────────────────────────────────────────
HTML = """
<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Phân tích cảm xúc sinh viên</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      font-family: 'Segoe UI', sans-serif;
      background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
      min-height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 20px;
    }

    .container {
      background: rgba(255,255,255,0.05);
      backdrop-filter: blur(10px);
      border: 1px solid rgba(255,255,255,0.1);
      border-radius: 20px;
      padding: 40px;
      width: 100%;
      max-width: 700px;
      box-shadow: 0 20px 60px rgba(0,0,0,0.5);
    }

    .header {
      text-align: center;
      margin-bottom: 35px;
    }

    .header h1 {
      color: #fff;
      font-size: 1.8rem;
      font-weight: 700;
      margin-bottom: 8px;
    }

    .header p {
      color: rgba(255,255,255,0.5);
      font-size: 0.9rem;
    }

    .badge {
      display: inline-block;
      background: rgba(230,126,34,0.2);
      border: 1px solid rgba(230,126,34,0.5);
      color: #e67e22;
      padding: 4px 14px;
      border-radius: 20px;
      font-size: 0.78rem;
      margin-top: 8px;
    }

    .input-area { margin-bottom: 20px; }

    textarea {
      width: 100%;
      padding: 16px;
      background: rgba(255,255,255,0.08);
      border: 1px solid rgba(255,255,255,0.15);
      border-radius: 12px;
      color: #fff;
      font-size: 1rem;
      resize: vertical;
      min-height: 110px;
      outline: none;
      transition: border 0.3s;
      font-family: inherit;
    }

    textarea::placeholder { color: rgba(255,255,255,0.35); }
    textarea:focus { border-color: rgba(100,160,255,0.6); }

    .btn-row {
      display: flex;
      gap: 10px;
      margin-top: 12px;
    }

    button {
      flex: 1;
      padding: 14px;
      border: none;
      border-radius: 12px;
      font-size: 1rem;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.2s;
    }

    #btn-predict {
      background: linear-gradient(135deg, #e67e22, #d35400);
      color: #fff;
    }

    #btn-predict:hover { transform: translateY(-2px); opacity: 0.9; }
    #btn-predict:disabled { opacity: 0.5; cursor: not-allowed; transform: none; }

    #btn-clear {
      background: rgba(255,255,255,0.08);
      color: rgba(255,255,255,0.7);
      border: 1px solid rgba(255,255,255,0.15);
      flex: 0 0 100px;
    }

    #btn-clear:hover { background: rgba(255,255,255,0.15); }

    #result { display: none; margin-top: 28px; }

    .result-card {
      background: rgba(255,255,255,0.06);
      border-radius: 16px;
      padding: 28px;
      border: 1px solid rgba(255,255,255,0.1);
    }

    .main-result {
      display: flex;
      align-items: center;
      gap: 16px;
      margin-bottom: 24px;
    }

    .emoji-big { font-size: 3.5rem; }

    .label-info h2 {
      font-size: 1.6rem;
      font-weight: 700;
      color: #fff;
    }

    .label-info .sub {
      color: rgba(255,255,255,0.55);
      font-size: 0.9rem;
      margin-top: 2px;
    }

    .confidence-badge {
      margin-left: auto;
      text-align: center;
      background: rgba(255,255,255,0.08);
      border-radius: 12px;
      padding: 12px 20px;
    }

    .confidence-badge .pct {
      font-size: 2rem;
      font-weight: 700;
    }

    .confidence-badge .lbl {
      font-size: 0.75rem;
      color: rgba(255,255,255,0.5);
    }

    .prob-section h4 {
      color: rgba(255,255,255,0.7);
      font-size: 0.85rem;
      text-transform: uppercase;
      letter-spacing: 1px;
      margin-bottom: 14px;
    }

    .prob-row {
      display: flex;
      align-items: center;
      gap: 12px;
      margin-bottom: 10px;
    }

    .prob-name {
      color: rgba(255,255,255,0.8);
      font-size: 0.9rem;
      width: 200px;
      flex-shrink: 0;
    }

    .prob-bar-bg {
      flex: 1;
      background: rgba(255,255,255,0.08);
      border-radius: 6px;
      height: 10px;
      overflow: hidden;
    }

    .prob-bar-fill {
      height: 100%;
      border-radius: 6px;
      transition: width 0.8s ease;
    }

    .prob-pct {
      color: #fff;
      font-weight: 600;
      font-size: 0.9rem;
      width: 48px;
      text-align: right;
      flex-shrink: 0;
    }

    .cleaned-text {
      margin-top: 20px;
      padding: 12px 16px;
      background: rgba(255,255,255,0.04);
      border-left: 3px solid rgba(255,255,255,0.2);
      border-radius: 0 8px 8px 0;
    }

    .cleaned-text span {
      color: rgba(255,255,255,0.4);
      font-size: 0.8rem;
    }

    .cleaned-text p {
      color: rgba(255,255,255,0.6);
      font-size: 0.88rem;
      margin-top: 4px;
      font-style: italic;
    }

    /* So sánh model cũ/mới */
    .improve-banner {
      margin-top: 16px;
      padding: 10px 16px;
      background: rgba(230,126,34,0.1);
      border: 1px solid rgba(230,126,34,0.3);
      border-radius: 10px;
      display: flex;
      gap: 16px;
      justify-content: center;
      flex-wrap: wrap;
    }

    .improve-item {
      text-align: center;
      font-size: 0.8rem;
    }

    .improve-item .i-val {
      color: #e67e22;
      font-weight: 700;
      font-size: 0.9rem;
    }

    .improve-item .i-key {
      color: rgba(255,255,255,0.4);
      font-size: 0.72rem;
    }

    #history { margin-top: 28px; }

    #history h4 {
      color: rgba(255,255,255,0.5);
      font-size: 0.8rem;
      text-transform: uppercase;
      letter-spacing: 1px;
      margin-bottom: 10px;
    }

    .history-item {
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 10px 14px;
      background: rgba(255,255,255,0.04);
      border-radius: 10px;
      margin-bottom: 7px;
      cursor: pointer;
      transition: background 0.2s;
    }

    .history-item:hover { background: rgba(255,255,255,0.08); }

    .history-item .h-text {
      flex: 1;
      color: rgba(255,255,255,0.7);
      font-size: 0.88rem;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .history-item .h-label {
      font-size: 0.78rem;
      font-weight: 600;
      padding: 2px 10px;
      border-radius: 20px;
    }

    .loading {
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 10px;
      color: rgba(255,255,255,0.6);
      padding: 20px;
    }

    .spinner {
      width: 22px; height: 22px;
      border: 3px solid rgba(255,255,255,0.15);
      border-top-color: #e67e22;
      border-radius: 50%;
      animation: spin 0.8s linear infinite;
    }

    @keyframes spin { to { transform: rotate(360deg); } }

    .examples { margin-top: 16px; }

    .examples p {
      color: rgba(255,255,255,0.4);
      font-size: 0.8rem;
      margin-bottom: 8px;
    }

    .example-chips {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }

    .chip {
      background: rgba(255,255,255,0.06);
      border: 1px solid rgba(255,255,255,0.12);
      color: rgba(255,255,255,0.65);
      padding: 6px 14px;
      border-radius: 20px;
      font-size: 0.8rem;
      cursor: pointer;
      transition: all 0.2s;
    }

    .chip:hover { background: rgba(255,255,255,0.12); color: #fff; }

    .model-info {
      display: flex;
      gap: 12px;
      margin-top: 16px;
      flex-wrap: wrap;
      justify-content: center;
    }

    .info-chip {
      background: rgba(255,255,255,0.05);
      border: 1px solid rgba(255,255,255,0.1);
      border-radius: 8px;
      padding: 8px 14px;
      text-align: center;
    }

    .info-chip .val {
      color: #fff;
      font-weight: 700;
      font-size: 0.95rem;
    }

    .info-chip .key {
      color: rgba(255,255,255,0.4);
      font-size: 0.72rem;
      margin-top: 2px;
    }

    .info-chip.highlight .val { color: #e67e22; }
  </style>
</head>
<body>
<div class="container">

  <!-- Header -->
  <div class="header">
    <h1>🎓 Phân tích cảm xúc phản hồi sinh viên</h1>
    <p>UIT-VSFC · Vietnamese Students Feedback Classification</p>
      <div class="badge">⚡ Model: {{ model_title }}</div>

    <div class="model-info">
      <div class="info-chip highlight">
        <div class="val">{{ model_acc }}</div>
        <div class="key">Accuracy</div>
      </div>
      <div class="info-chip highlight">
        <div class="val">{{ model_f1_macro }}</div>
        <div class="key">F1-macro</div>
      </div>
      <div class="info-chip highlight">
        <div class="val">{{ model_f1_neu }}</div>
        <div class="key">F1-Neutral</div>
      </div>
      <div class="info-chip">
        <div class="val">{{ model_alg }}</div>
        <div class="key">Thuật toán</div>
      </div>
      <div class="info-chip">
        <div class="val">{{ model_emb }}</div>
        <div class="key">Embedding</div>
      </div>
      <div class="info-chip">
        <div class="val">{{ model_samples }}</div>
        <div class="key">Mẫu train</div>
      </div>
    </div>
  </div>

  <!-- Input -->
  <div class="input-area">
    <textarea id="input-text"
      placeholder="Nhập câu phản hồi của sinh viên về giảng viên hoặc môn học...
Ví dụ: Thầy giảng rất hay và dễ hiểu, em rất thích môn này!"></textarea>

    <div class="examples">
      <p>💡 Gợi ý thử nhanh:</p>
      <div class="example-chips">
        <span class="chip" onclick="setExample(this)">Thầy giảng rất hay và nhiệt tình</span>
        <span class="chip" onclick="setExample(this)">Bài giảng khó hiểu, thiếu ví dụ thực tế</span>
        <span class="chip" onclick="setExample(this)">Môn học bình thường không có gì đặc biệt</span>
        <span class="chip" onclick="setExample(this)">Cô giải thích rõ ràng, dễ theo dõi</span>
        <span class="chip" onclick="setExample(this)">Thầy hay đến muộn và dạy qua loa</span>
        <span class="chip" onclick="setExample(this)">bài tập được giao vào cuối mỗi buổi học</span>
        <span class="chip" onclick="setExample(this)">môn học kéo dài trong mười lăm tuần</span>
      </div>
    </div>

    <div class="btn-row">
      <button id="btn-predict" onclick="predict()">🔍 Phân tích cảm xúc</button>
      <button id="btn-clear"   onclick="clearAll()">🗑 Xóa</button>
    </div>
  </div>

  <!-- Kết quả -->
  <div id="result"></div>

  <!-- Lịch sử -->
  <div id="history" style="display:none">
    <h4>🕐 Lịch sử dự đoán</h4>
    <div id="history-list"></div>
  </div>

</div>

<script>
  let historyData = [];

  function setExample(el) {
    document.getElementById('input-text').value = el.textContent;
  }

  async function predict() {
    const text = document.getElementById('input-text').value.trim();
    if (!text) {
      alert('Vui lòng nhập câu phản hồi!');
      return;
    }

    const btn = document.getElementById('btn-predict');
    btn.disabled = true;
    btn.textContent = '⏳ Đang phân tích...';

    document.getElementById('result').style.display = 'block';
    document.getElementById('result').innerHTML = `
      <div class="loading">
        <div class="spinner"></div>
        <span>Đang phân tích cảm xúc...</span>
      </div>`;

    try {
      const res  = await fetch('/predict', {
        method : 'POST',
        headers: {'Content-Type': 'application/json'},
        body   : JSON.stringify({text})
      });
      const data = await res.json();
      showResult(data, text);
      addHistory(text, data);
    } catch (e) {
      document.getElementById('result').innerHTML =
        '<p style="color:#e74c3c;text-align:center">❌ Lỗi kết nối server!</p>';
    }

    btn.disabled    = false;
    btn.textContent = '🔍 Phân tích cảm xúc';
  }

  function showResult(data, original) {
    const barColors = {
      'Tiêu cực (Negative)': '#e74c3c',
      'Trung lập (Neutral)': '#f39c12',
      'Tích cực (Positive)': '#2ecc71',
    };

    let probsHTML = '';
    for (const [name, pct] of Object.entries(data.probs)) {
      probsHTML += `
        <div class="prob-row">
          <div class="prob-name">${name}</div>
          <div class="prob-bar-bg">
            <div class="prob-bar-fill"
                 style="width:${pct}%; background:${barColors[name]}"></div>
          </div>
          <div class="prob-pct">${pct}%</div>
        </div>`;
    }

    document.getElementById('result').innerHTML = `
      <div class="result-card" style="border-color:${data.color}40">
        <div class="main-result">
          <div class="emoji-big">${data.emoji}</div>
          <div class="label-info">
            <h2 style="color:${data.color}">${data.label_vi}</h2>
            <div class="sub">${data.label_en}</div>
          </div>
          <div class="confidence-badge">
            <div class="pct" style="color:${data.color}">${data.confidence}%</div>
            <div class="lbl">Độ tin cậy</div>
          </div>
        </div>

        <div class="prob-section">
          <h4>📊 Phân phối xác suất — ${data.model_used}</h4>
          ${probsHTML}
        </div>

        <div class="cleaned-text">
          <span>🔧 Câu sau tiền xử lý:</span>
          <p>"${data.cleaned}"</p>
        </div>

        <div class="improve-banner">
          <div class="improve-item">
            <div class="i-val">${data.model_used}</div>
            <div class="i-key">Thuật toán</div>
          </div>
          <div class="improve-item">
            <div class="i-val">{{ model_f1_macro }}</div>
            <div class="i-key">F1-macro</div>
          </div>
          <div class="improve-item">
            <div class="i-val">{{ model_f1_neu }}</div>
            <div class="i-key">F1-Neutral</div>
          </div>
        </div>
      </div>`;
  }

  function addHistory(text, data) {
    // Không thêm trùng liên tiếp
    if (historyData.length > 0 && historyData[0].text === text) return;
    
    historyData.unshift({text, data});
    if (historyData.length > 5) historyData.pop();

    document.getElementById('history').style.display = 'block';
    const list = document.getElementById('history-list');
    list.innerHTML = historyData.map((item, i) => `
      <div class="history-item" onclick="loadHistory(${i})">
        <span>${item.data.emoji}</span>
        <span class="h-text">${item.text}</span>
        <span class="h-label"
              style="color:${item.data.color};
                     background:${item.data.color}22">
          ${item.data.label_vi}
        </span>
      </div>`).join('');
  }

  // Load lại history NHƯNG VẪN GỌI PREDICT ĐỂ UPDATE TRẠNG THÁI (TRÁNH CACHE KHÔNG ĐÚNG)
  function loadHistory(i) {
    const item = historyData[i];
    document.getElementById('input-text').value = item.text;
    predict();
  }

  function clearAll() {
    document.getElementById('input-text').value = '';
    document.getElementById('result').style.display = 'none';
  }

  document.addEventListener('DOMContentLoaded', () => {
    document.getElementById('input-text').addEventListener('keydown', e => {
      if (e.ctrlKey && e.key === 'Enter') predict();
    });
  });
</script>
</body>
</html>
"""

if USE_PHOBERT:
    CFG_UI = {
        "model_title": "PhoBERT (Fine-tuned)",
        "model_acc": "94.10%",
        "model_f1_macro": "85.27%",
        "model_f1_neu": "64.29%",
        "model_alg": "PhoBERT Base",
        "model_emb": "PhoBERT Tokenizer",
        "model_samples": "11,426"
    }
else:
    CFG_UI = {
        "model_title": "XGBoost + SMOTE (Đã cải tiến)",
        "model_acc": "89.58%",
        "model_f1_macro": "74.73%",
        "model_f1_neu": "41.13%",
        "model_alg": "XGBoost",
        "model_emb": "768D (SBERT)",
        "model_samples": "16,929"
    }

@app.route('/')
def index():
    return render_template_string(HTML, **CFG_UI)


@app.route('/predict', methods=['POST'])
def predict_api():
    data = request.get_json()
    text = data.get('text', '')
    if not text.strip():
        return jsonify({'error': 'Câu rỗng'}), 400
    result = predict(text)
    return jsonify(result)

if __name__ == '__main__':
    print("\n" + "=" * 50)
    print("  WEB APP ĐANG CHẠY!")
    print("  Mở trình duyệt: http://127.0.0.1:5000")
    print("=" * 50 + "\n")
    app.run(debug=False, port=5000)
