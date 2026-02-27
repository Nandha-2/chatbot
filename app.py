"""
VERITY — Fake News Detection Backend
Loads New_Bert_model.pth and serves predictions to the frontend.

Install:
    pip install flask flask-cors transformers torch

Run:
    python app.py
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import re
from transformers import BertTokenizer, BertForSequenceClassification
import torch.nn.functional as F

# ── Config ────────────────────────────────────────────────────
MODEL_PATH  = "New_Bert_model.pth"   # path to your saved state_dict
MAX_LENGTH  = 256
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Load model & tokenizer ────────────────────────────────────
print("Loading tokenizer…")
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

print("Loading model…")
model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=2
)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()
print(f"Model ready on {DEVICE}")

# ── Text cleaning (mirrors your notebook) ─────────────────────
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z ]", "", text)
    return text

# ── Flask app ─────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)   # allow the HTML frontend (any origin) to call this


@app.route("/predict", methods=["POST"])
def predict():
    body = request.get_json(force=True)
    text = body.get("text", "").strip()

    if not text:
        return jsonify({"error": "No text provided"}), 400

    # pre-process exactly as training
    cleaned = clean_text(text)

    enc = tokenizer(
        cleaned,
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    input_ids      = enc["input_ids"].to(DEVICE)
    attention_mask = enc["attention_mask"].to(DEVICE)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits  = outputs.logits                    # shape [1, 2]
        probs   = F.softmax(logits, dim=1)[0]       # [p_fake, p_real]

    p_fake = probs[0].item() * 100
    p_real = probs[1].item() * 100

    # label 0 = Fake, 1 = Real  (matches your notebook)
    if max(p_fake, p_real) < 60:
        label = "UNCERTAIN"
        confidence = max(p_fake, p_real)
    elif p_fake > p_real:
        label = "FAKE"
        confidence = p_fake
    else:
        label = "REAL"
        confidence = p_real

    return jsonify({
        "label":      label,
        "confidence": round(confidence, 1),
        "prob_fake":  round(p_fake, 1),
        "prob_real":  round(p_real, 1),
        "message":    f"BERT classified this as {label} with {confidence:.1f}% confidence.",
        "analysis":   (
            f"The model assigned {p_real:.1f}% probability to REAL and "
            f"{p_fake:.1f}% to FAKE. "
            f"{'High confidence detection.' if confidence > 80 else 'Moderate confidence — treat with caution.'}"
        ),
        # Optional: add your own signal tags here
        "signals": []
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "device": str(DEVICE)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
