from flask import Flask, request, jsonify, render_template
import tensorflow as tf
import pickle
import json
import numpy as np
import re

# --- Thay đổi đường dẫn tới các file mô hình của bạn nếu cần ---
MODEL_PATH = r'D:\cac_bai_tap\NGTN\demo\model\best_model.keras'
TOKENIZER_PATH = r'D:\cac_bai_tap\NGTN\demo\model\tokenizer.json'
LABEL_ENCODER_PATH = r'D:\cac_bai_tap\NGTN\demo\model\label_encoder.pkl'

# Tải các mô hình và thành phần
model = tf.keras.models.load_model(MODEL_PATH)

with open(TOKENIZER_PATH, 'r', encoding='utf-8') as f:
    tokenizer_json = f.read()
tokenizer = tf.keras.preprocessing.text.tokenizer_from_json(tokenizer_json)

with open(LABEL_ENCODER_PATH, 'rb') as f:
    label_encoder = pickle.load(f)

app = Flask(__name__)

# Mapping mã sang tên ngôn ngữ
LANGUAGE_LABELS = {
    'ar': 'Arabic', 'bg': 'Bulgarian', 'de': 'German', 'el': 'Greek', 
    'en': 'English', 'es': 'Spanish', 'fr': 'French', 'hi': 'Hindi', 
    'it': 'Italian', 'ja': 'Japanese', 'nl': 'Dutch', 'pl': 'Polish', 
    'pt': 'Portuguese', 'ru': 'Russian', 'sw': 'Swahili', 'th': 'Thai', 
    'tr': 'Turkish', 'ur': 'Urdu', 'vi': 'Vietnamese', 'zh': 'Chinese'
}

# ==========================================================
# HÀM LÀM SẠCH VĂN BẢN (ĐÃ CẬP NHẬT)
# ==========================================================
def clean_text(text):
    """Hàm này làm sạch văn bản và GIỮ LẠI KÝ TỰ CÓ DẤU."""
    text = str(text).lower()
    text = re.sub(r'[\d+!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~]', '', text)
    text = text.strip()
    return text

def predict_with_lstm(text):
    cleaned_text = clean_text(text)
    seq = tokenizer.texts_to_sequences([cleaned_text])
    maxlen = model.input_shape[1]
    padded = tf.keras.preprocessing.sequence.pad_sequences(seq, maxlen=maxlen)
    pred = model.predict(padded)
    pred_label_idx = np.argmax(pred, axis=1)[0]
    pred_label_code = label_encoder.inverse_transform([pred_label_idx])[0]
    return pred_label_code

def get_language_name_from_code(code):
    return LANGUAGE_LABELS.get(code, code)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    text_to_predict = data.get('text', '')

    if not text_to_predict:
        return jsonify({'language': 'Vui lòng nhập văn bản', 'code': ''})

    predicted_language_code = predict_with_lstm(text_to_predict)
    predicted_language_name = get_language_name_from_code(predicted_language_code)

    return jsonify({
        'language': predicted_language_name,
        'code': predicted_language_code
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)