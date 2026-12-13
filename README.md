# Nhận diện Ngôn ngữ

Dự án sử dụng học máy và học sâu để dự đoán ngôn ngữ của một đoạn văn bản. Giao diện web được xây dựng bằng Flask; mô hình hiện đang được phục vụ là LSTM.

Repository gồm hai notebook huấn luyện mô hình bằng tập dữ liệu `papluca/language-identification` trên Hugging Face:

- **LSTM**: mô hình Embedding + LSTM.
- **Naive Bayes**: mô hình TF-IDF + Multinomial Naive Bayes.

Kết quả thử nghiệm đã lưu trong notebook: LSTM đạt **95.39%** độ chính xác trên tập test và Naive Bayes đạt **92.62%**.

## Tính năng

- Nhận diện ngôn ngữ từ văn bản nhập trực tiếp.
- Giao diện web đơn giản bằng HTML/CSS/JavaScript.
- API dự đoán JSON tại `/predict`.
- Hỗ trợ 20 mã ngôn ngữ trong phần ánh xạ của ứng dụng:
  `ar`, `bg`, `de`, `el`, `en`, `es`, `fr`, `hi`, `it`, `ja`, `nl`, `pl`, `pt`, `ru`, `sw`, `th`, `tr`, `ur`, `vi`, `zh`.

## Cấu trúc dự án

```text
project_NLP/
├── app.py                         # Flask app và endpoint /predict
├── templates/
│   └── index.html                 # Giao diện người dùng
├── model/
│   ├── LSTM/
│   │   ├── best_model.keras       # Mô hình LSTM đã huấn luyện
│   │   ├── tokenizer.json         # Tokenizer của mô hình
│   │   └── label_encoder.pkl      # Label encoder
│   └── Naive Bayes/
│       ├── naive_bayes_model.pkl
│       └── tfidf_vectorizer.pkl
├── notebook/
│   ├── NGTN_LSTM.ipynb
│   └── NGTN_Naive_Bayes.ipynb
└── requirements.txt
```

## Yêu cầu môi trường

- Python 3.10 trở lên
- `pip`
- `TensorFlow`
- Các thư viện trong `requirements.txt`

## Cài đặt

```bash
git clone https://github.com/hungbeo2235/project_NLP.git
cd project_NLP

python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Trên Windows, kích hoạt môi trường ảo bằng:

```powershell
.venv\Scripts\Activate.ps1
```

## Cấu hình mô hình

Ứng dụng hiện đang đọc ba đường dẫn tuyệt đối của môi trường Windows được khai báo trong `app.py`:

```python
MODEL_PATH = r'D:\cac_bai_tap\NGTN\demo\model\best_model.keras'
TOKENIZER_PATH = r'D:\cac_bai_tap\NGTN\demo\model\tokenizer.json'
LABEL_ENCODER_PATH = r'D:\cac_bai_tap\NGTN\demo\model\label_encoder.pkl'
```

Trước khi chạy trên máy hoặc môi trường hiện tại, hãy đổi các giá trị này thành đường dẫn tương ứng trong repository:

```python
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / 'model' / 'LSTM' / 'best_model.keras'
TOKENIZER_PATH = BASE_DIR / 'model' / 'LSTM' / 'tokenizer.json'
LABEL_ENCODER_PATH = BASE_DIR / 'model' / 'LSTM' / 'label_encoder.pkl'
```

## Chạy ứng dụng

Sau khi cập nhật đường dẫn mô hình:

```bash
python app.py
```

Mở trình duyệt tại: `http://127.0.0.1:5000`

## API

### `POST /predict`

Nhận một chuỗi văn bản và trả về mã ngôn ngữ cùng tên ngôn ngữ.

Ví dụ:

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"The weather is wonderful today"}'
```

Phản hồi:

```json
{
  "language": "English",
  "code": "en"
}
```

Nếu không gửi văn bản, API trả về:

```json
{
  "language": "Vui lòng nhập văn bản",
  "code": ""
}
```

## Huấn luyện lại mô hình

Mở và chạy các notebook trong thư mục `notebook/` bằng Jupyter hoặc Google Colab:

- `NGTN_LSTM.ipynb`: tiền xử lý văn bản, huấn luyện LSTM, đánh giá và lưu mô hình.
- `NGTN_Naive_Bayes.ipynb`: vector hóa TF-IDF, huấn luyện Naive Bayes, đánh giá và lưu mô hình.

Các notebook tải dữ liệu `papluca/language-identification` từ Hugging Face và cần kết nối internet khi chạy lần đầu.
