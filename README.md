# AI Quiz Generator

- `backend/`: API FastAPI, xử lý tài liệu, sinh câu hỏi, chấm điểm
- `frontend/`: giao diện Streamlit, chỉ gọi API
- `training/`: chuẩn bị dữ liệu, fine-tune, đánh giá (Colab)

## Chạy ứng dụng (Windows, Python 3.11)

    py -3.11 -m venv .venv
    .venv\Scripts\activate
    pip install -r backend/requirements.txt -r frontend/requirements.txt

Terminal 1:

    cd backend
    uvicorn app.main:app --reload

Terminal 2 (nhớ activate .venv):

    cd frontend
    streamlit run app.py

Chưa có mô hình thì chạy chế độ demo. Sau khi train, tải thư mục `final` về và
đặt biến trước khi chạy uvicorn (PowerShell): `$env:MODEL_DIR="D:\models\final"`

Test: `pytest backend/tests`. API docs: http://localhost:8000/docs

## Câu hỏi tự luận bằng Gemini

Nhánh tự luận sử dụng SDK chính thức `google-genai`, độc lập với nhánh trắc nghiệm ViT5. Cấu hình `GEMINI_API_KEY` trong môi trường chạy backend (không commit key); tùy chọn đặt `GEMINI_MODEL`, mặc định `gemini-3.8-flash`. Cài dependency bằng lệnh cài requirements ở trên. API gồm `POST /essay/generate` (PDF/TXT; query parameters: count=1..10, difficulty=easy|medium|hard) và `POST /essay/grade`.

PowerShell:

    $env:GEMINI_API_KEY="<YOUR_GEMINI_API_KEY>"
    uvicorn app.main:app --reload

## Train trên Colab (chọn GPU T4)

    from google.colab import drive; drive.mount('/content/drive')
    !pip install -r training/requirements.txt
    !python training/download_data.py
    !python training/prepare_data.py --tokenizer VietAI/vit5-base

Chạy thử trước, rồi mới train thật:

    !python training/train.py --output /content/test_run --limit 200 --epochs 1
    !python training/train.py --output /content/drive/MyDrive/vit5-qg
    !python training/evaluate_model.py --model /content/drive/MyDrive/vit5-qg/final

Nếu train với `--answer-first`, đặt `ANSWER_FIRST=1` cho backend.

## Đánh giá

So sánh pretrained và fine-tuned trên cùng validation:

    python training/evaluate_model.py --model VietAI/vit5-base --out results/pretrained
    python training/evaluate_model.py --model D:\models\final --out results/finetuned

Chỉ chạy một lần cuối: thêm `--data data/processed/test.jsonl --final-test`.

Human evaluation (cần MODEL_DIR, xem training/RUBRIC.md):

    python training/human_eval.py make tai_lieu.pdf
    python training/human_eval.py summary rater1.csv rater2.csv

## Lệnh PowerShell cho dữ liệu và train (train cần GPU)

    pip install -r training/requirements.txt
    python training/download_data.py
    python training/prepare_data.py --tokenizer VietAI/vit5-base
    python training/train.py --output checkpoints/vit5-qg

## Ghi chú

- Chọn thiết bị cho backend: `$env:DEVICE="cpu"` (hoặc `cuda`, `auto`).
- Trên Windows, `pip install torch` cho bản CPU. Muốn train bằng GPU trên máy, cài bản CUDA theo pytorch.org.
- Debug từng metric: `python training/evaluate_model.py --model MODEL --metrics bleu`
