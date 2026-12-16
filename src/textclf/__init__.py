"""textclf — so sánh các phương pháp phân loại văn bản trên TREC.

Các module:
- ``config``      : đường dẫn, danh sách nhãn, mô tả nhãn
- ``data``        : đọc TREC, chia train/val/test, chọn ví dụ few-shot
- ``evaluation``  : metric thống nhất, lưu/đọc dự đoán của từng phương pháp
- ``plotting``    : biểu đồ dùng chung
- ``classical``   : (1) ML truyền thống — BoW/TF-IDF + NB/LR/SVM
- ``llm_api``     : (2) API LLM (Claude, server tương thích OpenAI) và decision model (TypeSafe)
- ``open_models`` : (3) mô hình mở — embedding + LR, NLI zero-shot, LLM mở chạy local
- ``finetune``    : (4) fine-tune BERT / SLM (có LoRA)
"""

from .config import LABELS

__all__ = ["LABELS"]
