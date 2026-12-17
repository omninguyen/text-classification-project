# Phân loại văn bản: so sánh 4 hướng tiếp cận trên bộ dữ liệu TREC

[![CI](https://github.com/omninguyen/text-classification-project/actions/workflows/ci.yml/badge.svg)](https://github.com/omninguyen/text-classification-project/actions/workflows/ci.yml)

Bài toán: phân loại **câu hỏi tiếng Anh** vào 6 loại câu trả lời của TREC
(**ABBR, DESC, ENTY, HUM, LOC, NUM**). Train 5452 câu (tách 10% làm validation), test chuẩn 500 câu.

| # | Hướng tiếp cận | Notebook | Mã nguồn |
|---|---|---|---|
| 1 | Học máy truyền thống: BoW/TF-IDF + Naive Bayes / Logistic Regression / Linear SVM (GridSearchCV) | [`01_classical_ml`](notebooks/01_classical_ml.ipynb) | [`classical.py`](src/textclf/classical.py) |
| 2 | API của LLM (Claude, server tương thích OpenAI) và Decision model (TypeSafe `jev`) | [`02_llm_api`](notebooks/02_llm_api.ipynb) | [`llm_api.py`](src/textclf/llm_api.py) |
| 3 | Mô hình mở: embedding + LR, NLI zero-shot, LLM mở Qwen2.5 chạy local (zero/few-shot) | [`03_open_models`](notebooks/03_open_models.ipynb) | [`open_models.py`](src/textclf/open_models.py) |
| 4 | Fine-tune BERT (DistilBERT, BERT-base) và SLM (Qwen2.5-0.5B + LoRA) | [`04_finetune_bert`](notebooks/04_finetune_bert.ipynb), [`05_finetune_slm`](notebooks/05_finetune_slm.ipynb) | [`finetune.py`](src/textclf/finetune.py) |
| — | So sánh tất cả phương pháp | [`06_compare_results`](notebooks/06_compare_results.ipynb) | [`evaluation.py`](src/textclf/evaluation.py) |

📄 **Báo cáo đầy đủ (checklist + phân tích):** [`reports/BAO_CAO.md`](reports/BAO_CAO.md)

## Kết quả chính

Accuracy và macro-F1 trên 500 câu test, xếp theo accuracy.

| # | Nhóm | Phương pháp | Accuracy | Macro-F1 | Huấn luyện | Suy luận (ms/câu) | Tham số học |
|---|---|---|---|---|---|---|---|
| 1 | 4. Fine-tune BERT / SLM | Qwen2.5-0.5B + LoRA (SLM) | 0.978 | 0.972 | 15.5 phút | 9.40 | 2.2M |
| 2 | 4. Fine-tune BERT / SLM | BERT-base fine-tune | 0.974 | 0.969 | 13.0 phút | 9.21 | 109.5M |
| 3 | 4. Fine-tune BERT / SLM | DistilBERT fine-tune | 0.972 | 0.976 | 8.9 phút | 4.88 | 67.0M |
| 4 | 2. API LLM / Decision model | Qwen-27B few-shot (API) | 0.948 | 0.932 | — | 1564.78 | — |
| 5 | 3. Mô hình mở (không fine-tune) | BGE-base embedding + LR | 0.940 | 0.929 | 80.5 s | 11.97 | 5K |
| 6 | 2. API LLM / Decision model | Qwen-27B zero-shot (API) | 0.926 | 0.902 | — | 1187.26 | 0 (zero-shot) |
| 7 | 1. Truyền thống | TF-IDF + Linear SVM | 0.902 | 0.897 | 0.3 s | 0.01 | 185K |
| 8 | 1. Truyền thống | TF-IDF + Logistic Regression | 0.896 | 0.891 | 6.2 s | 0.01 | 185K |
| 9 | 3. Mô hình mở (không fine-tune) | MiniLM-L6 embedding + LR | 0.894 | 0.883 | 33.8 s | 1.27 | 2K |
| 10 | 1. Truyền thống | TF-IDF từ + ký tự + Linear SVM | 0.892 | 0.886 | 0.9 s | 0.05 | 462K |
| 11 | 1. Truyền thống | BoW + Multinomial NB | 0.852 | 0.838 | 0.2 s | 0.01 | 352K |
| 12 | 3. Mô hình mở (không fine-tune) | Qwen2.5-3B-Instruct few-shot (local) | 0.820 | 0.853 | — | 308.61 | 0 |
| 13 | 3. Mô hình mở (không fine-tune) | Qwen2.5-3B-Instruct zero-shot (local) | 0.768 | 0.787 | — | 333.10 | 0 (zero-shot) |
| 14 | 3. Mô hình mở (không fine-tune) | Qwen2.5-1.5B-Instruct few-shot (local) | 0.750 | 0.725 | — | 200.91 | 0 |
| 15 | 3. Mô hình mở (không fine-tune) | Qwen2.5-1.5B-Instruct zero-shot (local) | 0.602 | 0.567 | — | 197.05 | 0 (zero-shot) |
| 16 | 3. Mô hình mở (không fine-tune) | BART-large-MNLI zero-shot (NLI) | 0.586 | 0.631 | — | 465.57 | 0 (zero-shot) |

Bảng do notebook 06 sinh ra ([`results/summary.md`](results/summary.md)). Các mô hình chạy trên CPU 4 nhân, không GPU.
Phần API (hướng 2) gọi Qwen-27B trên server của Khoa CNTT. Thời gian của dòng API là độ trễ mỗi request qua mạng.
Cả 2 × 500 câu tốn khoảng $0.23. Claude và TypeSafe chưa chạy vì không có key
(xem [báo cáo, mục 3.2](reports/BAO_CAO.md#32-api-của-llm--decision-model-notebook-02)).

![So sánh](results/figures/comparison.png)

## Cấu trúc thư mục

```
├── .github/workflows/ci.yml   # CI: lint, kiểm tra notebook, pytest
├── data/trec/                 # dữ liệu TREC gốc (train_5500.label, TREC_10.label)
├── src/textclf/               # thư viện dùng chung cho mọi notebook
│   ├── config.py              # nhãn, mô tả nhãn, đường dẫn, seed
│   ├── data.py                # đọc TREC, chia train/val/test, chọn ví dụ few-shot
│   ├── prompts.py             # system prompt + few-shot dùng chung cho mọi LLM
│   ├── classical.py           # (1) BoW/TF-IDF + NB/LR/SVM
│   ├── llm_api.py             # (2) Claude / OpenAI-compatible / TypeSafe decision model
│   ├── open_models.py         # (3) embedding + LR, NLI zero-shot, LLM mở chạy local
│   ├── finetune.py            # (4) fine-tune BERT / SLM (LoRA)
│   ├── evaluation.py          # metric thống nhất, lưu/đọc dự đoán, kiểm định thống kê
│   └── plotting.py            # biểu đồ
├── notebooks/                 # 01 → 06, đã chạy sẵn kèm output
├── results/
│   ├── predictions/*.json     # dự đoán trên 500 câu test của từng phương pháp
│   ├── metrics.csv, summary.md
│   └── figures/*.png
├── reports/BAO_CAO.md         # báo cáo + checklist
├── scripts/run_all.sh         # chạy lại toàn bộ notebook
├── scripts/clean_notebooks.py # dọn metadata notebook trước khi commit
└── tests/                     # pytest (dữ liệu, metric, prompt, client API với server giả lập)
```

## Cài đặt

Yêu cầu Python ≥ 3.10.

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
pip install -e .
```

Mô hình mở được tải tự động từ HuggingFace ở lần chạy đầu (~10 GB cho tất cả, phần lớn là Qwen2.5-3B).

## Chạy

Chạy các notebook theo thứ tự 01 → 06 (mỗi notebook ghi dự đoán vào `results/predictions/`, notebook 06 tổng hợp),
hoặc chạy tất cả một lần (khoảng 1 giờ trên CPU 4 nhân, chưa tính thời gian tải mô hình):

```bash
bash scripts/run_all.sh
```

Chạy kiểm thử:

```bash
pytest
```

### CI (GitHub Actions)

Workflow [`ci.yml`](.github/workflows/ci.yml) gồm hai job:

- **Lint & notebooks:** `ruff check`, kiểm tra notebook hợp lệ và đã được dọn bằng `scripts/clean_notebooks.py`.
- **Test:** `pytest` trên Python 3.10 và 3.13. Job này chỉ cài [`requirements-ci.txt`](requirements-ci.txt), không cần torch hay key API.

Workflow chạy trong hai trường hợp:

- **Tự động:** khi merge PR (hoặc push) vào `main` có thay đổi trong `src/`, `tests/`, `scripts/`, `notebooks/`,
  `pyproject.toml`, `requirements*.txt` hoặc chính file workflow. Nếu chỉ sửa báo cáo, README hay kết quả thì CI không chạy.
- **Thủ công:** vào tab **Actions → CI → Run workflow**, chọn nhánh rồi bấm chạy.

### API key (chỉ cần cho notebook 02)

Sao chép `.env.example` thành `.env` rồi điền key cần dùng (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY` +
`OPENAI_BASE_URL`, `TYPESAFE_API_KEY`). Thiếu key nào thì cấu hình đó được bỏ qua, notebook vẫn chạy hết.

Để không vượt hạn mức của server, `UsageLimiter` giới hạn request đồng thời, request/phút, token/phút và
tổng token mỗi lượt chạy. Gặp lỗi hết hạn mức hoặc sai key thì notebook dừng ngay và không lưu kết quả thiếu.
Câu trả lời được cache trong `logs/`, nên chạy lại không tốn thêm.

## Dữ liệu

TREC Question Classification — X. Li & D. Roth, *Learning Question Classifiers*, COLING 2002.
Nguồn: <https://cogcomp.seas.upenn.edu/Data/QA/QC/>. Hướng dẫn tham khảo:
<https://github.com/ntson2002/demo-text-classification>.
