# Kết quả trên tập test TREC (500 câu, 6 nhãn)

Sinh tự động bởi `notebooks/06_compare_results.ipynb` từ `results/predictions/*.json`.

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
