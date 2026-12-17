# Báo cáo: Phân loại văn bản trên TREC bằng 4 hướng tiếp cận

## Tóm tắt

Bài toán là phân loại **câu hỏi tiếng Anh** của bộ dữ liệu **TREC** vào 6 loại câu trả lời: ABBR, DESC, ENTY, HUM,
LOC, NUM. Dự án làm cả 4 hướng mà đề bài yêu cầu. Mọi phương pháp dùng chung một cách chia dữ liệu, một prompt, một
bộ ví dụ few-shot và một hàm tính metric. Tất cả được đánh giá trên cùng **500 câu test chuẩn**.

**Kết quả chính** (accuracy / macro-F1 trên test, CPU 4 nhân):

- **Fine-tune cho kết quả tốt nhất.** Qwen2.5-0.5B + LoRA đạt **0.978 / 0.972**, BERT-base đạt 0.974 / 0.969,
  DistilBERT đạt 0.972 / 0.976. Chênh lệch giữa 3 mô hình này **không có ý nghĩa thống kê** (McNemar p ≥ 0.5).
  DistilBERT học nhanh nhất (8.9 phút) và suy luận nhanh nhất trong nhóm (4.9 ms/câu).
- **Mô hình mở không fine-tune:** embedding BGE-base + Logistic Regression đạt **0.940**. Encoder được giữ nguyên,
  chỉ học một bộ phân loại tuyến tính, tổng thời gian dưới 1.5 phút.
- **Phương pháp truyền thống:** TF-IDF + Linear SVM đạt **0.902**. Huấn luyện dưới 1 giây và suy luận khoảng 0.01
  ms/câu, nhanh hơn các mô hình fine-tune khoảng 500–900 lần.
- **API LLM:** Qwen-27B trên server của Khoa CNTT, cùng prompt, đạt **0.948 / 0.932** khi few-shot (18 ví dụ) và
  0.926 / 0.902 khi zero-shot. Không cần huấn luyện, ngang BGE + LR, nhưng vẫn kém nhóm fine-tune có ý nghĩa thống kê
  (p < 0.05). Cả 2 × 500 câu tốn khoảng $0.23. Claude và TypeSafe có code và test, nhưng chưa chạy vì không có key.
- **LLM mở cỡ nhỏ dùng prompt (chạy local)** kém hơn cả TF-IDF: Qwen2.5-3B few-shot đạt 0.820, bản 1.5B zero-shot
  đạt 0.602. NLI zero-shot (BART-MNLI) chỉ đạt 0.586.

---

## 1. Checklist các yêu cầu

| # | Yêu cầu | Trạng thái | Đã làm | Ở đâu |
|---|---|---|---|---|
| 1 | Huấn luyện mô hình phân loại bằng **phương pháp truyền thống** | ✅ Đã chạy | BoW / TF-IDF (n-gram từ, n-gram ký tự) + Multinomial NB, Logistic Regression, Linear SVM. Chọn siêu tham số bằng GridSearchCV 5-fold, có kiểm tra trên validation. | [`01_classical_ml.ipynb`](../notebooks/01_classical_ml.ipynb), [`classical.py`](../src/textclf/classical.py) |
| 2 | Dùng **API của LLM / Decision model** để phân loại | ✅ Đã chạy với **Qwen-27B** (server Khoa CNTT). ⚠️ Claude và TypeSafe chưa chạy (không có key) | 3 client: Claude (Anthropic SDK, structured output JSON schema, fallback phía server), server tương thích OpenAI (server Khoa, OpenAI, vLLM…), Decision model TypeSafe `jev` (câu hỏi `choice`). Có zero-shot và few-shot, chống vượt hạn mức, cache, ghi log từng request, xử lý lỗi. Kiểm thử bằng server HTTP giả lập (pytest). | [`02_llm_api.ipynb`](../notebooks/02_llm_api.ipynb), [`llm_api.py`](../src/textclf/llm_api.py), [`prompts.py`](../src/textclf/prompts.py), [`tests/test_llm_api.py`](../tests/test_llm_api.py) |
| 3 | Dùng **mô hình mở** để phân loại | ✅ Đã chạy | (a) Embedding câu (MiniLM-L6, BGE-base) + Logistic Regression. (b) NLI zero-shot (BART-large-MNLI). (c) LLM mở Qwen2.5-Instruct 1.5B và 3B chạy local, zero-shot và few-shot, cùng prompt với phần API. | [`03_open_models.ipynb`](../notebooks/03_open_models.ipynb), [`open_models.py`](../src/textclf/open_models.py) |
| 4 | **Huấn luyện** mô hình dựa trên **BERT** hoặc **SLM** | ✅ Đã chạy cả hai | Fine-tune toàn bộ DistilBERT và BERT-base. Fine-tune SLM Qwen2.5-0.5B bằng LoRA. Chọn checkpoint theo validation, **không** theo test. | [`04_finetune_bert.ipynb`](../notebooks/04_finetune_bert.ipynb), [`05_finetune_slm.ipynb`](../notebooks/05_finetune_slm.ipynb), [`finetune.py`](../src/textclf/finetune.py) |
| — | Dữ liệu: TREC hoặc bộ phân loại đơn giản | ✅ | TREC (Li & Roth 2002), 6 nhãn thô. | [`data/trec/`](../data/trec), [`data.py`](../src/textclf/data.py) |
| Đầu ra | **Mã nguồn sạch** | ✅ | Gói Python `textclf` (src layout, có docstring và type hint), cấu hình tập trung trong `config.py`, không có key trong code, `pytest` 24 test. CI GitHub Actions (ruff, kiểm tra notebook, pytest trên Python 3.10/3.13) tự chạy khi merge vào `main` hoặc chạy tay. | [`src/textclf/`](../src/textclf), [`tests/`](../tests), [`ci.yml`](../.github/workflows/ci.yml) |
| Đầu ra | **Jupyter notebook sạch** | ✅ | 6 notebook chạy được từ đầu đến cuối theo thứ tự, đã lưu output, không có đường dẫn tuyệt đối hay cảnh báo thừa, metadata đã dọn bằng `scripts/clean_notebooks.py`. | [`notebooks/`](../notebooks) |
| Đầu ra | **Báo cáo** việc đã làm + **so sánh các phương pháp** | ✅ | Tài liệu này, cùng bảng và hình do notebook 06 sinh tự động. | [`06_compare_results.ipynb`](../notebooks/06_compare_results.ipynb), [`results/`](../results) |

---

## 2. Dữ liệu và thiết lập thí nghiệm

**Dữ liệu.** Dùng file `train_5500.label` (5452 câu) và `TREC_10.label` (500 câu test chuẩn) lấy từ repo tham khảo.
Chỉ dùng nhãn thô (6 lớp). Nhãn chi tiết (50 lớp) vẫn được đọc vào cột `fine_label` nhưng không dùng. File train có một
byte lỗi (`0xF0` trong câu về "sister city"), được thay bằng khoảng trắng khi đọc.

| | ABBR | DESC | ENTY | HUM | LOC | NUM | Tổng |
|---|---|---|---|---|---|---|---|
| train | 77 | 1046 | 1125 | 1101 | 751 | 806 | 4906 |
| validation | 9 | 116 | 125 | 122 | 84 | 90 | 546 |
| test | 9 | 138 | 94 | 65 | 81 | 113 | 500 |

- **Chia tập.** Tách 10% của train thành validation, có phân tầng theo nhãn, seed 42. Validation dùng để chọn siêu
  tham số, chọn epoch và chọn prompt. **Tập test chỉ dùng để báo cáo kết quả cuối.**
- **Lệch phân phối.** Test có tỉ lệ DESC và NUM cao hơn train, còn HUM và ENTY thấp hơn. ABBR chỉ có 9 câu, nên
  macro-F1 dao động mạnh theo vài câu ABBR.
- **Metric.** Accuracy (thước đo chính, giống các bài báo về TREC), macro-F1 (các lớp có trọng số như nhau) và
  weighted-F1. Một câu trả lời không thuộc 6 nhãn được tính là sai.
- **Công bằng giữa các phương pháp.** Mọi LLM (qua API hay chạy local) dùng **cùng system prompt**
  ([`prompts.py`](../src/textclf/prompts.py)) và **cùng 18 ví dụ few-shot** (3 ví dụ mỗi nhãn, lấy từ train, seed 42).
  Mọi kết quả được lưu ở cùng một định dạng JSON ([`results/predictions/`](../results/predictions)) và notebook 06
  tính lại metric bằng cùng một hàm.
- **Phần cứng.** CPU 4 nhân, 15 GB RAM, **không GPU**. Thời gian huấn luyện và suy luận trong báo cáo đo trên máy này.
  Trên GPU, các phương pháp dùng mạng nơ-ron sẽ nhanh hơn nhiều lần.
- **Phần mềm.** Python 3.13, scikit-learn 1.10, PyTorch 2.15, transformers 5.27, peft 0.22,
  sentence-transformers 6.3.

---

## 3. Chi tiết từng hướng tiếp cận

### 3.1 Phương pháp truyền thống (notebook 01)

Mỗi phương pháp là một `sklearn.Pipeline` gồm bước vector hoá và bộ phân loại. Tham số được chọn bằng GridSearchCV
5-fold (StratifiedKFold, tối ưu accuracy) trên tập train. Tokenizer giữ cả token 1 ký tự và **không bỏ stop-word**, vì
với câu hỏi thì các từ như *who, when, how many* mang thông tin quan trọng nhất. TF-IDF dùng `sublinear_tf`.

| Phương pháp | Lưới tìm kiếm | Tham số chọn được | CV acc | Val acc |
|---|---|---|---|---|
| BoW + Multinomial NB | n-gram (1,1)/(1,2)/(1,3); α ∈ {0.05, 0.1, 0.3, 1} | n-gram (1,3), α = 0.3 | 0.818 | 0.810 |
| TF-IDF + Logistic Regression | n-gram (1,1)/(1,2)/(1,3); C ∈ {10, 30, 100, 300} | n-gram (1,2), C = 300 | 0.856 | 0.854 |
| TF-IDF + Linear SVM | n-gram (1,1)/(1,2)/(1,3); C ∈ {0.3, 1, 3, 10, 30} | n-gram (1,2), C = 10 | 0.868 | 0.857 |
| TF-IDF từ (1,2) + ký tự (char_wb) + Linear SVM | char n-gram (2,4)/(2,5); C ∈ {0.3, 1, 3} | char (2,5), C = 1 | 0.864 | 0.857 |

Mô hình được chọn theo CV là **TF-IDF + Linear SVM**. Notebook cũng in các n-gram có trọng số cao nhất của mỗi lớp, và
chúng đúng với trực giác: *stand for* → ABBR, *how many* → NUM, *why / how do* → DESC, *who* → HUM, *where* → LOC.

### 3.2 API của LLM / Decision model (notebook 02)

| Client | Cách gọi | Cấu hình |
|---|---|---|
| `ClaudeClassifier` | Anthropic Python SDK, `beta.messages.create` | Model mặc định `claude-opus-5-5`. System prompt dùng chung; ví dụ few-shot là các cặp user/assistant. `output_config.format` là JSON schema với `label` là enum 6 nhãn, nên câu trả lời luôn đúng định dạng. `effort: "low"` vì đây là tác vụ đơn giản. Bật `fallbacks: "default"` (beta `server-side-fallback-2026-07-01`): nếu bộ lọc an toàn từ chối, API tự chạy lại bằng model dự phòng. Tắt bằng `use_fallbacks=False`. |
| `OpenAICompatibleClassifier` | OpenAI Python SDK, `chat.completions` | Dùng cho OpenAI hoặc mọi server tương thích (vLLM, Ollama, LM Studio…) qua `OPENAI_BASE_URL`. `response_format` là JSON schema, `temperature = 0`. |
| `TypeSafeDecisionClassifier` | `POST /v1/systemone` (requests) | Decision model `jev-latest` của TypeSafe, giống repo tham khảo. Câu hỏi dạng `choice`, 6 lựa chọn kèm mô tả từng nhãn. |

Các điểm chung trong [`llm_api.py`](../src/textclf/llm_api.py):

- Gọi song song bằng `ThreadPoolExecutor`. SDK của Anthropic và OpenAI tự retry khi gặp lỗi 429 hoặc 5xx. Client
  TypeSafe không retry.
- **Chống vượt hạn mức** (`UsageLimiter`):
  - Giới hạn số request đồng thời, request/phút và token/phút phía client.
  - Đặt trần token cho cả lượt chạy, kiểm tra trước khi gửi từng request.
  - Gặp lỗi hết hạn mức hoặc sai key (HTTP 401/402/403, hoặc 429 sau khi đã thử lại), hoặc nhiều lỗi liên tiếp,
    thì dừng cả lượt chạy và không lưu kết quả thiếu.
  - Cache câu trả lời theo nội dung request, nên chạy lại notebook không tốn thêm.
  - Mỗi cấu hình được chạy thử trên 20 câu validation trước khi chạy 500 câu test.
- Mỗi request được ghi vào một file log JSONL trong `logs/`, gồm câu hỏi, nhãn, câu trả lời thô, số token, độ trễ và
  lỗi (nếu có).
- Lỗi được ghi lại thay vì làm dừng cả lần chạy. Câu bị lỗi được tính là **sai**, và số câu lỗi được ghi vào kết quả.
- Key chỉ đọc từ biến môi trường hoặc file `.env` (đã có trong `.gitignore`). Thiếu key thì cấu hình đó được bỏ qua.

**Đã chạy: Qwen-27B trên server của Khoa CNTT** (`https://api-fit.hcmus.edu.vn/v1`, tương thích OpenAI, header của
server cho biết model thật là Qwen3.8-27B). Server có hạn mức $5 mỗi khung 5 giờ, $40 mỗi tuần, 300 request/phút,
300000 token/phút và 8 request đồng thời. Notebook đặt giới hạn phía client khoảng 2/3 các mức này và trần 800000 token.

| Bước | Request | Token (vào + ra) | Chi phí |
|---|---|---|---|
| Chạy thử 20 câu validation × 2 cấu hình | 40 | 22934 | $0.009 |
| Zero-shot, 500 câu test | 500 | 142122 + 5751 | $0.063 |
| Few-shot (18 ví dụ), 500 câu test | 500 | 419622 + 3670 | $0.172 |

Không có request nào lỗi. Model không trả phần reasoning, mỗi câu trả lời chỉ khoảng 8–12 token. Chi phí lấy từ
header `x-litellm-response-cost` mà server trả về cho từng request.

**Chưa chạy: Claude và TypeSafe** (không có key). Báo cáo không có, và cũng không tự bịa, số liệu cho 2 client này.
Để chắc code chạy được khi có key, đã kiểm thử như sau:

1. **`tests/test_llm_api.py`.** Dựng một server HTTP giả lập trên máy, đóng vai cả 3 API, rồi kiểm tra từng client:
   gửi đúng endpoint, đúng header (`anthropic-beta`, `Authorization`), đúng body (system prompt, thứ tự vai trò của các
   ví dụ few-shot, JSON schema, `fallbacks`), đọc đúng câu trả lời, và ghi lỗi thay vì làm hỏng cả lần chạy.
2. **Chạy hết notebook 02 với server giả lập.** Trỏ `ANTHROPIC_BASE_URL`, `OPENAI_BASE_URL` và `TYPESAFE_API_URL` tới
   server giả lập rồi chạy toàn bộ notebook: 2535 request được gửi đi và đủ 5 file kết quả được tạo ra. Server giả
   lập luôn trả lời "HUM", nên accuracy là 0.13. Con số này chỉ xác nhận quy trình chạy thông suốt. Kết quả lần chạy
   thử **không** được đưa vào repo.

Mô hình LLM mở chạy local ở mục 3.3 dùng **cùng prompt và cùng ví dụ few-shot** với Qwen-27B, nên so sánh được trực
tiếp ảnh hưởng của kích thước mô hình (mục 5). Số liệu tham khảo cho Claude, TypeSafe và gpt-4o-mini nằm ở mục 6.

### 3.3 Mô hình mở, không fine-tune (notebook 03)

| Phương pháp | Mô hình | Cách làm |
|---|---|---|
| Embedding + LR | `sentence-transformers/all-MiniLM-L6-v2` (22.7M tham số), `BAAI/bge-base-en-v1.5` (109M) | Mã hoá câu thành vector đã chuẩn hoá, mô hình encoder giữ nguyên. Chỉ học một Logistic Regression ở trên, chọn C theo validation (cả hai chọn C = 10). |
| NLI zero-shot | `facebook/bart-large-mnli` (407M) | Ghép câu hỏi với 6 giả thuyết dạng "This question asks for {mô tả nhãn}.", lấy logit *entailment*, rồi softmax trên 6 nhãn. Mẫu giả thuyết được chọn trên 200 câu validation. |
| LLM mở local | `Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen2.5-3B-Instruct` (bf16) | Cùng chat prompt với phần API. Thay vì sinh văn bản tự do, chấm xác suất **token đầu tiên** của 6 nhãn (`AB`, `DESC`, `ENT`, `H`, `LOC`, `NUM`, không token nào trùng nhau), nên câu trả lời luôn là một nhãn hợp lệ và có phân phối xác suất. Phần đầu prompt (system và few-shot) giống nhau cho mọi câu, nên được tính một lần rồi dùng lại KV-cache. Đã kiểm tra: kết quả lệch so với chạy cả prompt dưới 1e-5. |

### 3.4 Fine-tune BERT và SLM (notebook 04, 05)

Dùng HuggingFace `Trainer`: AdamW, warmup tuyến tính 10% rồi giảm dần, weight decay 0.01, batch 16, độ dài tối đa
64 token (câu dài nhất trong train khoảng 40 token). Sau mỗi epoch, mô hình được đánh giá trên validation và **checkpoint có
accuracy validation cao nhất được giữ lại** (`load_best_model_at_end`). Tập test không tham gia vào bất kỳ lựa chọn nào.

| Mô hình | Kiểu | Tham số (tổng / được học) | LR | Epoch | Epoch tốt nhất (val acc) |
|---|---|---|---|---|---|
| DistilBERT-base-uncased | Fine-tune toàn bộ | 67.0M / 67.0M | 5e-5 | 4 | 4 (0.949) |
| BERT-base-uncased | Fine-tune toàn bộ | 109.5M / 109.5M | 3e-5 | 3 | 3 (0.951) |
| Qwen2.5-0.5B (SLM) | LoRA + đầu phân loại | 496.2M / 2.17M (0.44%) | 2e-4 | 3 | 3 (0.947) |

Với SLM, Qwen2.5-0.5B (bản base, không phải instruct) được gắn thêm một đầu phân loại (`AutoModelForSequenceClassification`,
lấy biểu diễn của token cuối). Mô hình được học bằng **LoRA** (r = 16, α = 32, dropout 0.05, gắn vào `q_proj`, `k_proj`,
`v_proj`, `o_proj`). Đầu phân loại được học toàn bộ. Tổng cộng chỉ 0.44% tham số được cập nhật.

---

## 4. Kết quả so sánh

### 4.1 Bảng tổng hợp

Mỗi dòng là một phương pháp, xếp theo accuracy trên **500 câu test**. Bảng do notebook 06 sinh ra
([`results/summary.md`](../results/summary.md); bản đầy đủ có thêm weighted-F1 và số tham số ở
[`results/metrics.csv`](../results/metrics.csv)).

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

- **Huấn luyện:** thời gian học mô hình cuối cùng. Không tính GridSearch (01), nhưng tính cả thời gian mã hoá tập
  train thành embedding (03). Dấu "—" nghĩa là không huấn luyện.
- **Suy luận:** thời gian trung bình mỗi câu khi dự đoán cả tập test theo batch, trên CPU 4 nhân. Với API là độ trễ
  trung bình của mỗi request qua mạng (gửi 4 request song song).
- **Tham số học:** số tham số được cập nhật khi học. "0 (zero-shot)" là không dùng dữ liệu train. "0" ở các dòng
  few-shot nghĩa là chỉ dùng 18 ví dụ trong prompt, không cập nhật trọng số.

Phương pháp tốt nhất của mỗi nhóm:

| Nhóm | Phương pháp tốt nhất | Accuracy | Macro-F1 | Huấn luyện | Suy luận (ms/câu) |
|---|---|---|---|---|---|
| 1. Truyền thống | TF-IDF + Linear SVM | 0.902 | 0.897 | 0.3 s | 0.01 |
| 2. API LLM / Decision model | Qwen-27B few-shot (API) | 0.948 | 0.932 | — | 1564.78 |
| 3. Mô hình mở (không fine-tune) | BGE-base embedding + LR | 0.940 | 0.929 | 80.5 s | 11.97 |
| 4. Fine-tune BERT / SLM | Qwen2.5-0.5B + LoRA (SLM) | 0.978 | 0.972 | 15.5 phút | 9.40 |

### 4.2 Độ chính xác và tốc độ

![Accuracy và thời gian suy luận của các phương pháp](../results/figures/comparison.png)

Trục thời gian dùng thang log. Từ TF-IDF + SVM đến Qwen2.5-3B, thời gian suy luận chênh nhau khoảng 30000 lần. Với
API, phần lớn độ trễ (1.2–1.6 giây) là thời gian mạng và hàng đợi của server.

### 4.3 Khác biệt có ý nghĩa thống kê không?

Với 500 câu test, mỗi câu sai làm giảm 0.2 điểm accuracy. Khoảng tin cậy 95% được ước lượng bằng bootstrap
(2000 lần lấy mẫu). Kiểm định McNemar chính xác so từng cặp mô hình trên cùng các câu.

| Phương pháp | Accuracy | CI 95% | p-value McNemar so với Qwen2.5-0.5B + LoRA |
|---|---|---|---|
| Qwen2.5-0.5B + LoRA (SLM) | 0.978 | [0.964, 0.990] | — |
| BERT-base fine-tune | 0.974 | [0.958, 0.986] | 0.69 |
| DistilBERT fine-tune | 0.972 | [0.956, 0.984] | 0.51 |
| Qwen-27B few-shot (API) | 0.948 | [0.928, 0.968] | < 0.001 |
| BGE-base embedding + LR | 0.940 | [0.920, 0.960] | 0.0003 |
| Qwen-27B zero-shot (API) | 0.926 | [0.904, 0.948] | < 1e-6 |
| TF-IDF + Linear SVM | 0.902 | [0.876, 0.926] | < 1e-9 |
| Qwen2.5-3B-Instruct few-shot | 0.820 | [0.786, 0.854] | < 1e-20 |

- **3 mô hình fine-tune không phân biệt được** trên tập test này (p = 0.5–0.7). BERT-base và DistilBERT có p = 1.0
  khi so với nhau. Vì vậy, "Qwen + LoRA đứng đầu" chỉ nên hiểu là "ngang nhóm fine-tune", không phải "tốt hơn rõ rệt".
- Fine-tune tốt hơn BGE + LR một cách có ý nghĩa (p < 0.01 với cả 3 mô hình). BGE + LR tốt hơn TF-IDF + SVM
  (p = 0.013). TF-IDF + SVM tốt hơn Qwen2.5-3B few-shot (p = 0.0001).
- Fine-tune cũng tốt hơn Qwen-27B few-shot (p = 0.00006 với Qwen + LoRA, 0.007 với BERT-base, 0.023 với DistilBERT).
  Qwen-27B few-shot và BGE + LR không phân biệt được (p = 0.62). Few-shot tốt hơn zero-shot (p = 0.043). Qwen-27B
  zero-shot và TF-IDF + SVM không phân biệt được (p = 0.18).

### 4.4 F1 theo từng nhãn

![F1 theo nhãn](../results/figures/per_class_f1.png)

![Confusion matrix của mô hình tốt nhất mỗi nhóm](../results/figures/confusion_best_per_family.png)

---

## 5. Nhận xét

**1. Có dữ liệu gán nhãn thì fine-tune là lựa chọn tốt nhất.** Với khoảng 5000 câu train, cả 3 mô hình fine-tune
đều đạt 0.97–0.98. Qwen2.5-0.5B chỉ cập nhật 2.2M tham số nhờ LoRA (ít hơn 30 lần so với fine-tune toàn bộ
DistilBERT), nhưng vẫn ngang hoặc hơn một chút. Tuy vậy, chi phí suy luận của nó giống BERT-base (khoảng 9.4 ms/câu),
vì vẫn phải chạy toàn bộ 0.5B tham số. Nếu xét cả độ chính xác lẫn chi phí, **DistilBERT** là lựa chọn cân bằng nhất:
học nhanh nhất, suy luận nhanh gấp đôi, macro-F1 cao nhất (đúng cả 9/9 câu ABBR).

**2. Biểu diễn càng tốt thì accuracy càng cao.** Giữ nguyên bộ phân loại tuyến tính và chỉ đổi biểu diễn câu:
TF-IDF đạt 0.896 (LR), MiniLM-L6 đạt 0.894, BGE-base đạt 0.940, fine-tune encoder đầu-cuối đạt 0.97 trở lên.
Embedding nhỏ (MiniLM, 22M tham số) chưa hơn TF-IDF. Embedding tốt hơn (BGE) tăng 4 điểm. Fine-tune cả encoder tăng
thêm khoảng 3.5 điểm nữa.

**3. Phương pháp truyền thống vẫn rất đáng dùng.** TF-IDF + Linear SVM đạt 0.902, chỉ thấp hơn fine-tune khoảng 7
điểm, nhưng huấn luyện dưới 1 giây, suy luận khoảng 0.01 ms/câu, không cần GPU, và dễ giải thích qua trọng số n-gram
(*how many* → NUM, *stand for* → ABBR). Đây là baseline nên làm đầu tiên. Thêm n-gram ký tự không giúp ích (0.892),
còn Naive Bayes kém hơn rõ (0.852).

**4. LLM mở cỡ nhỏ dùng prompt chưa đủ tốt, và rất nhạy với kích thước mô hình và ví dụ few-shot.**

| | zero-shot | few-shot (18 ví dụ) |
|---|---|---|
| Qwen2.5-1.5B-Instruct | 0.602 | 0.750 |
| Qwen2.5-3B-Instruct | 0.768 | 0.820 |

- Ví dụ few-shot tăng 5–15 điểm. Gấp đôi kích thước mô hình tăng 7–17 điểm. Với **cùng prompt và cùng 18 ví dụ**,
  Qwen-27B qua API đạt 0.926 (zero-shot) và 0.948 (few-shot), nên khoảng cách chủ yếu đến từ kích thước mô hình
  (xem điểm 5).
- Mỗi mô hình có **thiên lệch hệ thống**:
  - Qwen 1.5B zero-shot gần như không bao giờ đoán HUM (8 lần trên 500 câu, trong khi có 65 câu HUM; F1 của HUM là
    0.11). Một phần nguyên nhân có thể là token đầu của "HUM" là "H", một token rất chung.
  - Qwen 3B few-shot đoán ENTY cho phần lớn câu dạng "What is X?" (53/138 câu DESC bị đoán thành ENTY, recall của DESC
    chỉ còn 0.61). Theo quy ước của TREC, câu hỏi định nghĩa như "What is caffeine?" là DESC, nhưng quy ước này khó
    truyền đạt qua vài dòng mô tả nhãn. Mô hình fine-tune học được quy ước này từ dữ liệu: DistilBERT đúng 138/138
    câu DESC.
- Suy luận chậm: 0.2–0.33 giây mỗi câu trên CPU, chậm hơn TF-IDF hàng chục nghìn lần.

**5. LLM lớn qua API dùng tốt khi không có dữ liệu gán nhãn, nhưng chưa bằng fine-tune.**

| Cùng prompt, cùng ví dụ | Qwen2.5-1.5B (local) | Qwen2.5-3B (local) | Qwen-27B (API) |
|---|---|---|---|
| zero-shot | 0.602 | 0.768 | 0.926 |
| few-shot (18 ví dụ) | 0.750 | 0.820 | 0.948 |

- Qwen-27B few-shot ngang BGE + LR (0.940) và hơn mọi phương pháp truyền thống (p < 0.01 so với TF-IDF + SVM),
  mà chỉ cần 18 câu có nhãn.
- Chi phí thấp: khoảng $0.13 (zero-shot) đến $0.34 (few-shot) cho 1000 câu. Nhưng mỗi câu mất 1.2–1.6 giây qua mạng,
  và kết quả phụ thuộc vào server (phiên bản model, hạn mức).
- Lỗi chính của zero-shot là coi câu ENTY là DESC (15 câu). Ngoài ra, các câu "What does X mean ?" bị gán nhãn ABBR
  dù X không phải từ viết tắt (ví dụ "What does ciao mean ?"). Ví dụ few-shot sửa phần lớn lỗi ENTY: recall của ENTY
  tăng từ 0.70 lên 0.89.
- Khi đã có khoảng 5000 câu gán nhãn, fine-tune một mô hình nhỏ vẫn tốt hơn rõ (0.972–0.978, p < 0.05) và nhanh hơn
  khoảng 100–300 lần.

**6. NLI zero-shot không hợp với bài toán này (0.586).** Mô hình NLI được huấn luyện để kiểm tra một câu khẳng định
có suy ra được từ câu khác hay không, không phải để xác định loại câu trả lời mà câu hỏi cần. Nó lẫn DESC với ENTY
(F1 0.51 và 0.38) và bỏ sót NUM (chỉ nhận đúng 52/113 câu).

**7. ENTY là nhãn khó nhất với hầu như mọi phương pháp.** ENTY gộp hơn 20 loại con (động vật, màu sắc, món ăn, sự
kiện, thuật ngữ…), nên ranh giới với DESC, LOC và NUM không rõ. 8 câu mà cả 3 mô hình fine-tune cùng đoán sai thì 7
câu là ENTY. Nhiều câu trong số đó có nhãn gốc đáng tranh luận:

| Câu hỏi | Nhãn gốc | Fine-tune đoán | Qwen-27B few-shot đoán | Số phương pháp sai (trên 16) |
|---|---|---|---|---|
| What is the electrical output in Madrid , Spain ? | ENTY | NUM | NUM | 16 |
| What is the sales tax in Minnesota ? | ENTY | NUM / DESC | NUM | 16 |
| What is the criterion for being legally blind ? | ENTY | DESC | DESC | 15 |
| What is the longest major league baseball-winning streak ? | ENTY | NUM | NUM | 14 |
| What is the major fault line near Kentucky ? | ENTY | LOC | LOC | 14 |
| What is foot and mouth disease ? | ENTY | DESC | DESC | 14 |
| What did Jesse Jackson organize ? | HUM | ENTY | ENTY | 13 |

Có 125/500 câu đúng với cả 16 phương pháp. Mô hình tốt nhất sai 11 câu. Phần lớn lỗi còn lại nằm ở các câu nhập nhằng
như trên, nên trên TREC-6 mức trần thực tế khó vượt xa khoảng 0.98.

**8. Nên chọn phương pháp nào?**

| Tình huống | Gợi ý |
|---|---|
| Có dữ liệu gán nhãn, cần chính xác nhất | Fine-tune DistilBERT hoặc BERT (hoặc SLM + LoRA nếu đã có hạ tầng cho LLM) |
| Cần cực nhanh, rẻ, chạy ở mọi nơi, dễ giải thích | TF-IDF + Linear SVM |
| Cân bằng giữa hai trường hợp trên, không muốn fine-tune | Embedding tốt (BGE) + Logistic Regression |
| Không có hoặc có rất ít dữ liệu gán nhãn | API LLM cỡ lớn, few-shot (Qwen-27B: 0.948 với 18 ví dụ). LLM local 1.5–3B chưa đủ tốt |

---

## 6. Tham khảo: kết quả công bố trong repo hướng dẫn

Repo [ntson2002/demo-text-classification](https://github.com/ntson2002/demo-text-classification) có chạy các API
mà dự án này chưa chạy được (Claude, TypeSafe, gpt-4o-mini). Các số dưới đây được **tính lại từ chính file dự đoán họ công bố**, trên cùng 500 câu
test, và khớp với bảng của họ. Đây **không phải** kết quả của dự án này. Chúng chỉ dùng để ước lượng vị trí của các API
so với kết quả ở mục 4.

| Phương pháp (theo repo tham khảo) | Accuracy | Macro-F1 |
|---|---|---|
| DistilBERT fine-tune (checkpoint tốt nhất, chọn theo test ⚠️) | 0.974 | 0.968 |
| Claude Opus 5.5 zero-shot (qua Claude Code) | 0.972 | 0.967 |
| Qwen 27B few-shot | 0.948 | 0.938 |
| TypeSafe `jev` (Decision model) | 0.938 | 0.928 |
| Qwen 27B zero-shot | 0.926 | 0.893 |
| LinearSVC | 0.892 | 0.888 |
| gpt-4o-mini few-shot | 0.874 | 0.859 |
| gpt-4o-mini zero-shot | 0.844 | 0.810 |

⚠️ Trong repo tham khảo, checkpoint DistilBERT được chọn bằng accuracy trên **tập test** (đánh giá test sau mỗi epoch
rồi lấy epoch tốt nhất). Cách này làm con số cao hơn thực tế một chút. Dự án này chọn checkpoint theo validation.

So với kết quả của dự án này:

- Các mô hình fine-tune ở đây (0.972–0.978, chọn checkpoint theo validation) **ngang** DistilBERT của repo tham khảo
  (0.974, chọn theo test) và ngang Claude Opus 5.5 zero-shot (0.972).
- Qwen-27B ở đây đạt đúng accuracy như repo tham khảo (0.926 zero-shot, 0.948 few-shot) dù prompt và ví dụ few-shot
  khác. Macro-F1 hơi khác: 0.902 / 0.932 ở đây, so với 0.893 / 0.938 ở repo tham khảo.
- TypeSafe `jev` (0.938) tương đương BGE + LR (0.940) và Qwen-27B few-shot (0.948) ở đây. gpt-4o-mini (0.84–0.87)
  thấp hơn TF-IDF + SVM ở đây (0.902).
- TF-IDF + Linear SVM ở đây đạt 0.902, so với 0.892 của LinearSVC trong repo tham khảo. Chênh 5 câu, nằm trong sai
  số của tập test.

---

## 7. Hạn chế và hướng phát triển

- **Chưa chạy Claude và TypeSafe.** Khi có key, chỉ cần điền `.env` (hoặc đặt biến môi trường) rồi chạy lại notebook
  02 và 06. Câu trả lời của Qwen-27B đã nằm trong cache nên không bị tính tiền lại. Với Claude, nên cân nhắc Message
  Batches API (rẻ hơn 50%, không cần kết quả ngay) hoặc prompt caching cho phần system prompt và few-shot dùng chung.
- **Kết quả API phụ thuộc server.** Tên `Qwen-27B` là bí danh, model thật có thể được thay đổi. Dù dùng `temperature=0`,
  chạy lại vẫn có thể lệch vài câu.
- **Tập test nhỏ.** 500 câu, ABBR chỉ có 9 câu. Chênh lệch dưới khoảng 2 điểm accuracy giữa hai mô hình thường không
  có ý nghĩa thống kê (mục 4.3). Kết quả mỗi cấu hình chỉ chạy với một seed.
- **Chỉ có CPU.** Vì vậy chỉ thử LLM local tới 3B tham số, fine-tune ít epoch (3–4) và không tìm siêu tham số cho phần
  fine-tune. Cả 3 mô hình đều đạt val acc cao nhất ở epoch cuối, nên học thêm vài epoch có thể còn cải thiện. Trên GPU có thể thử thêm DeBERTa-v3, RoBERTa, LLM 7–8B few-shot, hoặc LoRA cho mô hình instruct lớn hơn.
- **Nhãn chi tiết.** Mới làm 6 nhãn thô. Bài toán 50 nhãn chi tiết khó hơn và sẽ phân biệt các phương pháp rõ hơn.
- **Lệch phân phối train/test** của TREC (mục 2). Có thể thử cross-validation trên toàn bộ dữ liệu để có ước lượng
  ổn định hơn.

---

## 8. Cách tái lập

Xem [README](../README.md#cài-đặt). Tóm tắt các bước: cài thư viện theo `requirements.txt`, cài gói `pip install -e .`,
rồi chạy `bash scripts/run_all.sh` (khoảng 1 giờ trên CPU 4 nhân, chưa tính thời gian tải mô hình). Có thể chạy
từng notebook theo tiền tố, ví dụ `bash scripts/run_all.sh 01 06`. Seed cố định là 42 ở mọi bước có ngẫu nhiên.
