# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- **Họ và tên:** Nguyễn Quang Trung
- **MSSV:** `2A202603389`
- **Link repo:** `https://github.com/quangtrung0812/K5-L3A-Track3-Day18-NguyenQuangTrung-2A202603389-MemorySystems4Agent`
- **Các mốc commit đã triển khai:**
  - CP1: `ee33630` — `memory_store.py` (estimator, `UserProfileStore`, trích xuất fact/correction, `CompactMemoryManager`)
  - CP2: `c925848` — `agent_baseline.py` (Baseline within-session memory và 2 bộ đếm token)
  - CP3: `62a3cb7` — `agent_advanced.py` (Advanced 3 lớp bộ nhớ, tách user/thread)
  - CP4: `102240d` — `benchmark.py` (scoring, giao thức benchmark, 2 bảng Standard & Stress)
  - CP5: commit hiện tại (hoàn thiện test cá nhân, vá 2 lỗi tổng quát hóa trong `memory_store.py`, xuất 3 log thật và hoàn thiện báo cáo)
- **Môi trường thực tế:** Windows 11, Python `3.14.8`, `pytest 8.4.2`, `tabulate 0.9.0`, `python-dotenv 1.0.1` (chạy 100% offline, không cần API key).
- **Lệnh cài đặt và chạy kiểm chứng từ root repo:**

```powershell
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q
python lab/tools/test_lab.py lab/tests/student -q
python lab/src/benchmark.py
python lab/tools/test_lab.py -q
```

---

## Thiết kế CP1–CP3

Hệ thống tách rõ **3 lớp bộ nhớ** để đối chứng giữa Baseline và Advanced:

1. **Short-term / Within-session memory:**
   - Ở `BaselineAgent` (`lab/src/agent_baseline.py`, `SessionState`, `_reply_offline`): chỉ lưu toàn bộ lịch sử `messages` theo `thread_id` trên RAM, không ghi file `User.md` và không mang fact sang thread mới dù cùng `user_id`.
   - Ở `AdvancedAgent` (`lab/src/agent_advanced.py`): giữ nguyên vẹn `keep_messages` tin nhắn gần nhất của thread thông qua `CompactMemoryManager`.
2. **Persistent memory (`User.md`) — `UserProfileStore` (`lab/src/memory_store.py`):**
   - Ánh xạ từng người dùng tới `state_dir/profiles/<safe_dir>/User.md` qua `path_for(user_id)`.
   - **Bảo vệ đường dẫn:** từ chối `user_id` rỗng hoặc chứa ký tự thoát thư mục (`/`, `\`, `:`, `\x00`, `..`) bằng `ValueError`; với ID hợp lệ có chữ hoa/Unicode/ký tự đặc biệt, tạo `<slug>_<sha256[:10]>` để vừa chống va chạm (kể cả `UserX` vs `userx` trên Windows không phân biệt hoa thường) vừa kiểm tra lại bằng `target_resolved.is_relative_to(root_resolved)`.
   - Hỗ trợ đầy đủ `read_text`, `write_text`, `edit_text` (thay đúng 1 lần xuất hiện, trả `False` nếu không thấy), `file_size`, và các helper `facts`, `format_profile`, `upsert_facts`.
   - **Định dạng `User.md`:** Markdown có cấu trúc `- **<Nhãn>** (`<key>`): <giá trị>` dễ đọc khi kiểm tra thủ công và parse lại chính xác sau khi khởi tạo instance mới. Các trường đơn trị (`name`, `location`, `profession`, `favorite_drink`, `favorite_food`, `pet`) bị **ghi đè** khi cập nhật/correction; các trường đa khía cạnh (`interests`, `response_style`) được **gộp khử trùng lặp** để không làm mất sở thích/style đã khai báo trước đó.
3. **Compact memory — `summarize_messages` và `CompactMemoryManager` (`lab/src/memory_store.py`):**
   - Dùng chung hàm `estimate_tokens(text)` chuẩn hóa Unicode NFC, `strip()`, trả `0` cho chuỗi rỗng và `(len(cleaned) + 3) // 4` cho chuỗi có nội dung.
   - Trong `append(thread_id, role, content)`: đo tổng `estimate_tokens(summary) + sum(estimate_tokens(m["content"]))`. Chỉ khi vượt `threshold_tokens` **và** `len(messages) > keep_messages`, phần tin nhắn cũ mới được đẩy sang `summarize_messages` (ghép cùng `summary` cũ), giữ lại chính xác `keep_messages` tin nhắn mới nhất và tăng `compactions += 1`.
   - `summarize_messages` tách và ghim các fact ổn định lên dòng `- Thông tin ổn định: ...`, đồng thời tóm tắt các ý chính còn lại có khử trùng lặp và giới hạn số mục (`max_items`) nên không mất fact đầu phiên qua nhiều lần nén liên tiếp và giữ kích thước summary bị chặn trên.
4. **Trích xuất fact, xử lý correction, lọc nhiễu (`extract_profile_updates` trong `lab/src/memory_store.py`):**
   - Tách câu bằng `split_sentences` (`vi_text.py`), bỏ qua toàn bộ câu hỏi (`?` hoặc từ khóa nghi vấn như `phải không`, `là gì`, `ở đâu`, `nhắc lại giúp`, ...).
   - Tách mệnh đề theo dấu phẩy/chấm phẩy và liên từ đối lập (`nhưng`, `chứ`, `dù`, `tuy`, `trong khi`, `còn`) để xử lý tự nhiên câu đính chính (`"Mình không còn ở Đà Nẵng, giờ mình chuyển sang sống ở Huế"`): mệnh đề chứa dấu hiệu phủ định/nhiễu (`không còn`, `không sống`, `chỉ là câu đùa`, `nơi đi họp`, `đi công tác`, `ví dụ cũ`, ...) bị loại, chỉ giữ mệnh đề khẳng định hiện tại hoặc mẫu chuyển tiếp `từ <cũ> sang <mới>`.
5. **Tách user/thread và luồng chạy `AdvancedAgent` (`lab/src/agent_advanced.py`):**
   - Trong `_reply_offline`: thực thi tuần tự `extract_profile_updates` → `profile_store.upsert_facts` → `compact_memory.append(scoped_thread, "user", ...)` → `_estimate_prompt_context_tokens` → `_offline_response` → `compact_memory.append(scoped_thread, "assistant", ...)` → cập nhật `thread_tokens` và `thread_prompt_tokens`.
   - Khóa compact memory được tách theo từng người dùng (`_scope_thread`: `f"{user_id}::{thread_id}"`) để hai user dùng trùng `thread_id` không bị lẫn ngữ cảnh, trong khi `compaction_count(thread_id)` vẫn tổng hợp chính xác theo `thread_id`.
   - `_offline_response` luôn đọc trực tiếp từ `User.md` trên đĩa (`_load_user_facts`), không lưu cache fact trên RAM.

---

## Hai bảng benchmark CP4

Kết quả chạy thật được lưu tại [`lab/results/benchmark.txt`](../../lab/results/benchmark.txt) (chạy 2 lần liên tiếp với state sạch, kết quả trùng khớp 100%, `REPEATABLE=True`).

### Standard Benchmark
Dataset: `conversations.json` (10 conversations, 101 turns, 14 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 3618 | 15890 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 3516 | 31249 | 1.00 | 5.00 | 885 | 0 |

### Long-Context Stress Benchmark
Dataset: `advanced_long_context.json` (1 conversation, 16 turns, 3 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 2849 | 23171 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 3063 | 11103 | 1.00 | 5.00 | 695 | 19 |

### Định nghĩa phép đo và giao thức benchmark (`lab/src/benchmark.py`)

- **Chuẩn hóa recall (`recall_points`):** Chuẩn hóa Unicode NFC và `casefold()` cả `answer` lẫn từng phần tử `expected_contains`. Nếu `expected` rỗng → `0.0`; khớp tất cả → `1.0`; khớp một phần → `0.5`; không khớp → `0.0`.
- **Công thức `heuristic_quality` (thang `0.0 – 5.0`):**
  - Chuỗi rỗng hoặc chỉ có khoảng trắng: `0.0`.
  - Độ phủ fact: `3.5 × (số expected khớp / tổng số expected)` (nếu `expected` rỗng thì `0.0`).
  - Thưởng hoàn chỉnh: `+0.5` nếu khớp đủ toàn bộ `expected`.
  - Tính rõ ràng/ngắn gọn: `+1.0` nếu độ dài câu trả lời nằm trong `10..400` ký tự, ngược lại `+0.5`.
  - Giới hạn kết quả trong `[0.0, 5.0]`, làm tròn 2 chữ số thập phân. Đây là heuristic offline phục vụ so sánh định lượng lặp lại được, **không** thay thế đánh giá ngữ nghĩa của LLM thật.
- **Phạm vi đo và cô lập state:**
  - `Agent tokens only`: tổng `estimate_tokens(user) + estimate_tokens(assistant)` của mọi lượt trên tất cả training threads và recall threads.
  - `Prompt tokens processed`: tổng ngữ cảnh thực sự đưa vào từng lượt (`Baseline`: toàn bộ lịch sử thread + tin hiện tại; `Advanced`: `User.md` + `summary` + `recent messages` đã gồm tin hiện tại đúng 1 lần), tính trên cả training và recall threads.
  - `Memory growth (bytes)`: tổng kích thước `User.md` của mọi user trong suite sau khi chạy trừ trước khi chạy (`Baseline` luôn là `0`).
  - `Compactions`: tổng số lần nén trên toàn bộ training và recall threads.
  - Mỗi suite dùng `tempfile.TemporaryDirectory()` riêng (qua `dataclasses.replace(config, state_dir=...)`) cho Baseline và Advanced, không đọc hay ghi đè thư mục `state/` của repo, đảm bảo chạy lại nhiều lần luôn cho cùng một bảng số liệu.

---

## Phân tích và test CP5

### Phân tích hành vi và trade-off

1. **Recall chéo phiên và qua instance restart:**
   - Trong cả Standard (`0.00` vs `1.00`) và Stress (`0.00` vs `1.00`), Baseline luôn quên vì mỗi câu recall chạy trên một fresh thread mới và không có `User.md`.
   - Advanced ghi các fact ổn định xuống `User.md` trên đĩa và đọc lại trực tiếp mỗi lượt nên vẫn trả lời đúng `14/14` câu Standard và `3/3` câu Stress, kể cả khi khởi tạo lại một instance `AdvancedAgent` hoàn toàn mới.
2. **Trade-off ngắn vs dài (tại sao Advanced tốn prompt hơn ở Standard nhưng tiết kiệm mạnh ở Stress):**
   - **Ở Standard (10 hội thoại ngắn, mỗi hội thoại ~10 lượt):** Không có thread nào vượt `COMPACT_THRESHOLD_TOKENS = 600` (`Compactions = 0`). Tuy nhiên ở **mỗi lượt**, Advanced phải chèn thêm nội dung `User.md` (tăng lên `885 bytes` ≈ `220 tokens`) vào prompt. Cộng dồn qua 101 lượt training + 14 lượt recall, `Prompt tokens processed` của Advanced (`31,249`) gần gấp đôi Baseline (`15,890`). Đây là chi phí cố định của persistent memory trên hội thoại ngắn.
   - **Ở Long-Context Stress (1 hội thoại 16 lượt rất dài):** Baseline không nén nên lịch sử cộng dồn theo bậc hai $O(N^2)$, đạt `23,171` prompt tokens. Advanced kích hoạt compact **19 lần**, thay các lượt dài cũ bằng summary bị chặn kích thước + `4` tin nhắn gần nhất, kéo `Prompt tokens processed` xuống còn **`11,103`** — **giảm ~52.1%** chi phí ngữ cảnh trong khi vẫn đạt `1.00` recall.
3. **Chi phí tăng trưởng bộ nhớ, rủi ro fact sai và giới hạn mô phỏng offline:**
   - **Memory growth:** `User.md` tăng lên `885 bytes` (Standard) và `695 bytes` (Stress). Nếu không có cơ chế quản lý (như gộp khử trùng lặp hoặc decay/pruning), các trường đa khía cạnh như `response_style` và `interests` sẽ tiếp tục phình dần theo số phiên, kéo tăng chi phí prompt ở mọi lượt sau.
   - **Fact sai & summary mất chi tiết:** Trích xuất bằng rule/regex có nguy cơ trích nhầm với câu tiếng Việt ẩn dụ, viết tắt hoặc đảo ngữ phức tạp; tương tự, compact memory đánh đổi chi tiết nguyên văn của các lượt cũ (chẳng hạn các con số phụ trong 4 bản tin Stress) để lấy độ gọn của summary.
   - **Giới hạn của `expected_contains` và chế độ offline:** Khớp chuỗi con không tự phát hiện câu trả lời vừa nêu đúng giá trị mới vừa lặp lại giá trị cũ đã sai (ví dụ nhắc cả `Đà Nẵng` lẫn `Huế`), do đó cần kiểm tra thêm khẳng định phủ định trong test correction; đồng thời estimator `len/4` và `heuristic_quality` chỉ mô phỏng hành vi bộ nhớ xác định, không phản ánh chính xác token billing thực tế hay độ tự nhiên của LLM.

### Kiểm thử cá nhân và lỗi thật đã phát hiện & khắc phục

- **Log kiểm chứng:**
  - Autograder cố định: [`lab/results/pytest-core.txt`](../../lab/results/pytest-core.txt) — **`27 passed`**.
  - Test cá nhân: [`lab/results/pytest-student.txt`](../../lab/results/pytest-student.txt) — **`6 passed`** (4 test cốt lõi + 2 test ngoài dataset trong `lab/tests/student/test_agents.py`).
  - Toàn bộ bộ test (`python lab/tools/test_lab.py -q`): **`53 passed`**, `check_frozen.py`: **`FROZEN OK: 39/39`**.
- **6 ca test trong `lab/tests/student/test_agents.py`:**
  1. `test_user_markdown_read_write_edit`: kiểm tra tạo/đọc/sửa đúng 1 lần (`edit_text`), chuỗi không tồn tại trả `False`, `file_size`, tách biệt 2 user và chặn path traversal (`../escape`, `..\\escape`, `C:/escape`).
  2. `test_compact_trigger`: kiểm tra ngưỡng nén, giữ số lượng `recent messages <= keep_messages`, bảo toàn fact đầu phiên (`Minh Thư`) qua nhiều lần nén liên tiếp và độc lập giữa các thread.
  3. `test_cross_session_recall`: đối chứng Baseline (nhớ cùng thread, quên ở thread mới, không tạo `User.md`) với Advanced (tạo instance mới vẫn nhớ từ `User.md`).
  4. `test_compact_reduces_prompt_load_on_long_thread`: đối chứng trực tiếp `0 < adv.prompt_token_usage < base.prompt_token_usage` trên chuỗi 24 lượt dài.
  5. `test_out_of_dataset_correction_and_noise_filtering` *(ngoài dataset)*: kiểm tra đổi nơi ở (`Cần Thơ` → `Quy Nhơn`), đổi nghề (`data analyst` → `AI researcher`), lọc chuyến công tác (`Singapore`), câu đùa (`CEO`) và câu hỏi chứa thành phố cũ; kiểm chứng **cả file `User.md` lẫn câu trả lời** không còn chứa giá trị cũ/nhiễu.
  6. `test_out_of_dataset_multi_user_shared_thread_isolation` *(ngoài dataset)*: hai user `UserX` và `userx` dùng trùng tên thread `shared` vẫn tách biệt hoàn toàn cả đường dẫn file trên Windows lẫn câu trả lời.
- **Lỗi thật đã tìm được và cách sửa:**
  - **Lỗi 1 (bắt được khi chạy kiểm tra trên 10 hội thoại CP1):** Regex ngắn `nghề <Job>` khớp nhầm cụm `"nghề nghiệp mới"` trong câu mô tả tổng quát ở `conv-10`, làm ghi đè `profession` thành `"nghiệp mới"`; đồng thời việc tách mệnh đề theo dấu phẩy làm rơi phần sau dấu phẩy trong danh sách sở thích (`"Python, AI ứng dụng"`). **Cách sửa:** bổ sung danh sách tiền tố phi nghề nghiệp (`nghiệp`, `mới`, `cũ`, `hiện tại`, ...) trong `_NON_PROFESSION_PREFIXES` và trích xuất `interests`/`response_style` ở mức câu trước khi tách mệnh đề.
  - **Lỗi 2 (bắt được bởi 2 test cá nhân ngoài dataset ở CP5):** (a) Câu `"Mình đang sống ở Cần Thơ và làm data analyst"` bị bỏ sót nghề nghiệp vì pattern thiếu liên từ `và` trước `làm`; (b) Fallback regex của `_extract_location` (`chuyển sang <Chữ Hoa>`) khớp nhầm `"giờ chuyển sang AI researcher"` thành `location = "AI"`, ghi đè nơi ở thật `"Quy Nhơn"`. **Cách sửa:** thêm `và` vào pattern nghề nghiệp và yêu cầu fallback địa danh không thuộc `KNOWN_LOCATIONS` sau `chuyển sang` phải có giới từ cư trú (`sống ở`/`ở`/`tại`). Sau khi sửa, toàn bộ `53/53` test đều pass và `Prompt tokens processed` ở Standard của Advanced còn giảm nhẹ từ `31,252` xuống `31,249` vì loại bỏ được lỗi khớp nhầm tạm thời ở `conv-06`.

---

## Bonus và tự đánh giá

- **Bonus (B1–B3):** Không thực hiện (`0/10`). Tập trung hoàn thiện và kiểm chứng kỹ toàn bộ phần lõi offline (`100/100`).
- **Bảng tự đánh giá phần bắt buộc (C1–C10):**

| Mã | Tiêu chí | Tự chấm / Tối đa | Bằng chứng |
| --- | --- | ---: | --- |
| C1 | CP1 — estimator dùng chung, ổn định | 5 / 5 | `estimate_tokens` trong `memory_store.py`, pass `cp1` |
| C2 | CP1 — CRUD hồ sơ và đường dẫn user | 10 / 10 | `UserProfileStore`, pass CRUD, isolation, path traversal |
| C3 | CP1 — compact có tác dụng | 15 / 15 | `summarize_messages`, `CompactMemoryManager`, pass repeated compaction & prompt reduction |
| C4 | CP2 — Baseline và counter | 10 / 10 | `BaselineAgent`, pass `cp2`, không tạo `User.md` |
| C5 | CP3 — persistent recall | 15 / 15 | `AdvancedAgent` đọc trực tiếp từ `User.md`, pass restart test & 14/14 + 3/3 recall |
| C6 | CP3 — correction, nhiễu, tách user | 10 / 10 | Pass `cp3` + 2 test ngoài dataset (correction/noise & `UserX`/`userx` shared thread) |
| C7 | CP4 — định nghĩa chỉ số | 10 / 10 | `recall_points`, `heuristic_quality`, 6 cột đủ chuẩn, ghi rõ công thức & giới hạn |
| C8 | CP4 — giao thức benchmark | 10 / 10 | `run_agent_benchmark`, pass spy test, 2 lần chạy lặp lại 100% với `TemporaryDirectory` |
| C9 | CP5 — test cá nhân | 5 / 5 | 4 test cốt lõi + 2 test ngoài dataset trong `lab/tests/student/test_agents.py`, `pytest-student.txt` |
| C10 | CP5 — báo cáo và bằng chứng | 10 / 10 | Báo cáo `2A202603389_NguyenQuangTrung.md` + 3 log thật trong `lab/results/` + `check_frozen.py` OK |
| | **Tổng bắt buộc** | **100 / 100** | |
| | **Bonus riêng** | **0 / 10** | Không thực hiện |

---

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI sử dụng và phần hỗ trợ:** Sử dụng trợ lý lập trình AI (Antigravity / Gemini) để hỗ trợ đọc hiểu yêu cầu tài liệu đề bài, phác thảo cấu trúc mã nguồn theo từng checkpoint (CP1–CP5), gợi ý các ca test ngoài dataset và rà soát trình bày báo cáo.
- **Cách tự kiểm chứng:** Mọi thay đổi đều được chạy trực tiếp trên máy cục bộ bằng `check_frozen.py`, `test_lab.py` (từng mốc `cp1` → `cp4`, test cá nhân `student`, toàn bộ 53 test), chạy `benchmark.py` 2 lần đối chiếu tính lặp lại, và kiểm tra đầu ra thực tế trên từng hội thoại để phát hiện và sửa 2 nhóm lỗi trích xuất fact nêu trên.
- **Nguồn tham khảo:** Tài liệu nội bộ của đề bài (`README.md`, `docs/RULES.md`, `docs/CHECKPOINTS.md`, `docs/contracts.md`, `docs/RUBRIC.md`, `docs/student_guide.md`, `docs/SUBMISSION.md`) và tài liệu chuẩn Python (`pathlib`, `unicodedata`, `re`, `tempfile`, `dataclasses`).
- **Khó khăn và quyết định thiết kế chính:**
  - Khó khăn lớn nhất là viết bộ trích xuất tiếng Việt ở chế độ offline đủ tổng quát để phân biệt câu đính chính, mệnh đề phủ định, câu hỏi và câu đùa mà không hardcode theo câu chữ của dataset. Quyết định tách câu → bỏ câu hỏi → tách mệnh đề theo liên từ đối lập (`nhưng`, `chứ`, `dù`, `,`) kết hợp quy tắc ghi đè cho trường đơn trị và gộp khử trùng lặp cho trường đa khía cạnh giúp cân bằng tốt giữa độ chính xác và khả năng bảo trì.
  - Trên Windows, hệ thống tệp không phân biệt chữ hoa/thường nên `UserX` và `userx` dễ ghi đè nhau nếu dùng thẳng `user_id` làm tên thư mục; việc thêm hậu tố hash ngắn cho ID không thuần lowercase ASCII giải quyết triệt để rủi ro va chạm này mà vẫn giữ tên thư mục sạch cho các ID chuẩn.
