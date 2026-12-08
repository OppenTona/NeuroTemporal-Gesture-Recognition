# Rút gọn code notebook A1 — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Giảm lượng code và độ phức tạp của `code_neural_computing.ipynb` mà mọi output (bảng, số in ra, hình) giữ nguyên từng ký tự / từng pixel.

**Architecture:** Refactor chỉ các cell do sinh viên viết; cell khởi đầu của giảng viên (starter) giữ nguyên trừ Task 4 (cần người dùng đồng ý). Trước khi sửa, dựng một "golden harness": chạy notebook headless, lưu output và dump các biến kết quả; sau mỗi task chạy lại và so sánh. Không task nào được huấn luyện lại: mọi model nạp từ 14 checkpoint có sẵn trong `runs/checkpoints/`.

**Tech Stack:** Jupyter notebook, Python 3.11.17 (conda env `main`, kernel `main`), PyTorch 2.14.1+cpu, pandas, matplotlib/seaborn, `nbclient` + `nbformat` để chạy headless.

**Spec:** Yêu cầu người dùng (2026-12-02): "giảm lượng code xuống, làm code đỡ phức tạp hơn nhưng output vẫn phải giữ nguyên". Không có spec riêng; ràng buộc của đề bài lấy từ A1 Brief (tóm tắt trong `../MAP.md`).

## Hiện trạng (đo ngày 2026-12-02)

| | Cell code | Dòng code |
|---|---|---|
| `code_neural_computing.ipynb` | 37 | 879 (starter 243, sinh viên 636) |
| `Code.ipynb` | 37 | 879: cùng code, chỉ bỏ comment cuối dòng và 2 cell markdown |

**Kỳ vọng thực tế:** code đã khá gọn, ràng buộc "output giống hệt" chặn các cắt giảm lớn (bỏ phân tích phụ như loss control ở cell 56, switch-off ở cell 71 đều làm đổi output). Task 2–3 bớt khoảng 30–45 dòng và xóa 5 khối code lặp; Task 4 bớt thêm khoảng 15–20 dòng nếu được sửa cell starter. Mức giảm lớn nhất về "độ rối" là chỉ giữ **một** notebook (Task 5).

## Global Constraints

- Notebook đích: `code_neural_computing.ipynb`. `Code.ipynb` không sửa trong Task 1–4.
- Cell starter (khớp nguyên văn `git show HEAD:starter_notebook.ipynb`): cell 2, 6, 10, 19, 23, 24, 40, 48, 58, 63 (đánh số theo thứ tự cell trong notebook hiện tại, tính cả markdown). Không sửa ở Task 1–3.
- Không sửa: `prepared_dvs_gesture/`, `dvs_gesture_split.csv`, `scaling.json`, `verify_dataset.py`, mọi file trong `runs/checkpoints/`.
- Không đặt biến môi trường `A1_QUICK_CHECK` khi chạy (chế độ đó huấn luyện lại vào `runs_quick/`).
- Giữ nguyên tên mà markdown nhắc tới: `train_baseline`, `train_or_load`, `train_hybrid`, `per_bin_outputs`, `early_decisions`, `decision_metrics`, `select_threshold`, `apply_standard_occlusion`, `CNN_HP`, `HYBRID_LOSS`, `THETA`, `OUT`, `FINAL`.
- Giữ nguyên tên các biến kết quả mà harness dump (danh sách ở Task 1).
- Comment trong code viết British English.
- Python chạy notebook: `C:\Users\Admin\AppData\Local\miniconda3\envs\main\python.exe` (gọi là `$PYM` bên dưới).
- Thứ tự gọi lệnh vẽ trong mỗi figure giữ nguyên (đổi thứ tự là đổi z-order và hình).

## Review Focus

1. **Vô tình kích hoạt huấn luyện lại** (đổi tên checkpoint, đổi dict `config`, đổi `checkpoint_path`): mất hơn 1 giờ CPU và output đổi. → `run_notebook.py` báo lỗi nếu có file `.pt` mới hoặc mtime đổi, `compare_outputs.py` báo lỗi nếu stream chứa `"Training "` (Task 1).
2. **Thứ tự hòa (tie) trong `sorted`, `idxmax`, `argmax`** đổi khi viết lại bằng cấu trúc khác → đổi `top_errors`, `CNN_HP`. → Không viết lại các biểu thức này; so sánh `top_errors`, `CNN_HP` trong dump (Task 1).
3. **Biến trung gian bị xóa nhưng cell sau còn dùng** (`curves`, `seed_table`, `selection`, `matrices`, `probe`, `model`). → Chạy toàn bộ notebook sau mỗi task; lỗi `NameError` làm harness thất bại (Task 1).
4. **Warning mới xuất hiện trong output** (vd gọi `ax.legend()` trên trục không có label sinh ra warning). → So sánh stream output (Task 1); không áp `finish_axes` cho cell 16 và 73 (Task 2).
5. **Nhánh `QUICK_CHECK` không được kiểm** vì chạy nó là huấn luyện lại. → Không sửa cell 21; ghi rõ trong báo cáo cuối rằng nhánh này chưa được kiểm (Task 5).

---

### Task 1: Golden harness và baseline

**Files:**
- Create: `tools/run_notebook.py`
- Create: `tools/compare_outputs.py`
- Create (output, không commit): `tools/out/baseline_A.ipynb`, `tools/out/baseline_A.results.pkl`, `tools/out/baseline_B.*`
- Modify: `.gitignore` (thêm `tools/out/`)

**Interfaces:**
- Produces: `run_notebook.py IN.ipynb OUT.ipynb` → ghi `OUT.ipynb` (đã chạy) và `OUT.results.pkl`; exit 1 nếu checkpoint bị tạo/sửa. `compare_outputs.py A.ipynb B.ipynb` → exit 0 khi giống, exit 1 kèm diff đầu tiên.

- [ ] **Step 1: Cài `nbclient` vào env `main`** (hỏi người dùng trước, theo CLAUDE.md)

Run: `$PYM -m pip install nbclient`
Expected: `import nbclient` chạy được.

- [ ] **Step 2: Viết `tools/run_notebook.py`**

- Đọc notebook bằng `nbformat`, ghi lại `{path: (size, mtime)}` của mọi file trong `runs/checkpoints/**`.
- Thêm một cell code tạm vào cuối (chỉ trong bộ nhớ) để pickle ra `OUT.results.pkl`:
  - các biến: `split_summary, per_participant, candidates, cnn_search, loss_search, CNN_HP, HYBRID_LOSS, full, seed_table, per_class, top_errors, over_time, early, loss_control, robustness, recall, ablation, immediate, THETA`;
  - `resources` sau khi bỏ các khóa `full_window_ms, full_window_sd_ms, outputs_at_all_40_bins_ms, outputs_at_all_40_bins_sd_ms` (thời gian đo luôn dao động);
  - `out_hash = {str(k): {f: sha256(v.tobytes()).hexdigest() for f, v in d.items()} for k, d in OUT.items()}`.
- Chạy bằng `nbclient.NotebookClient(nb, kernel_name="main", timeout=None, resources={"metadata": {"path": <repo root>}})`, xóa cell tạm, ghi `OUT.ipynb`.
- So lại snapshot checkpoint; khác thì in tên file và `sys.exit(1)`.

- [ ] **Step 3: Viết `tools/compare_outputs.py`**

- Duỗi output của mọi cell code theo thứ tự thành danh sách phần tử: stream → `(name, text)`; `execute_result`/`display_data` → từng mime `text/plain`, `text/html`, `image/png`; output loại `error` → fail ngay.
- Chuẩn hóa: thay regex `ipykernel_\d+\\\d+\.py` bằng `ipykernel_X`; bỏ phần tử có chứa `full_window_ms` (bảng thời gian, đã được so bằng pickle).
- Fail nếu bất kỳ stream nào chứa `"Training "`.
- Ảnh: giải mã PNG bằng `matplotlib.image.imread(io.BytesIO(...))`, so `np.array_equal`.
- Pickle: DataFrame dùng `pandas.testing.assert_frame_equal(a, b, check_exact=True)`, còn lại so `==`.
- In vị trí và nội dung khác đầu tiên, exit 1; giống hết thì in `IDENTICAL` và exit 0.

- [ ] **Step 4: Chạy baseline hai lần (chạy nền, ghi lại thời gian chạy)**

Run: `$PYM tools/run_notebook.py code_neural_computing.ipynb tools/out/baseline_A.ipynb` rồi lặp lại với `baseline_B`.
Expected: cả hai exit 0, không có file `.pt` mới.

- [ ] **Step 5: Kiểm tra harness ổn định**

Run: `$PYM tools/compare_outputs.py tools/out/baseline_A.ipynb tools/out/baseline_B.ipynb`
Expected: `IDENTICAL`. Nếu khác ở đâu ngoài bảng thời gian (vd `peak_inference_memory_mb`), thêm đúng khóa đó vào danh sách bỏ qua ở Step 2, ghi tên khóa vào plan này, chạy lại tới khi `IDENTICAL`. Không nới lỏng gì khác.

- [ ] **Step 6: Commit baseline** (repo hiện chưa track hai notebook)

```bash
git add code_neural_computing.ipynb Code.ipynb tools/run_notebook.py tools/compare_outputs.py .gitignore
git commit -m "Track A1 notebooks and add output-equivalence harness"
```

---

### Task 2: Gộp code lặp ở phần đánh giá và vẽ hình (cell 38–73)

**Files:**
- Modify: `code_neural_computing.ipynb` cell 38, 42, 44, 46, 50, 54, 67, 69, 73 (tìm theo heading markdown ngay trên, đừng tìm theo số thứ tự vì số có thể lệch)

**Interfaces:**
- Consumes: `OUT`, `SEEDS`, `SHORT_NAMES`, `COLOURS`, `TIME_S` (đã có).
- Produces (định nghĩa ở cell nêu trong ngoặc):
  - `MAIN: list[str]` = `[f"{f}_seed{s}" for f in ("cnn", "hybrid") for s in SEEDS]`; `FINAL = MAIN + ["ablation_persistence_seed2026", "ablation_adaptation_seed2026"]` (cell 38; thứ tự `FINAL` không đổi)
  - `family_of(name: str) -> str` = `name.split("_seed")[0]` (cell 38)
  - `final_prediction(output: dict) -> np.ndarray` = `output["probs"][:, -1].argmax(1)` (cell 42)
  - `precision_recall(output: dict) -> tuple[np.ndarray, np.ndarray]`: `precision_recall_fscore_support(output["targets"], final_prediction(output), labels=np.arange(11), zero_division=0)[:2]` (cell 46)
  - `plot_confusion_pair(condition: str, title: str) -> None`: figure `(1, 2)`, `figsize=(15, 6.5)`, heatmap của `cnn_seed2026` rồi `hybrid_seed2026` với đúng kwargs hiện tại, tiêu đề `f"{family.upper()}, seed 2026: {title}"`, rồi `plt.tight_layout()` (cell 46)
  - `finish_axes(axes, **legend_kwargs) -> None`: với mỗi ax theo thứ tự: `ax.legend(frameon=False, **legend_kwargs)` rồi `ax.grid(alpha=0.3)` (cell 50)

- [ ] **Step 1: Thay các chỗ dùng**
  - `[n for n in FINAL if not n.startswith("ablation")]` → `MAIN` (cell 44, 67).
  - `name.split("_seed")[0]` và `lambda n: n.split("_seed")[0]` → `family_of` (cell 44, 67).
  - `output["probs"][:, -1].argmax(1)` / `OUT[...]["probs"][:, -1].argmax(1)` → `final_prediction(...)` (cell 42, 46, 69).
  - Cell 46: `precision, recall = precision_recall(output)`; `matrices[family] = confusion_matrix(output["targets"], final_prediction(output), labels=np.arange(11))` giữ nguyên để `top_errors` dùng; khối vẽ heatmap → `plot_confusion_pair("test", "test set, full 2 s window")`. Biểu thức `top_errors` (sorted theo `-count`) giữ nguyên.
  - Cell 69: `recall[family, condition] = precision_recall(output)[1]`; khối heatmap cuối → `plot_confusion_pair("test_occluded", "occluded test set")`.
  - Cell 50: `ax.legend(...); ax.grid(...)` → `finish_axes([ax])`. Cell 54 và 69: vòng `for ax in axes: legend(fontsize=8); grid` → `finish_axes(axes, fontsize=8)`. Không dùng cho cell 16, 73.
  - Cell 73: ba lệnh `axes[i].plot(...)` → một vòng `for ax, series in zip(axes, (output["spikes"].sum(2), output["membrane"], output["adaptation"])): ax.plot(TIME_S, series.mean(0), color=colour, ls=style, lw=2, label=f"{label}, {tag}")`. Label thừa trên trục 1, 2 không hiện vì chỉ `axes[0]` gọi legend.

- [ ] **Step 2: Chạy và so sánh**

Run: `$PYM tools/run_notebook.py code_neural_computing.ipynb tools/out/task2.ipynb` rồi `$PYM tools/compare_outputs.py tools/out/baseline_A.ipynb tools/out/task2.ipynb`
Expected: `IDENTICAL`.

- [ ] **Step 3: Commit**

```bash
git add code_neural_computing.ipynb
git commit -m "Factor repeated evaluation and plotting code into helpers"
```

---

### Task 3: Gộp code lặp ở phần dữ liệu và điều phối huấn luyện (cell 14, 26, 28, 36)

**Files:**
- Modify: `code_neural_computing.ipynb` cell 14, 26, 28, 36

**Interfaces:**
- Consumes: `load_sample(row) -> (np.ndarray, int)` (starter, cell 10); `checkpoint_path`, `train_or_load` (cell 26).
- Produces: `promote_checkpoint(search_name: str, final_name: str) -> None`: copy checkpoint search sang tên final nếu file final chưa có (cell 26).

- [ ] **Step 1: Thay các chỗ dùng**
  - Cell 14: thân `tensor_profile` dùng `tensor, _ = load_sample(row)` thay cho khối `with np.load(...)`; giữ `assert` shape/dtype và giá trị trả về.
  - Cell 28: khối `if not checkpoint_path("cnn_seed2026").exists(): shutil.copy(...)` → `promote_checkpoint(cnn_search.loc[best, "name"], "cnn_seed2026")`.
  - Cell 36: khối tương ứng → `promote_checkpoint(f"search_hybrid_{HYBRID_LOSS}_seed2026", "hybrid_seed2026")`.
  - Không sửa `train_hybrid`, dict `config` truyền vào `train_or_load`, hay tên checkpoint.

- [ ] **Step 2: Chạy và so sánh**

Run: như Task 2 với `tools/out/task3.ipynb`.
Expected: `IDENTICAL`, không có dòng `Training `.

- [ ] **Step 3: Commit**

```bash
git add code_neural_computing.ipynb
git commit -m "Reuse load_sample and share checkpoint promotion"
```

---

### Task 4 (chỉ làm khi người dùng đồng ý sửa cell starter): Dọn phần thừa trong cell starter

**Files:**
- Modify: `code_neural_computing.ipynb` cell 23, 24, 40, 48, 58, 63

- [ ] **Step 1: Xóa phần không dùng, không đổi output**
  - Cell 40: xóa hàm `plot_confusion` (không cell nào gọi) và comment `# ASSESSED WORK: ...`; giữ `classification_summary`.
  - Cell 24: xóa hai dòng comment `# ASSESSED WORK ...` và `# baseline_2026, ... = train_baseline(seed=2026)`.
  - Cell 48, 58, 63: xóa các comment placeholder `# ASSESSED WORK: ...` (việc đó đã làm ở cell sau).
  - Cell 23: `parameter_count = n_params(baseline)` thay cho biểu thức `sum(...)` (giữ `print` và `assert`).
  - Không xóa `trainable_parameters`, `checkpoint_size_mb`, `mean_inference_ms`, `apply_standard_occlusion`, `predict`, `train_baseline`.

- [ ] **Step 2: Chạy và so sánh** — như Task 2 với `tools/out/task4.ipynb`. Expected: `IDENTICAL`.

- [ ] **Step 3: Commit**

```bash
git add code_neural_computing.ipynb
git commit -m "Remove unused starter helper and stale placeholders"
```

---

### Task 5: Đo kết quả, xử lý notebook trùng, báo cáo

**Files:**
- Modify hoặc Delete (theo quyết định của người dùng): `Code.ipynb`

- [ ] **Step 1: Đếm lại dòng code** của `code_neural_computing.ipynb` (đếm như bảng Hiện trạng) và ghi bảng trước/sau vào cuối plan này.
- [ ] **Step 2: Hỏi người dùng về `Code.ipynb`**: (a) xóa, chỉ giữ một notebook; hoặc (b) tạo lại từ notebook đã rút gọn (bỏ comment cuối dòng như bản hiện tại). Làm theo lựa chọn.
- [ ] **Step 3: Báo cáo** gồm: số dòng trước/sau, danh sách helper mới, các khóa đã bỏ qua khi so sánh (bảng thời gian), và ghi rõ: nhánh `A1_QUICK_CHECK` và các hàm huấn luyện chưa được chạy lại để kiểm (chạy là huấn luyện lại).
- [ ] **Step 4: Commit**

```bash
git add -A code_neural_computing.ipynb Code.ipynb docs/superpowers/plans
git commit -m "Finish A1 notebook simplification"
```

## Ngoài phạm vi (đổi output, cần quyết định riêng)

- Bỏ phân tích phụ: loss control (cell 56), switch-off ngay trên model đã train (nửa sau cell 71), `memory_upper_bound_mb`, kiểm tra agreement ở cell 42.
- Viết lại `train_hybrid` dùng chung vòng lặp với `train_baseline`: đổi log in ra khi huấn luyện và cần sửa code starter.
- Dọn thư mục artefact cũ không do notebook hiện tại tạo ra: `runs/logs/`, `runs/figures/`, `runs_week8_style/`. Markdown cell 17 còn nhắc `runs/logs/train_log.txt` mà code hiện tại không ghi file này.
