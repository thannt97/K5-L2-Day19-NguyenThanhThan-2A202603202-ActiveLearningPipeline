# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (trọng số COCO), dùng chung cho baseline và mọi vòng. Cấu hình cố định: 50 epoch, `imgsz=640`, `batch=8`, `freeze=23`, AdamW `lr0=0.001`, `seed=19`.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh từ 3 đoạn ghi R04, R05, R06 (mỗi đoạn 10 ảnh). Tổng 101 box: `car` 82, `truck` 10, `pedestrian` 9. Có 4 ảnh không có vật đạt tiêu chí (duyệt với 0 box). SHA-256 nhãn test: `1b783bf8652059672bb9930a528be8848c5d45a6159f106afb43f59bb9ab7109`.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng `al.py init --seed 42`, giữ nguyên danh sách gợi ý. 20 ảnh trải đều trên 7 đoạn ghi của pool (R01, R02, R03, R07, R08, R09: 3 ảnh mỗi đoạn; R10: 2 ảnh). Hai ảnh gần nhau nhất trong cùng đoạn cách nhau 3,25 s (≥ 3 s). Lý do: chọn ngẫu nhiên giúp tập train đầu không bị thiên theo ý thích của tôi; cố định seed để chạy lại vẫn ra đúng 20 ảnh này (con số 42 không có ý nghĩa riêng). Tôi giữ nguyên danh sách vì sau khi kiểm thấy nó đã phủ đủ 7 đoạn ghi của pool, mỗi đoạn 2–3 ảnh, và các ảnh cùng đoạn đủ cách xa nhau nên ít ảnh trùng cảnh.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) Không thêm quy ước ngoài guideline. Tôi áp dụng nhất quán: pickup (kể cả thùng có giá) luôn gán `car`; SUV cỡ lớn vẫn là `car`, không đổi thành `truck` vì kích thước; box tính cả gương. Ở `d19_243` (vòng 1), model gợi ý hai box `car` và `truck` chồng lên cùng một xe; tôi giữ một box và xóa box còn lại.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.553 | 0.755 | 0.733 | 0.744 | 0.840 | 0.090 | 0.728 |
| round0 | 20 | 0.511 | 0.737 | 0.723 | 0.730 | 0.848 | 0.082 | 0.602 |
| round1 | 35 | 0.547 | 0.750 | 0.802 | 0.775 | 0.876 | 0.089 | 0.675 |
| round2 | 50 | 0.573 | 0.743 | 0.772 | 0.757 | 0.853 | 0.107 | 0.760 |

Số TP / FP / FN theo lớp (ngưỡng tin cậy 0,25, từ `metrics.json`):

| Model | car | truck | pedestrian |
|---|---|---|---|
| baseline | 66 / 9 / 16 | 2 / 13 / 8 | 6 / 2 / 3 |
| round2 | 70 / 15 / 12 | 2 / 8 / 8 | 6 / 4 / 3 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 59 / 11 / 4 / 8 / 9 | `d19_276` (độ bất định 0,977), `d19_243` (0,960, model gợi ý hai box `car` và `truck` chồng lên cùng một xe), `d19_129` (0,932). Vì sao: model lẫn giữa `car` và `truck` (thấy rõ ở `d19_243`); giả thuyết khác là model nhận nhầm phần nhà, công trình phía sau thành xe nên cho độ tin cậy quanh 0,5. |
| round2 | 15 / 15 | 34 / 4 / 2 / 8 / 5 | `d19_188` (0,931), `d19_093` (0,787), `d19_207` (0,675). Vì sao: ở `d19_093`, model gợi ý một box `truck` trùm lên ngôi nhà phía bên trái ảnh, ngay trên chiếc `car` đang đỗ: khối nhà vuông, có cửa sổ, nằm sát xe nên model tưởng là thùng xe tải; tôi đã xóa box này (nằm trong 5 box xóa của vòng 2). Đây là bằng chứng cho giả thuyết nền nhà phía sau bị nhầm thành xe. Độ bất định cao nhất của vòng 2 (0,931) thấp hơn vòng 1 (0,977). |

Vòng 2 sinh sẵn `selections/round3.txt` (15 ảnh) và `prelabels/round3.xml`; tôi không làm vòng 3.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Từ baseline đến round2: mAP50 0,553 → 0,573 (+0,020); `car` 0,840 → 0,853 (+0,013); `truck` 0,090 → 0,107 (+0,017); `pedestrian` 0,728 → 0,760 (+0,032). round0 (20 ảnh) còn thấp hơn baseline (mAP50 0,511, `pedestrian` giảm còn 0,602); chỉ sau khi thêm ảnh của vòng 1 và 2 model mới vượt baseline.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? `pedestrian` tăng nhiều nhất so với baseline (+0,032). `truck` kém nhất (AP50 0,107, chỉ 2/10 xe tải trong test được nhận đúng) vì có quá ít box `truck` để học: cả ba vòng train chỉ có 25 box `truck` so với 142 box `car` (vòng 2 thêm 5 box). Lỗi `truck` chủ yếu là lẫn lớp với `car`: `d19_272` có 4 xe tải bị bỏ sót, 3 trong số đó bị đoán là `car`; ngược lại `d19_037`, `d19_070` là `car` bị đoán `truck` với độ tin cậy khoảng 0,85.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) Số liệu round2: FN `car` 12, `truck` 8, `pedestrian` 3; FP `car` 15, `truck` 8, `pedestrian` 4. **Bỏ sót:** `d19_170`, hai xe `car` (cao 22 và 29 px) không được phát hiện ở cả baseline và round2. Giả thuyết: xe bị cây che khá nhiều, phần nhìn thấy nhỏ và không ra hình dạng xe rõ ràng. **Nhận nhầm:** `d19_037`, xe bán tải (pickup, nhãn `car` theo guideline) bị model đoán `truck` với độ tin cậy 0,85 ở round2 (0,89 ở baseline). Giả thuyết: pickup có hình dáng khá giống xe tải nhỏ (cabin cao, thùng phía sau). Baseline COCO cũng đã đoán `truck` (0,89), nên lỗi này có từ trọng số gốc và 50 ảnh train của tôi chưa đủ để sửa.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Dữ liệu phân bố theo đoạn ghi: vòng 0 trải đều 7 đoạn (2–3 ảnh mỗi đoạn); vòng 1 model chọn R07 6, R08 4, R01 2, R03 2, R10 1; vòng 2 chọn R03 6, R01 2, R08 2, R09 2, R02 1, R07 1, R10 1. Nhận xét: Model thì chọn theo độ bất định nên dồn vào vài đoạn: vòng 1 lấy 6/15 ảnh từ R07, vòng 2 lấy 6/15 ảnh từ R03. Các ảnh model chọn thường đông xe (6–11 box gợi ý), có nhiều vật dễ lẫn như nhà phía sau (d19_093) hay xe khó phân lớp car/truck (d19_243). Ưu điểm: thời gian gán nhãn dồn vào đúng chỗ model còn yếu, và số box phải sửa giảm dần (vòng 1 sửa 32 box, vòng 2 sửa 19 box). Nhược điểm: chọn dồn một đoạn ghi dễ lấy các ảnh cùng cảnh, và model không tự chọn thêm ảnh có truck hay pedestrian: vòng 2 chỉ thêm 5 box truck và 1 box pedestrian

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Bộ test chỉ có 10 truck và 9 pedestrian, nên nhận đúng hay sai thêm một vật đã làm recall của lớp đó lệch khoảng 10%. Mức tăng mAP50 0,020 từ baseline đến round2 có thể chỉ do 1–2 box và chưa đủ để khẳng định model tốt hơn. Mỗi vòng chỉ train một lần với một seed, nên tôi không biết kết quả dao động bao nhiêu nếu train lại. Ngoài ra, 30 ảnh test chỉ đến từ ba đoạn ghi R04–R06, chưa đại diện cho các điều kiện khác như đêm, mưa hay đường đông người. Vì vậy tôi chỉ kết luận model có xu hướng tốt lên, không khẳng định chắc chắn.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Dừng ở round2 (vòng bắt buộc cuối; `models/final.pt` là model round2). Nếu có thêm hai giờ, tôi sẽ: (1) làm vòng 3 với 15 ảnh model đã chọn sẵn trong selections/round3.txt; (2) tự chọn thêm ảnh trong pool có xe tải và người đi bộ, vì truck là lớp yếu nhất (AP50 0,107) và tập train chỉ có 25 box truck; (3) train lại mỗi vòng với vài seed khác nhau để biết mức tăng mAP có ổn định không.
