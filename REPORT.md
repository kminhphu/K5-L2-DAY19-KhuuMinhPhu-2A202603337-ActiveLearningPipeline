# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** yolo26n.pt (cấu hình cố định: epochs=50, imgsz=640, freeze=23).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh test (tổng 101 box): car: 79, truck: 12, pedestrian: 10.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Tạo bằng python tools/al.py init --seed 42 (trải đều qua 7 đoạn ghi R01, R02, R03, R07, R08, R09, R10, các ảnh cùng đoạn cách nhau ≥ 3 giây). Lý do là để đa dạng bối cảnh giao thông, ánh sáng, tránh trùng lặp khung hình liên tiếp.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có): Tuân thủ theo GUIDELINE.md và nhận diện được lớp xe dựa trên nửa phần đầu nhìn thấy thì vẫn gán, và box dừng đúng ở mép phần nhìn thấy.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.635 | 0.786 | 0.762 | 0.774 | 0.860 | 0.330 | 0.714 |
| round0 | 20 | 0.656 | 0.825 | 0.792 | 0.808 | 0.897 | 0.488 | 0.581 |
| round1 | 35 | 0.702 | 0.856 | 0.762 | 0.806 | 0.921 | 0.458 | 0.728 |
| round2 | 50 | 0.719 | 0.847 | 0.822 | 0.834 | 0.920 | 0.496 | 0.740 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 55 / 5 / 1 / 12 / 13 | `d19_177.jpg` (uncertainty `0.8845`): cụm nhiều xe con ở xa đứng sát/chồng lấn nhau khiến model dự đoán với độ tin cậy lưng chừng quanh 0,5 và bỏ sót 2 box `car` xen kẽ. |
| round2 | 15 / 15 | 38 / 1 / 2 / 4 / 2 | `d19_286.jpg` (uncertainty `0.8011`): model phân vân giữa lớp `car` và `truck` trên cùng một phương tiện ở giữa ảnh nên đánh chồng cả hai lớp vào đối tượng đó với độ tin cậy trung bình, đồng thời bỏ sót 1 `pedestrian` sát mép trái. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có): Sau `round2` (`50` ảnh train), `mAP50` tăng từ `0.635` (baseline COCO) lên `0.719` (`+0.084`), `Precision` tăng từ `0.786` lên `0.847`, `Recall` tăng từ `0.762` lên `0.822` và `F1` tăng từ `0.774` lên `0.834`. Cả ba lớp đều vượt baseline: `car` tăng từ `0.860` lên `0.920` (`+0.060`), `truck` tăng từ `0.330` lên `0.496` (`+0.166`), và `pedestrian` tăng từ `0.714` lên `0.740` (`+0.026`, sau khi giảm xuống `0.581` ở `round0` rồi hồi phục ở `round1`–`round2`).
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?** So với baseline COCO, `truck` cải thiện biên độ nhiều nhất (`+0.166`, từ `0.330` lên `0.496`) nhờ học lại quy ước phân loại xe tải/van kín của bài lab; tuy nhiên điểm AP50 tuyệt đối của `truck` vẫn thấp nhất trong 3 lớp (`0.496` so với `car` `0.920`) vì số lượng mẫu train/test của `truck` còn ít (`20` box train qua 3 vòng và `12` box test) và hình dáng ngoại quan rất dễ lẫn giữa pickup và van. Xét mức tăng so với baseline, `pedestrian` tăng ít nhất (`+0.026`) vì lớp `person` của COCO gốc đã khá sát quy ước, đồng thời người đi bộ trong ảnh thường nhỏ và ít mẫu.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi):
  - **Ví dụ bỏ sót (FN):** `d19_272.jpg` — model bỏ sót 2 đối tượng `truck` ở hai bên (`(0, 120, 59, 178)` bên trái và `(340, 120, 381, 166)` bên phải). Giả thuyết: chiếc bên trái bị cây che khuất và cắt sát mép ảnh, còn chiếc bên phải ở xa chỉ lộ phần đuôi xe nên model không đủ chắc chắn đó là `truck`.
  - **Ví dụ nhận nhầm (FP):** `d19_267.jpg` — model nhận nhầm một box `truck` (`conf = 0.7081`) ở góc phải `(384, 152, 452, 212)`. Giả thuyết: thùng rác lớn ven đường có khối hộp vuông giống thùng hàng xe tải nên model đánh nhầm nhãn `truck`.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?** Nhìn chung bối cảnh đường phố trông tương tự nhau, nhưng xét trên dữ liệu thì khác rõ về **mật độ vật thể và độ khó**: `round0` lấy trải đều theo thời gian nên có cả cảnh đường vắng dễ đoán (`20` ảnh chỉ có `42` box, trung bình `2.10` box/ảnh, có `4` ảnh trống 0 vật). Trong khi đó `round1` và `round2` chọn theo điểm bất định cao (`conf` gần `0.5`) nên tập trung vào các khung hình đông xe, xe nhỏ chồng lấn hoặc dễ nhầm lớp `car`–`truck` (`round1` có `73` box trên `15` ảnh — `4.87` box/ảnh, không có ảnh trống; `round2` có `45` box trên `15` ảnh — `3.00` box/ảnh).

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?** Bộ test chỉ có `30` ảnh trích từ 3 đoạn ghi (`R04`, `R05`, `R06`) và số lượng mẫu ở lớp thiểu số rất ít (`truck`: `12` box, `pedestrian`: `10` box), nên chưa đủ lớn và đa dạng bối cảnh (thời tiết, ánh sáng, góc đường khác) để đánh giá khách quan độ tổng quát; chỉ cần thay đổi 1–2 dự đoán ở lớp ít mẫu cũng làm AP50 dao động mạnh.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?** Tôi dừng ở `round2` (`50` ảnh train) vì đã hoàn thành đủ hai vòng active learning theo yêu cầu bài lab và `mAP50` đã tăng đều lên `0.719`. Nếu có thêm hai giờ, tôi sẽ tiếp tục gán nhãn và huấn luyện thêm `round3` (từ danh sách `selections/round3.txt` đã sinh sẵn) để bổ sung thêm các trường hợp khó, đặc biệt cho lớp `truck` và `pedestrian`.
