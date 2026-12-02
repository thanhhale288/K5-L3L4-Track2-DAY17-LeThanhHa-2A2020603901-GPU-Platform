## Phần 1: So sánh dự đoán và số đo thực tế

- **W1** `threads` **/** `async` **(**`0.95 / 1.0 → 1.06 / 1.06`**):** Đúng bản chất. Vòng lặp Python thuần giữ chặt GIL nên `threads` không thể chạy song song bytecode, còn `async` không có điểm `await` nên chạy tuần tự trong event loop; mức chênh `~1.06×` nằm trong vùng nhiễu đo lường.
- **W1** `processes` **(**`5.5 → 4.62`**):** Thấp hơn dự đoán do phần công việc không song song hóa được (chi phí khởi tạo pool `spawn`, chia và gom kết quả) làm giảm hiệu quả mở rộng nhanh hơn ước lượng ban đầu — được giải thích rõ hơn bằng định luật Amdahl ở Phần 2.
- **W2** `threads` **(**`6.5 → 7.63`**):** Cao hơn dự đoán vì `hashlib.sha256` thực thi trong C và nhả GIL, đồng thời tập dữ liệu `1 MB` lặp lại trên 8 luồng vẫn nằm gọn trong cache nên chưa bị giới hạn bởi băng thông bộ nhớ chính.
- **W2** `processes` **(**`4.5 → 4.26`**):** Đúng xu hướng. Cùng tác vụ băm `160 MB` nhưng `processes` phải gánh thêm chi phí `spawn` (khởi động interpreter, import module) và truyền dữ liệu qua `pickle`, nên tốc độ thấp hơn đáng kể so với `threads`.
- **W3** `processes` **(**`3.0 → 6.09`**):** Lệch nhiều nhất so với dự đoán. Tổng thời gian chờ mạng tuần tự khoảng `6.2 s` lớn hơn nhiều so với chi phí `spawn` (khoảng vài trăm ms), nên chi phí khởi tạo bị pha loãng và speed-up đạt mức cao hơn ước tính.
- **W3** `threads` **/** `async` **(**`7.5 / 7.8 → 7.71 / 7.36`**):** Cả hai đều chờ I/O mạng song song hiệu quả. `async` thấp hơn nhẹ so với `threads` do mỗi request mở kết nối mới trong một luồng đơn thay vì phân tán qua các luồng.

## Phần 2: Phân tích định luật Amdahl trên W1 (`processes`)

Theo định luật Amdahl, với tỷ lệ phần không song song hóa được là s, speed-up tối đa khi có vô hạn worker bị giới hạn ở mức 1/s. Tính s từ công thức:

- S = t_1 / t_n
- s = (n/S − 1) / (n − 1)

Với t_1 = 2.520 s (số gốc trong [`scale_w1_processes.json`](../../results/s2/scale_w1_processes.json)):

- **n = 2** (t_2 = 1.358 s, S ≈ 1.856): s ≈ 0.078
- **n = 4** (t_4 = 0.739 s, S ≈ 3.410): s ≈ 0.058
- **n = 8** (t_8 = 0.476 s, S ≈ 5.294): s ≈ 0.073

**Nhận định chính:**

- Các giá trị s nằm quanh **0.06–0.08** (tương ứng trần speed-up lý thuyết khoảng **12.5×–16.7×**), nhưng không hoàn toàn cố định vì phần tuần tự thực tế chủ yếu đến từ chi phí khởi tạo pool/`spawn` và gom kết quả.
- Cấu hình máy có **8 core hiệu năng + 2 core tiết kiệm**, nên `n = 8` khai thác hết các core mạnh; tăng `n` vượt quá vùng này (như lên `n = 10`) sẽ chạm core tiết kiệm và gặp chi phí điều phối tăng dần.
- **Áp dụng thiết kế:** Nếu bước tiền xử lý dùng Python thuần và chạy đa tiến trình, việc đẩy số process vượt quá mốc ~8 sẽ cho lợi ích biên giảm dần.

## Phần 3: So sánh chính sách autoscaling A (CPU) và B (Queue)

Trên kịch bản `seed 1706` với `T_cold = 0.19 s` (lấy từ S1):


| **Chỉ số**                                    | **Policy A (CPU)** | **Policy B (Queue)** |
| --------------------------------------------- | ------------------ | -------------------- |
| **p95 thời gian chờ**                         | `134 s`            | `1 s`                |
| **Tỷ lệ vi phạm SLO 2 s**                     | `92%`              | `0%`                 |
| **Worker-giây**                               | `218`              | `305`                |
| **Task-giây trễ quá SLO**                     | `109,396`          | `0`                  |
| **Tổng chi phí (**`worker-s + 0.2 × trễ`**)** | `22,097`           | `305`                |
| **Số lần đổi quy mô**                         | `0`                | `8`                  |


**Nhận định chính:**

- **Vì sao Policy A thất bại:** Mô phỏng HPA mục tiêu CPU `60%` không khớp với workload IO-bound (`CPU_PER_BUSY = 0.15`). Worker bận 100% cũng chỉ dùng \~`15%` CPU nên không bao giờ chạm ngưỡng scale-up, khiến hàng đợi dồn ứ (`p95 = 134 s`, vi phạm SLO `92%`) và chi phí phạt trễ chiếm gần toàn bộ tổng chi phí (`22,097`).
- **Vì sao Policy B vượt trội:** Theo dõi trực tiếp độ dài hàng đợi giúp phản ứng đúng nhu cầu thực tế. Dù tốn thêm \~`40%` worker-giây (`305` so với `218`) và thực hiện `8` lần đổi quy mô, policy B loại bỏ hoàn toàn vi phạm SLO (`0%`, `p95 = 1 s`) và giảm tổng chi phí khoảng **72 lần** (`22,097` → `305`).
- **Ảnh hưởng của cold start:** Với `T_cold = 0.19 s`, worker mới sẵn sàng phục vụ gần như ngay lập tức. Khi tăng `T_cold` lên **10–40 s**, policy B vẫn thắng policy A trên mọi seed nhưng `p95` tăng theo `T_cold`, từ khoảng **5–6 s** (`T_cold = 10 s`) lên khoảng **31–33 s** (`T_cold = 40 s`) trên các seed công khai, vì các đợt tăng tải ngắn (`8–15 s`) diễn ra nhanh hơn thời gian cold start; do đó chính sách scale cần tính cả worker đang khởi động và tránh scale-down quá sớm.