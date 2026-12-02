# Bonus S2 · gloo all-reduce và Python 3.14t

Cả hai chạy trên laptop (macOS arm64, 10 core: 8 hiệu năng + 2 tiết kiệm điện), tách khỏi `.venv` của lab nên không đổi môi trường chấm.

## 1. gloo all-reduce so với công thức ring (+2)

Lệnh (torch cài tạm bằng uv, Python 3.13):

```bash
uv run --no-project --python 3.13 --with torch --with numpy python submission/bonus/gloo_allreduce.py
```

Code: [gloo_allreduce.py](gloo_allreduce.py) · Kết quả: [results/bonus/gloo_allreduce.json](../../results/bonus/gloo_allreduce.json)

Cách đo:

- `torch.distributed` backend gloo trên CPU, N = 2/3/4 process khởi động bằng `spawn`, tensor float32 kích thước S = 4/16/64 MB.
- Mỗi cấu hình 2 lượt khởi động + 7 lượt đo, lấy median; kiểm tổng sau all-reduce để chắc phép tính đúng.
- B không giả định: đo bằng send/recv giữa 2 process với cùng kích thước tensor.
- Dự đoán ring: T = 2(N−1)/N · S / B.

| S | N | Đo (ms) | Ring (ms) | Đo / ring | B đo (GB/s) |
|---:|---:|---:|---:|---:|---:|
| 4 MB | 2 | 1.8 | 2.6 | 0.71 | 1.63 |
| 4 MB | 3 | 3.5 | 3.4 | 1.02 | 1.63 |
| 4 MB | 4 | 5.3 | 3.9 | 1.38 | 1.63 |
| 16 MB | 2 | 6.7 | 2.9 | 2.30 | 5.79 |
| 16 MB | 3 | 12.3 | 3.9 | 3.17 | 5.79 |
| 16 MB | 4 | 17.0 | 4.3 | 3.90 | 5.79 |
| 64 MB | 2 | 30.0 | 12.0 | 2.50 | 5.60 |
| 64 MB | 3 | 49.4 | 16.0 | 3.10 | 5.60 |
| 64 MB | 4 | 69.0 | 18.0 | 3.84 | 5.60 |

Nhận xét:

- Công thức ring gần như không phụ thuộc N (hệ số 2(N−1)/N chỉ tăng từ 1.0 lên 1.5), nhưng thời gian đo tăng gần tuyến tính theo N: với 64 MB là 30 → 49 → 69 ms.
- Lý do: công thức giả định mỗi cặp hàng xóm trong vòng có đường truyền riêng băng thông B chạy song song. Trên một máy, mọi "đường truyền" là TCP loopback dùng chung CPU và bus bộ nhớ, nên N−1 bước truyền đồng thời chia nhau cùng một băng thông. Ngoài ra phép cộng các chunk cũng chạy trên CPU, không miễn phí như công thức coi.
- Với 4 MB và N = 2, thời gian đo thấp hơn dự đoán (0.71×) vì phép đo B ở kích thước nhỏ bị độ trễ của barrier chi phối nên B bị ước thấp (1.63 GB/s so với ~5.7 GB/s ở 16–64 MB).
- Kết luận: công thức ring đúng cho cụm có link mạng độc lập (nhiều máy, NVLink/InfiniBand); trên một máy, giới hạn là băng thông chung, không phải từng link.

## 2. W1 với threads trên Python 3.14t (free-threaded) (+1)

Lệnh:

```bash
uv run --no-project --python 3.14  python submission/bonus/w1_freethreaded.py
uv run --no-project --python 3.14t python submission/bonus/w1_freethreaded.py
```

Code: [w1_freethreaded.py](w1_freethreaded.py) (dùng nguyên hàm `w1_route_cost` frozen, 16 task, median 3 lượt) · Kết quả: [w1_threads_gil.json](../../results/bonus/w1_threads_gil.json), [w1_threads_freethreaded.json](../../results/bonus/w1_threads_freethreaded.json)

| n threads | 3.14 có GIL (s) | Speed-up | 3.14t free-threaded (s) | Speed-up |
|---:|---:|---:|---:|---:|
| 1 | 2.25 | 1.00× | 2.10 | 1.00× |
| 2 | 2.27 | 0.99× | 1.14 | 1.84× |
| 4 | 2.31 | 0.97× | 0.66 | 3.19× |
| 8 | 2.27 | 1.00× | 0.38 | 5.48× |

Nhận xét:

- Bản có GIL: thêm thread không nhanh hơn (≈ 1.0× ở mọi n), khớp ô W1/threads của matrix S2 (1.06×).
- Bản 3.14t (GIL tắt lúc chạy, `sys._is_gil_enabled() = False`): các thread chạy bytecode Python thật sự song song, đạt 5.48× với 8 thread, gần với W1/processes 8 process ở S2 (5.30×) nhưng không tốn chi phí spawn và pickle.
- Hiệu suất ở n = 8 là 68%, cùng mức với processes (66%), cho thấy phần còn lại là giới hạn chung của máy (core hiệu năng, bộ nhớ) chứ không còn là GIL.
- Hệ quả cho S3: nếu stack chạy được trên 3.14t, tầng tiền xử lý Python thuần có thể dùng nhiều thread trong một pod thay vì nhiều pod 1 process; cái giá là thư viện C phải hỗ trợ free-threaded.
