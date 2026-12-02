# S1 · OPTIMISE — nhật ký tối ưu

Máy đo: Colab, Tesla T4 (sm_75), 2 vCPU — xem [STACK.md](STACK.md), [env.json](../../results/env.json).
Mỗi lượt: **nút thắt thấy → đổi gì → số trước/sau → vì sao**. Mỗi lượt chỉ đổi một thứ, có commit riêng.

## Bảng tổng hợp

| Tag | Đổi gì | Train img/s | Infer img/s | p95 (ms) | Cold (s) | Agreement | Loss tail | Kết luận |
|---|---|---:|---:|---:|---:|---:|---:|---|
| baseline | — | 762 | 1581 | 5.12 | 0.3 | 1.000 | 1.927 | mốc |
| gpu-preproc | | | | | | | | |

Nguồn: [`bench_baseline.json`](../../results/s1/bench_baseline.json), [`profile_baseline_summary.json`](../../results/s1/profile_baseline_summary.json).

## Lượt 0 · baseline — chẩn đoán trước khi sửa

Số đo (từ lệnh, không sửa tay):

- Profile mỗi bước train (median): chờ dữ liệu **6.8 ms**, move+compute **18.1 ms**.
- Profile 35 bước: Self CUDA **440.9 ms**, Self CPU **1.150 s**; kernel GEMM là `volta_sgemm_64x64_nt` (fp32).
- Infer: **1581 img/s**, batch 16, p50 **4.00 ms**/batch, p95 **5.12 ms**.
- Cấu hình: `BATCH_SIZE=16`, `INFER_BATCH=16`, `NUM_WORKERS=0`, resize 32→64 bằng PIL trong `Dataset`.

Nút thắt mình thấy

- Hiệu năng baseline đạt 1581 img/s ở pha inference, nhưng nút thắt cổ chai nằm ở khâu tiền xử lý dữ liệu trên CPU, chiếm khoảng 60% tổng thời gian thực thi.
- Do tốc độ nạp dữ liệu không kịp, GPU T4 bị rơi vào trạng thái chờ (starvation), mức sử dụng chỉ đạt ~38%.

Mình định đổi gì trước và vì sao chọn nó trước

- Hướng tối ưu đầu tiên là gpu preproc: chuyển các phép biến đổi resize và normalize lên GPU.
- Mục tiêu: giải phóng CPU và tăng mức độ bão hòa tính toán cho GPU.

## Lượt 1 · gpu-preproc

**Nút thắt nhắm tới** _(tự viết)_

>

**Đổi gì:** _(tự viết: đổi ở đâu trong `pipeline.py`, commit nào)_

>

**Số trước/sau:** _(điền sau khi chạy `python run.py s1 bench --tag gpu-preproc`)_

**Vì sao số thay đổi như vậy** _(tự viết)_

>

<!-- Lặp lại khối "Lượt N" cho mỗi tag tiếp theo. Bắt buộc có ít nhất một lượt KHÔNG giúp gì, kèm giải thích bằng số. -->

## Lượt được export

_(tag chọn cho `python run.py s1 export`, và vì sao chọn nó — cân nhắc throughput, p95 và cold start dùng ở ② và ③)_
