# S1 · OPTIMISE — nhật ký tối ưu

Máy đo: Colab, Tesla T4 (sm_75), 2 vCPU — xem [STACK.md](STACK.md), [env.json](../../results/env.json).
Mỗi lượt: **nút thắt thấy → đổi gì → số trước/sau → vì sao**. Mỗi lượt chỉ đổi một thứ, có commit riêng.

## Bảng tổng hợp

| Tag | Đổi gì | Train img/s | Infer img/s | p95 (ms) | Cold (s) | Agreement | Loss tail | Kết luận |
|---|---|---:|---:|---:|---:|---:|---:|---|
| baseline | — | 762 | 1581 | 5.12 | 0.3 | 1.000 | 1.927 | mốc |
| gpu-preproc | resize + normalize lên GPU | 1151 | 3658 | 5.26 | 0.3 | 0.997 | 1.871 | giúp: train 1.51×, infer 2.31× |
| infer-batch | `INFER_BATCH` 16 → 256 | 1092 | 8818 | 26.78 | 0.2 | 0.996 | 1.908 | giúp infer: 5.58×; train không đổi (nhiễu) |
| amp | autocast fp16 + GradScaler (train + infer) | 1027 | 21201 | 9.90 | 0.2 | 0.996 | 1.905 | giúp infer: 13.41×; KHÔNG giúp train |
| train-batch32 | `BATCH_SIZE` 16 → 32 | 1974 | 21480 | 10.25 | 0.2 | 0.998 | 1.720 | giúp train: 2.59× (export) |

Nguồn: [`bench_baseline.json`](../../results/s1/bench_baseline.json), [`profile_baseline_summary.json`](../../results/s1/profile_baseline_summary.json), [`bench_gpu-preproc.json`](../../results/s1/bench_gpu-preproc.json), [`bench_infer-batch.json`](../../results/s1/bench_infer-batch.json), [`bench_amp.json`](../../results/s1/bench_amp.json), [`bench_train-batch32.json`](../../results/s1/bench_train-batch32.json).

## Lượt 0 · baseline — chẩn đoán trước khi sửa

Số đo (từ lệnh, không sửa tay):

- Profile mỗi bước train (median): chờ dữ liệu **6.8 ms**, move+compute **18.1 ms**.
- Profile 35 bước: Self CUDA **440.9 ms**, Self CPU **1.150 s**; kernel GEMM là `volta_sgemm_64x64_nt` (fp32).
- Infer: **1581 img/s**, batch 16, p50 **4.00 ms**/batch, p95 **5.12 ms**.
- Cấu hình: `BATCH_SIZE=16`, `INFER_BATCH=16`, `NUM_WORKERS=0`, resize 32→64 bằng PIL trong `Dataset`.

Nút thắt mình thấy

- Hiệu năng baseline đạt 1581 img/s ở pha inference, nhưng nút thắt cổ chai nằm ở khâu tiền xử lý dữ liệu trên CPU, chiếm khoảng 60% tổng thời gian thực thi ở pha inference.
- Do tốc độ nạp dữ liệu không kịp, GPU T4 bị rơi vào trạng thái chờ (starvation), mức sử dụng chỉ đạt ~38% (đo trong profile train).

Mình định đổi gì trước và vì sao chọn nó trước

- Hướng tối ưu đầu tiên là gpu preproc: chuyển các phép biến đổi resize và normalize lên GPU.
- Mục tiêu: giải phóng CPU và tăng mức độ bão hòa tính toán cho GPU.

## Lượt 1 · gpu-preproc

Đổi gì

- `Dataset` trả ảnh uint8 32×32 thô; resize lên 64×64 và normalize làm theo batch trên GPU (`_gpu_prep`), commit `74a596c`, `pipeline_sha` `dc3ad8d4e9ead86f`.

Số trước/sau

- Train tăng 762 → 1151 img/s (1.51×, epoch 13.1 s → 8.7 s).
- Infer tăng 1581 → 3658 img/s (2.31×, ~10.1 ms → 4.4 ms/batch 16 ảnh).
- Giữ p50/p95 ~3.68/5.26 ms, cold 0.3 s và agreement 0.997 (≥ 0.98).

Vì sao

- Infer tăng mạnh hơn vì khâu chuẩn bị ảnh trên CPU gần như biến mất, đưa thời gian về sát mức GPU compute (~3.7 ms).
- Train trước đó chỉ mất ~27% thời gian chờ dữ liệu và bị chi phối bởi ~18 ms compute fp32 batch 16 cùng `loss.item()`.

## Lượt 2 · infer-batch

Chẩn đoán trước khi sửa

Nút thắt mình thấy

- Infer giờ bị chặn ngay ở GPU do batch size quá nhỏ (16 ảnh 64×64) trên T4: khoảng 3.7 ms tính toán chủ yếu là chi phí mở ~20 kernel nhỏ mỗi batch chứ không phải tải tính toán thật.
- Hiện infer (2.31×) và train (1.51×) vẫn dưới ngưỡng tự kiểm (≥ 3× và ≥ 1.8×), cần lượt tối ưu tiếp theo trên GPU.

Đổi gì

- `INFER_BATCH` 16 → 256, commit `e3b31d1`, `pipeline_sha` `7b60ac655699179c`.

Số trước/sau

- Tăng batch size inference giúp thông lượng infer vọt từ 3658 → 8818 img/s (5.58× so với baseline, vượt ngưỡng ≥ 3×), cold 0.2 s và agreement 0.996 (≥ 0.98).
- Đánh đổi đi kèm là độ trễ mỗi batch tăng theo kích thước batch (p50/p95 từ 3.68/5.26 ms → 26.46/26.78 ms), nhưng chi phí tính trên từng ảnh giảm mạnh.
- Ở pha train (không đổi cấu hình ở lượt này), kết quả dao động nhẹ từ 1151 → 1092 img/s (1.43×, epoch 8.7 s → 9.2 s) do nhiễu đo lường tự nhiên trên GPU dùng chung.

## Lượt 3 · amp

Chẩn đoán trước khi sửa

Nút thắt mình thấy

- Infer đã đạt mục tiêu (5.58× ≥ 3×), điểm nghẽn duy nhất còn lại là pha train mới đạt 1.43× (dưới ngưỡng ≥ 1.8×).
- Train vẫn bị giới hạn bởi tính toán FP32 ở batch nhỏ (16) và đồng bộ host-device (`loss.item()` mỗi bước), nên lượt 3 cần tối ưu trực tiếp tốc độ train (tăng batch size train, dùng AMP FP16 trên Tensor Core của T4 và giảm đồng bộ từng bước).

Đổi gì

- Chỉ bật AMP: train chạy forward/loss trong `torch.autocast(fp16)` với `GradScaler`; infer chạy model trong autocast fp16 (tiền xử lý vẫn fp32). Commit `16b6972`, `pipeline_sha` `8d2d351481b317f3`.

Số trước/sau

- Bật AMP FP16 giúp infer bứt phá từ 8818 → 21201 img/s (13.41× baseline), đồng thời kéo độ trễ mỗi batch giảm gần 3 lần (p50/p95 từ 26.46/26.78 ms → 9.09/9.90 ms), cold 0.2 s và agreement 0.996 (≥ 0.98).
- Tuy nhiên, train không tăng mà giảm nhẹ từ 1092 → 1027 img/s (1.35×, epoch 9.2 s → 9.7 s).

Vì sao (thay đổi không giúp gì cho train)

- Batch train vẫn giữ ở mức nhỏ (16) nên chi phí ép kiểu (cast) và GradScaler của AMP lớn hơn lợi ích tính toán trên Tensor Core, cộng thêm đồng bộ `loss.item()` mỗi bước.

## Lượt 4 · train-batch32

Chẩn đoán trước khi sửa

Nút thắt mình thấy

- Infer đã vượt xa mục tiêu (13.41× ≥ 3×), điểm nghẽn duy nhất còn lại là train (1.35×, cần ≥ 1.8×).
- Với batch train 16 quá nhỏ, GPU T4 không đủ tải để khai thác AMP và vẫn bị chặn bởi chi phí khởi động kernel cùng đồng bộ host-device (`loss.item()`).
- Lượt 4 cần tăng batch size train (và bỏ đồng bộ `loss.item()` mỗi bước) để tận dụng tối đa Tensor Core và đạt ngưỡng ≥ 1.8×.

Đổi gì

- Chỉ đổi `BATCH_SIZE` 16 → 32 (số bước 625 → 313), giữ nguyên lr và AMP. Commit `61f0bfa`, `pipeline_sha` `93712f602e2a1e06`.

Số trước/sau

- Tăng batch size train lên 32 giúp train bứt phá từ 1027 → 1974 img/s (2.59× baseline, vượt ngưỡng ≥ 1.8×, epoch giảm còn 5.1 s, loss về 1.781 ở step 300).
- Infer giữ mức cao 21480 img/s (13.59× baseline), p50/p95 9.32 / 10.25 ms, cold 0.2 s và agreement 0.998 (≥ 0.98).

Vì sao

- Train tăng mạnh vì batch lớn hơn giảm tần suất khởi động kernel/optimizer step trên mỗi ảnh và giúp GPU T4 khai thác hiệu quả AMP + Tensor Core hơn (ít bị lấn át bởi chi phí cast/GradScaler và đồng bộ host-device như ở batch 16).

<!-- Lặp lại khối "Lượt N" cho mỗi tag tiếp theo. Bắt buộc có ít nhất một lượt KHÔNG giúp gì, kèm giải thích bằng số. -->

## Lượt được export

- Chọn `train-batch32` vì đây là cấu hình hoàn chỉnh duy nhất đạt đồng thời cả hai ngưỡng tự kiểm trên T4 (train 2.59× ≥ 1.8× và infer 13.59× ≥ 3×) đồng thời giữ agreement cao nhất (0.998 ≥ 0.98) và cold 0.2 s.
- Kết quả export: [`results/s1.json`](../../results/s1.json).
