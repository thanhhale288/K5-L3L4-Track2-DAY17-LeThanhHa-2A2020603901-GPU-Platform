# OCR hóa đơn cho 3,000 cửa hàng nhỏ

Số liệu máy kiểm nằm trong [design.yaml](design.yaml); manifest trong [manifests/](manifests/). Bằng chứng: [results/s1.json](../../results/s1.json), [results/s2.json](../../results/s2.json).

## 1. Ứng dụng và tải

- 3,000 cửa hàng (100× pilot 30), 200 hóa đơn/ngày/cửa hàng, tức 600,000 hóa đơn/ngày.
- 60% dồn vào giờ chốt sổ 17:00–19:00 (7,200 s) → λ peak = 50 rps.
- Trung bình 13.9 rps, tỷ lệ đỉnh/trung bình 3.6×.
- SLO p95 = 3 s.
- Nếu giả định sai và peak gấp đôi (100 rps), ocr-gpu cần ⌈100/12⌉ = 9 replica.

## 2. Nút thắt nằm ở đâu, và bạn biết bằng cách nào

Đường đi của một request: upload-api (IO) → preprocess (CPU, Python thuần) → ocr-gpu (GPU) → field-extract (CPU).

- OCR (~20 hóa đơn/s/T4): quy đổi ước lượng từ S1 (ResNet-18 ảnh 64×64 đạt 21,480 img/s) sang ảnh 1024×1024 (256× pixel) và model nặng hơn ~4×.
- Preprocess (1 process/pod): Python thuần giữ GIL (S2: threads 1.06×, processes 5.30× với 8 process, s ≈ 0.07), nên scale bằng số pod.
- Autoscale theo queue: S2 cho thấy policy CPU có p95 chờ 134 s, còn policy queue chỉ 1 s.

## 3. Sizing

Công thức: replicas = ⌈λ · share / (X · ρ)⌉, Little: L = λ · W.

| Tầng | X (rps/replica) | ρ | Replicas peak | W | L = λW |
|---|---:|---:|---|---:|---:|
| upload-api | 100 | 0.7 | ⌈50/70⌉ = 1 | 0.05 s | 2.5 |
| preprocess | 10 | 0.7 | ⌈50/7⌉ = 8 | 0.10 s | 5 |
| ocr-gpu | 20 | 0.6 | ⌈50/12⌉ = 5 | 0.40 s | 20 |
| field-extract | 25 | 0.7 | ⌈50/17.5⌉ = 3 | 0.05 s | 2.5 |

- Giả định T_cold = 60 s cho GPU (pull image + CUDA context), khác với 0.19 s load weights đo ở S1.
- Headroom λ · T_cold = 50 × 60 = 3,000 hóa đơn.
- Giống S2 (T_cold = 40 s làm p95 chờ ~30 s), cần cron bật GPU trước lúc 16:45.

## 4. Kiến trúc

```
điện thoại ──► upload-api ──► [Redis queue] ──► preprocess ──► [Redis queue] ──► ocr-gpu ──► [Redis queue] ──► field-extract ──► sổ kho
               (IO)                              (CPU ×8)                         (T4 ×5)                        (CPU ×3)
```

- Tất cả các tầng là Deployment.
- KEDA scale theo độ dài queue.
- Không dùng CPU làm tín hiệu scale vì GPU chờ gom batch nên CPU thấp dù quá tải (giống CPU_PER_BUSY = 0.15 ở S2).

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào

- Dùng T4: rẻ, có Tensor Core FP16 (S1: AMP tăng infer 13.4×).
- Gán 1 GPU riêng cho mỗi pod (dedicated), tối đa 5 GPU lúc peak.
- Không dùng MIG (T4 không hỗ trợ) hay time-slicing (tranh chấp làm lệch p95).
- Dùng Kueue khi chia quota giữa nhiều team.

## 6. Manifest

- [ocr-gpu-deployment.yaml](manifests/ocr-gpu-deployment.yaml): nvidia.com/gpu: 1, startupProbe tối đa 120 s, readinessProbe /ready chỉ trả 200 khi weights đã nạp lên GPU.
- [ocr-gpu-scaledobject.yaml](manifests/ocr-gpu-scaledobject.yaml): KEDA scale theo queue (ngưỡng 12 = X · ρ) và cron 16:45.
- [preprocess-deployment.yaml](manifests/preprocess-deployment.yaml): scale pod theo queue tiền xử lý.

## 7. Khi nó hỏng

| Tình huống | Phát hiện | Phản ứng |
|---|---|---|
| Ảnh mờ lúc chốt sổ | Confidence thấp, số lần retry tăng | Queue riêng / tiền xử lý nhẹ, yêu cầu chụp lại nếu lỗi |
| Tăng tải 17:00 nhanh hơn cold start | Queue tăng nhanh, p95 leo thang | Cron 16:45 giữ warm replica |
| Mẫu hóa đơn đổi | Tỷ lệ lỗi parse/schema tăng | Đẩy vào queue kiểm duyệt, bật fallback rule/prompt |
| Ảnh 12 MP hết VRAM | CUDA OOM, pod restart | Giới hạn/resize ảnh ở preprocess trước khi vào GPU |

## 8. Chi phí và một phương án rẻ hơn

- T4 giả định $0.53/giờ.
- 24–32 GPU-giờ/ngày (peak: 5 × 2 h + 1 × 22 h = 32).
- Chi phí GPU ~$0.028 / 1,000 hóa đơn (32 × 0.53 / 600).
- Phương án rẻ hơn: scale GPU về 0 ban đêm, tiết kiệm ~12 GPU-giờ/ngày, nhưng hóa đơn đầu sáng chịu 60 s cold start.
- OCR trên CPU chậm hơn ~10×; điểm hòa vốn nằm ở so sánh chi phí số pod CPU thêm với tiền GPU tiết kiệm được.
