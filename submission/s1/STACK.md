# S1 · STACK — từ phần cứng đến framework

Nguồn: [`results/env.json`](../../results/env.json) (`python run.py check env` trên Colab) và `nvidia-smi` cùng phiên.

## Chuỗi stack trên máy đo

```
┌───────────────────────────────────────────────────────────────┐
│ Code của mình      lab/s1/pipeline.py (ResNet-18, torchvision)│
├───────────────────────────────────────────────────────────────┤
│ Framework          PyTorch 2.14.1+cu130 · Python 3.13.16      │
├───────────────────────────────────────────────────────────────┤
│ Thư viện GPU       cuDNN 9.28.0 (92800) · cuBLAS              │
│ (đóng gói trong wheel)                                        │
├───────────────────────────────────────────────────────────────┤
│ CUDA runtime       13.0 (torch.version.cuda, wheel cu130)     │
├───────────────────────────────────────────────────────────────┤
│ Driver NVIDIA      580.82.07 · hỗ trợ CUDA tối đa 13.0        │
│                    (user-mode libcuda.so + kernel module)     │
├───────────────────────────────────────────────────────────────┤
│ Hệ điều hành       Linux 6.6.159+ · x86_64 · 2 vCPU           │
├───────────────────────────────────────────────────────────────┤
│ Phần cứng          Tesla T4 (Turing) · compute capability 7.5 │
│                    (sm_75) · 15360 MiB · 70 W                 │
└───────────────────────────────────────────────────────────────┘
```

Quan hệ giữa các tầng:

- **Driver ↔ runtime:** driver 580.82.07 báo "CUDA Version: 13.0", tức hỗ trợ runtime tới 13.0. Wheel đang dùng là `cu130`, nằm đúng trong giới hạn nên `cuda_available: true`.
- **Runtime/thư viện ↔ phần cứng:** kernel trong PyTorch, cuDNN, cuBLAS phải được build cho kiến trúc `sm_75`, hoặc có PTX đủ thấp để driver JIT lên `sm_75`.
- **CPU:** máy chỉ có 2 vCPU. Mọi việc chạy trên CPU (decode, resize, normalize ảnh trong `Dataset`) cạnh tranh trên 2 core này.

## Câu 1 · Wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ

**Hiện tượng:** `torch.cuda.is_available()` trả về `False`, kèm cảnh báo dạng *"The NVIDIA driver on your system is too old (found version …)"*. Nếu cố gọi CUDA, lỗi là `cudaErrorInsufficientDriver`: *"CUDA driver version is insufficient for CUDA runtime version"*.

**Tầng lỗi:** giữa **CUDA runtime** (đóng trong wheel) và **driver** (`libcuda.so`). GPU và PyTorch không hỏng. Driver cũ không hiểu API của runtime mới.

**Ví dụ trên máy này:** driver 580.82.07 chỉ hỗ trợ tới 13.0. Một wheel build cho major CUDA mới hơn 13 sẽ không khởi tạo được GPU.

**Sắc thái:** từ CUDA 11 có *minor version compatibility*. Runtime 13.x mới hơn driver 13.0 thường vẫn chạy, trừ tính năng cần driver mới (ví dụ JIT PTX mới hơn). Khác major thì hỏng chắc chắn.

**Cách sửa:** nâng driver, hoặc cài wheel build cho CUDA cũ hơn (ví dụ `cu126`).

## Câu 2 · Image chỉ build cho `sm_90` chạy trên GPU này

**Hiện tượng:** T4 là `sm_75` (compute capability 7.5). Mã máy SASS build cho `sm_90` (Hopper, H100) **không chạy ngược về kiến trúc cũ hơn**. PTX `compute_90` cũng không JIT xuống `sm_75` được vì dùng lệnh T4 không có.

- PyTorch import được, `torch.cuda.is_available()` có thể vẫn `True` vì driver và runtime khớp. PyTorch cảnh báo *"Tesla T4 with CUDA capability sm_75 is not compatible with the current PyTorch installation…"*.
- Khi chạy kernel đầu tiên: `RuntimeError: CUDA error: no kernel image is available for execution on the device` (`cudaErrorNoKernelImageForDevice`).

**Tầng lỗi:** giữa **mã kernel đã biên dịch** (framework/thư viện trong image) và **phần cứng GPU**. Driver và runtime vẫn đúng, nhưng không có kernel cho kiến trúc này.

**Cách sửa:** dùng image/wheel có `sm_75` trong danh sách kiến trúc (`TORCH_CUDA_ARCH_LIST` chứa `7.5`), hoặc có PTX ở mức ≤ `compute_75` để JIT.

## Kiểm tra lại trên máy

```python
import torch
print(torch.__version__, torch.version.cuda, torch.backends.cudnn.version())
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
print(torch.cuda.get_arch_list())   # danh sách sm_* mà wheel có kernel
```
