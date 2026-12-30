# Lọc Nhiễu Trắng Giọng Nói 2 Tầng (FIR + STFT WOLA)

Dự án thực hiện khử nhiễu trắng Gaussian trên tín hiệu giọng nói bằng kiến trúc lọc **2 tầng** (Python thuần NumPy và bản đối chiếu MATLAB):

- **Tầng 1 (Tiền lọc miền thời gian):** Bộ lọc thông dải **FIR cửa sổ Hamming bậc 400** (`120 Hz – 3400 Hz`, `N = 401` hệ số), tích chập nhanh qua FFT và bù chính xác trễ nhóm (`D = 200` mẫu).
- **Tầng 2 (Khử nhiễu miền tần số–thời gian STFT WOLA):**
  - Cửa sổ phân tích/tổng hợp đối xứng `sqrt(Hann)`, `FRAME_SIZE = 512` (32 ms @ 16 kHz), `HOP_SIZE = 256` (chồng lấp 50%).
  - Ước lượng phổ công suất nhiễu nhân quả (**Causal VAD-gated EMA**), không nhìn trước tương lai.
  - Hỗ trợ 2 phương pháp khử nhiễu:
    1. **Berouti (1979) thích nghi:** Trừ phổ công suất với hệ số `α ∈ [1.0, 4.0]` thay đổi theo SNR từng khung, sàn phổ `β = 0.02`, kết hợp làm mượt 3 khung nhân quả để giảm *musical noise*.
    2. **Wiener Decision-Directed Smooth (Ephraim–Malah, 1984):** Ước lượng SNR tiên nghiệm theo hướng quyết định (`a_dd = 0.98`) và làm mượt hệ số khuếch đại theo thời gian (`g_smooth = 0.70`).

---

## Cấu trúc thư mục

```text
Loc_Am_Thanh/
├── dsp_core.py       # Lõi DSP (đọc/ghi WAV, trộn nhiễu, FIR, STFT WOLA, tính metrics)
├── run_report.py     # Chạy pipeline & kiểm thử đối chứng (SNR 5.0 dB và 0.0 dB), xuất HTML + WAV
├── web_server.py     # Mở HTTP server cục bộ để nghe và xem báo cáo trực quan
├── DSP.m             # Phiên bản MATLAB đồng bộ tham số, kèm vẽ đồ thị dạng sóng và PSD
├── clean_voice.wav   # File âm thanh giọng nói gốc đầu vào
├── hat.mp3           # File âm thanh mẫu bổ sung
└── dsp_output/       # Thư mục chứa file WAV đầu ra và báo cáo dsp_visual_report.html
```

---

## Yêu cầu môi trường

### Python
- **Python 3.8+** (đã kiểm tra trên Python 3.10.12)
- **NumPy** (`pip install numpy`)
- Các thư viện chuẩn Python (`os`, `wave`, `time`, `http.server`, `socketserver`)

### MATLAB (tùy chọn, để chạy `DSP.m`)
- MATLAB có Signal Processing Toolbox (`fir1`, `hamming`, `hann`, `pwelch`, `audioread`, `audiowrite`).

---

## Hướng dẫn sử dụng

### 1. Chạy pipeline lọc nhiễu và tạo báo cáo (Python)

Đặt file giọng nói cần xử lý tên là `clean_voice.wav` (hoặc sửa biến `INPUT_WAV` trong `run_report.py`), sau đó chạy:

```bash
python3 run_report.py
```

Sau khi chạy xong, chương trình sẽ:
- In bảng chỉ số đánh giá (**SNR toàn băng**, **SegSNR**, **SI-SDR**, **RMSE**, **Hệ số tương quan r**) tại `SNR = 5.0 dB` và `SNR = 0.0 dB` cho các cấu hình đối chứng:
  - `Noisy x[n]`
  - `Stage 1 (FIR đơn thuần)`
  - `STFT Berouti (không FIR)`
  - `Stage 2 (FIR + Berouti)`
  - `Stage 2 (FIR + Wiener Smooth)`
- Xuất 5 file WAV đã cân bằng âm lượng theo RMS vào thư mục `dsp_output/`:
  - `01_clean_ref.wav` — Giọng gốc
  - `02_noisy_input.wav` — Tín hiệu trộn nhiễu trắng
  - `03_stage1_fir.wav` — Sau tầng 1 (FIR)
  - `04_stage2_final.wav` — Sau tầng 2 (FIR + Berouti)
  - `05_stage2_wiener_smooth.wav` — Sau tầng 2 (FIR + Wiener Smooth)
- Xuất báo cáo trực quan `dsp_output/dsp_visual_report.html`.

### 2. Mở giao diện web để nghe đối chiếu A/B

Chạy server cục bộ:

```bash
python3 web_server.py
```

Sau đó mở trình duyệt tại địa chỉ:

```text
http://127.0.0.1:8000/dsp_visual_report.html
```

Nhấn `Ctrl + C` trong terminal để dừng server khi xong.

### 3. Chạy trên MATLAB (tùy chọn)

Mở MATLAB tại thư mục dự án và chạy script `DSP.m`:

```matlab
DSP
```

Script sẽ thực hiện pipeline tương đương `run_report.py`, xuất các file WAV vào `dsp_output/`, in bảng chỉ số ra Command Window và vẽ 2 biểu đồ:
1. Dạng sóng theo thời gian (`Clean`, `Noisy`, `Stage 1`, `Stage 2`).
2. So sánh mật độ phổ công suất trung bình (**PSD**).

---

## Tham số mặc định (`dsp_core.py` & `DSP.m`)

| Tham số | Giá trị | Ý nghĩa |
|---|---|---|
| `FS` | `16000` Hz | Tần số lấy mẫu mục tiêu |
| `TARGET_SNR_DB` | `5.0` dB | Mức SNR nhiễu trắng kiểm thử chính |
| `F_LOW`, `F_HIGH` | `120` – `3400` Hz | Dải thông bộ lọc FIR |
| `FIR_TAPS` | `401` (bậc `400`) | Số hệ số bộ lọc FIR Hamming |
| `FRAME_SIZE` / `HOP_SIZE` | `512` / `256` | Kích thước khung STFT (32 ms) và bước nhảy (50% overlap) |
| `ALPHA_MIN`, `ALPHA_MAX` | `1.0`, `4.0` | Giới hạn hệ số trừ quá mức Berouti |
| `BETA_FLOOR` | `0.02` | Sàn phổ (2%) chống triệt tiêu hoàn toàn |
