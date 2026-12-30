# -*- coding: utf-8 -*-
"""
run_report.py — Chạy pipeline lọc nhiễu 2 tầng, thực nghiệm đối chứng (Ablation & Multi-SNR)
và xuất báo cáo HTML + các file WAV đã cân bằng RMS để nghe kiểm chứng.
"""

import os
import time
import numpy as np
from dsp_core import (
    ALPHA_MAX, ALPHA_MIN, BETA_FLOOR, FIR_TAPS, FRAME_SIZE, FS,
    F_HIGH, F_LOW, HOP_SIZE, TARGET_SNR_DB,
    apply_fir_zero_delay, compute_metrics, design_fir_bandpass,
    inject_white_noise, load_wav, match_rms, save_wav, stft_denoise,
)

OUTPUT_DIR = "dsp_output"
INPUT_WAV = "clean_voice.wav"


def _format_rows(metrics_rows, highlight_key="Wiener Smooth"):
    trs = []
    for name, m in metrics_rows:
        hl = ' class="hl"' if highlight_key in name else ""
        trs.append(
            f"<tr{hl}><td><b>{name}</b></td>"
            f"<td>{m['snr']:.2f} dB</td>"
            f"<td>{m['seg_snr']:.2f} dB</td>"
            f"<td>{m['si_sdr']:.2f} dB</td>"
            f"<td>{m['rmse']:.4f}</td>"
            f"<td>{m['corr']:.4f}</td></tr>"
        )
    return "".join(trs)


def write_html(path, main_rows, stress_rows, dur_sec, file_info):
    cb = int(time.time())
    html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<title>Lọc nhiễu trắng giọng nói (FIR + Berouti vs Wiener Smooth)</title>
<style>
  body {{ font-family: "Segoe UI", Arial, sans-serif; background: #f8fafc; color: #0f172a; margin: 0; padding: 20px; }}
  .wrap {{ max-width: 980px; margin: 0 auto; }}
  .card {{ background: #fff; border: 1.5px solid #cbd5e1; border-radius: 10px; padding: 18px 22px; margin-bottom: 16px; }}
  .head {{ background: #0f172a; color: #fff; border: none; }}
  .head h1 {{ margin: 0 0 6px; font-size: 22px; }}
  .head p {{ margin: 0; color: #fde047; font-size: 14px; }}
  h2 {{ margin: 0 0 12px; font-size: 17px; border-left: 5px solid #2563eb; padding-left: 10px; }}
  .grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; }}
  .box {{ border: 1.5px solid #cbd5e1; border-radius: 8px; padding: 10px 12px; background: #f8fafc; }}
  .box.wide {{ grid-column: span 2; background: #fefce8; border-color: #eab308; }}
  .box label {{ display: block; font-weight: 700; margin-bottom: 6px; font-size: 14px; }}
  audio {{ width: 100%; height: 38px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 9px 10px; text-align: left; }}
  th {{ background: #0f172a; color: #fff; }}
  tr.hl {{ background: #fef9c3; font-weight: 700; }}
  .note {{ font-size: 13px; color: #475569; margin-top: 8px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="card head">
    <h1>Lọc Nhiễu Trắng Giọng Nói 2 Tầng (FIR + Berouti vs Wiener Smooth)</h1>
    <p>{file_info} | SNR vào: {TARGET_SNR_DB:.1f} dB | FIR N={FIR_TAPS} ({int(F_LOW)}–{int(F_HIGH)} Hz) | STFT M={FRAME_SIZE}, Hop={HOP_SIZE}, α∈[{ALPHA_MIN},{ALPHA_MAX}], β={BETA_FLOOR}</p>
  </div>

  <div class="card">
    <h2>Nghe đối chiếu tín hiệu ({dur_sec:.1f} giây — đã cân bằng RMS)</h2>
    <div class="grid">
      <div class="box"><label>1. Clean s[n] — Giọng gốc</label><audio controls src="01_clean_ref.wav?v={cb}"></audio></div>
      <div class="box"><label>2. Noisy x[n] — Nhiễu trắng SNR = {TARGET_SNR_DB:.1f} dB</label><audio controls src="02_noisy_input.wav?v={cb}"></audio></div>
      <div class="box"><label>3. Stage 1 y1[n] — FIR {int(F_LOW)}–{int(F_HIGH)} Hz (Bậc {FIR_TAPS-1})</label><audio controls src="03_stage1_fir.wav?v={cb}"></audio></div>
      <div class="box"><label>4. Stage 2 — FIR + Berouti thích nghi (STFT WOLA)</label><audio controls src="04_stage2_final.wav?v={cb}"></audio></div>
      <div class="box wide"><label>5. Stage 2 — FIR + Wiener Decision-Directed Smooth</label><audio controls src="05_stage2_wiener_smooth.wav?v={cb}"></audio></div>
    </div>
  </div>

  <div class="card">
    <h2>Chỉ số đánh giá chính tại SNR = {TARGET_SNR_DB:.1f} dB (so trực tiếp với Clean s[n] gốc)</h2>
    <table>
      <thead>
        <tr>
          <th>Tín hiệu / Cấu hình</th>
          <th>SNR toàn băng</th>
          <th>SegSNR (Active)</th>
          <th>SI-SDR</th>
          <th>RMSE</th>
          <th>Tương quan r</th>
        </tr>
      </thead>
      <tbody>{_format_rows(main_rows)}</tbody>
    </table>
    <p class="note">Ước lượng phổ nhiễu nhân quả (Causal VAD-gated EMA). Đồ thị PSD và dạng sóng đối chiếu trên MATLAB (<code>DSP.m</code>).</p>
  </div>

  <div class="card">
    <h2>Kiểm thử khắc nghiệt tại SNR = 0.0 dB (Ablation Study)</h2>
    <table>
      <thead>
        <tr>
          <th>Tín hiệu / Cấu hình</th>
          <th>SNR toàn băng</th>
          <th>SegSNR (Active)</th>
          <th>SI-SDR</th>
          <th>RMSE</th>
          <th>Tương quan r</th>
        </tr>
      </thead>
      <tbody>{_format_rows(stress_rows)}</tbody>
    </table>
  </div>
</div>
</body>
</html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)


def run_pipeline(clean_base, fs, snr_db, h):
    clean, noisy = inject_white_noise(clean_base, target_snr_db=snr_db, seed=42)
    y_stage1 = apply_fir_zero_delay(noisy, h)

    # Đối chứng STFT đơn thuần (không qua FIR) và 2 tầng (FIR + STFT)
    y_berouti_only = stft_denoise(noisy, FRAME_SIZE, HOP_SIZE, ALPHA_MIN, ALPHA_MAX, BETA_FLOOR, method="berouti")
    y_berouti_2st = stft_denoise(y_stage1, FRAME_SIZE, HOP_SIZE, ALPHA_MIN, ALPHA_MAX, BETA_FLOOR, method="berouti")
    y_wiener_2st = stft_denoise(y_stage1, FRAME_SIZE, HOP_SIZE, ALPHA_MIN, ALPHA_MAX, BETA_FLOOR, method="wiener_smooth")

    rows = [
        ("Noisy x[n]", compute_metrics(clean, noisy)),
        ("Stage 1 (FIR đơn thuần)", compute_metrics(clean, y_stage1)),
        ("STFT Berouti (không FIR)", compute_metrics(clean, y_berouti_only)),
        ("Stage 2 (FIR + Berouti)", compute_metrics(clean, y_berouti_2st)),
        ("Stage 2 (FIR + Wiener Smooth)", compute_metrics(clean, y_wiener_2st)),
    ]
    return clean, noisy, y_stage1, y_berouti_2st, y_wiener_2st, rows


def main():
    t0 = time.time()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.exists(INPUT_WAV):
        raise FileNotFoundError(f"Không tìm thấy '{INPUT_WAV}' cùng thư mục.")

    raw, fs = load_wav(INPUT_WAV, target_fs=FS)
    pk = float(np.max(np.abs(raw))) or 1.0
    # Chuẩn hóa biên độ gốc về 0.50 để tránh clip kể cả khi trộn nhiễu ở 0 dB
    clean_base = raw * (0.50 / pk)
    dur_sec = len(clean_base) / float(fs)
    file_info = f"File: {INPUT_WAV} | fs = {fs} Hz | {dur_sec:.1f} s"

    h = design_fir_bandpass(FIR_TAPS, F_LOW, F_HIGH, fs)

    clean, noisy, y_s1, y_berouti, y_wiener, main_rows = run_pipeline(clean_base, fs, TARGET_SNR_DB, h)
    _, _, _, _, _, stress_rows = run_pipeline(clean_base, fs, 0.0, h)

    save_wav(os.path.join(OUTPUT_DIR, "01_clean_ref.wav"), clean, fs)
    save_wav(os.path.join(OUTPUT_DIR, "02_noisy_input.wav"), noisy, fs)
    save_wav(os.path.join(OUTPUT_DIR, "03_stage1_fir.wav"), match_rms(y_s1, clean), fs)
    save_wav(os.path.join(OUTPUT_DIR, "04_stage2_final.wav"), match_rms(y_berouti, clean), fs)
    save_wav(os.path.join(OUTPUT_DIR, "05_stage2_wiener_smooth.wav"), match_rms(y_wiener, clean), fs)

    report_path = os.path.join(OUTPUT_DIR, "dsp_visual_report.html")
    write_html(report_path, main_rows, stress_rows, dur_sec, file_info)

    print(f"Xong sau {time.time() - t0:.2f}s | {file_info}")
    print(f"--- Ket qua tai SNR = {TARGET_SNR_DB:.1f} dB ---")
    for name, m in main_rows:
        print(
            f"  {name:<30} | SNR: {m['snr']:6.2f} dB | SegSNR: {m['seg_snr']:6.2f} dB "
            f"| SI-SDR: {m['si_sdr']:6.2f} dB | RMSE: {m['rmse']:.4f} | r: {m['corr']:.4f}"
        )
    print("--- Kiem thu khac nghiet tai SNR = 0.0 dB ---")
    for name, m in stress_rows:
        print(
            f"  {name:<30} | SNR: {m['snr']:6.2f} dB | SegSNR: {m['seg_snr']:6.2f} dB "
            f"| SI-SDR: {m['si_sdr']:6.2f} dB | RMSE: {m['rmse']:.4f} | r: {m['corr']:.4f}"
        )
    print(f"Báo cáo HTML: {os.path.abspath(report_path)}")


if __name__ == "__main__":
    main()
