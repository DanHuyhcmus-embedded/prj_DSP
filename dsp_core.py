# -*- coding: utf-8 -*-
"""
dsp_core.py — Lõi xử lý tín hiệu số (chỉ dùng NumPy + thư viện chuẩn Python).

Pipeline lọc nhiễu 2 tầng:
  - Tầng 1: Bộ lọc thông dải FIR cửa sổ Hamming bậc 400 (khử trễ nhóm chính xác).
  - Tầng 2: STFT/ISTFT chuẩn WOLA (cửa sổ sqrt-Hann đối xứng) kết hợp:
      + Ước lượng phổ nhiễu nhân quả (Causal Minimum-Tracking / VAD-gated).
      + Trừ phổ Berouti (1979) thích nghi theo SNR khung + làm mượt phổ.
      + Bộ lọc Wiener Decision-Directed (Ephraim-Malah, 1984) làm mượt theo thời gian.
"""

import os
import wave
import numpy as np

FS = 16000
TARGET_SNR_DB = 5.0
F_LOW, F_HIGH = 120.0, 3400.0
FIR_TAPS = 401          # Bậc 400 => dải chuyển tiếp ~132 Hz, cắt tốt tại 120 Hz
FRAME_SIZE = 512        # 32 ms ở fs = 16 kHz
HOP_SIZE = 256          # Chồng lấp 50%
ALPHA_MIN = 1.0
ALPHA_MAX = 4.0
BETA_FLOOR = 0.02


def _hann_periodic(n):
    k = np.arange(n, dtype=np.float64)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * k / n)


def load_wav(path, target_fs=FS):
    """Đọc file WAV PCM (8/16/32-bit), chuyển mono, chuẩn hóa [-1, 1] và resample nếu cần."""
    with wave.open(path, "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        fs = wf.getframerate()
        n_frames = wf.getnframes()
        raw_bytes = wf.readframes(n_frames)

    if sampwidth == 1:
        data = (np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif sampwidth == 2:
        data = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float64) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw_bytes, dtype=np.int32).astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Không hỗ trợ định dạng WAV {sampwidth * 8}-bit.")

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)

    if fs != target_fs:
        new_len = int(round(len(data) * (float(target_fs) / float(fs))))
        x_old = np.linspace(0.0, 1.0, len(data), endpoint=False)
        x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
        data = np.interp(x_new, x_old, data)
        fs = target_fs

    return data, fs


def save_wav(path, samples, fs=FS):
    """Ghi mảng float64 [-1, 1] ra file WAV 16-bit PCM."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(fs))
        wf.writeframes(pcm.tobytes())


def match_rms(sig, ref, max_peak=0.95):
    """Cân bằng âm lượng theo RMS (công bằng khi nghe A/B), kèm bảo vệ chống clip."""
    ref_rms = float(np.sqrt(np.mean(ref ** 2)))
    sig_rms = float(np.sqrt(np.mean(sig ** 2))) + 1e-12
    out = sig * (ref_rms / sig_rms)
    pk = float(np.max(np.abs(out)))
    if pk > max_peak:
        out = out * (max_peak / pk)
    return out


def inject_white_noise(clean, target_snr_db=TARGET_SNR_DB, seed=42):
    """Trộn nhiễu trắng Gaussian theo đúng SNR mục tiêu, giữ nguyên mức năng lượng clean."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(len(clean))
    p_sig = float(np.sum(clean ** 2))
    p_noi = float(np.sum(noise ** 2)) or 1e-12
    gain = np.sqrt((p_sig / (10.0 ** (target_snr_db / 10.0))) / p_noi)
    noisy = clean + gain * noise
    return clean, noisy


def design_fir_bandpass(n_taps=FIR_TAPS, f_low=F_LOW, f_high=F_HIGH, fs=FS):
    """Thiết kế bộ lọc FIR thông dải pha tuyến tính bằng phương pháp cửa sổ Hamming."""
    if n_taps % 2 == 0:
        raise ValueError("n_taps phải là số lẻ để có trễ nhóm nguyên.")
    m = np.arange(n_taps, dtype=np.float64) - (n_taps - 1) / 2.0
    fc1 = f_low / float(fs)
    fc2 = f_high / float(fs)
    h_ideal = 2.0 * fc2 * np.sinc(2.0 * fc2 * m) - 2.0 * fc1 * np.sinc(2.0 * fc1 * m)
    win = np.hamming(n_taps)
    h = h_ideal * win
    # Chuẩn hóa độ lợi dải thông tại tần số trung tâm
    f_mid = 0.5 * (f_low + f_high) / float(fs)
    resp_mid = np.abs(np.sum(h * np.exp(-1j * 2.0 * np.pi * f_mid * np.arange(n_taps))))
    return h / (resp_mid + 1e-12)


def apply_fir_zero_delay(sig, h):
    """Lọc FIR nhanh qua miền tần số (FFT convolution) và bù chính xác trễ nhóm."""
    n_sig = len(sig)
    n_h = len(h)
    delay = (n_h - 1) // 2
    n_fft = 1 << int(np.ceil(np.log2(n_sig + n_h - 1)))
    y_full = np.fft.irfft(np.fft.rfft(sig, n=n_fft) * np.fft.rfft(h, n=n_fft), n=n_fft)
    return y_full[delay:delay + n_sig]


def _stft_wola(sig, frame_size=FRAME_SIZE, hop_size=HOP_SIZE):
    """Phân tích STFT với cửa sổ sqrt(Hann) chuẩn WOLA."""
    win = np.sqrt(_hann_periodic(frame_size))
    pad_sig = np.concatenate([np.zeros(hop_size), sig, np.zeros(frame_size)])
    n_frames = 1 + (len(pad_sig) - frame_size) // hop_size
    idx = np.arange(frame_size)[None, :] + (np.arange(n_frames) * hop_size)[:, None]
    frames = pad_sig[idx] * win[None, :]
    spec = np.fft.rfft(frames, n=frame_size, axis=1)  # (n_frames, n_bins)
    return spec, win, len(pad_sig)


def _istft_wola(spec, win, pad_len, orig_len, frame_size=FRAME_SIZE, hop_size=HOP_SIZE):
    """Tổng hợp ISTFT với cửa sổ tổng hợp đối xứng sqrt(Hann) và chuẩn hóa năng lượng cửa sổ."""
    frames_rec = np.fft.irfft(spec, n=frame_size, axis=1) * win[None, :]
    n_frames = frames_rec.shape[0]
    ola = np.zeros(pad_len, dtype=np.float64)
    w_norm = np.zeros(pad_len, dtype=np.float64)
    win_sq = win ** 2
    for i in range(n_frames):
        s = i * hop_size
        ola[s:s + frame_size] += frames_rec[i]
        w_norm[s:s + frame_size] += win_sq
    valid = w_norm > 1e-8
    ola[valid] /= w_norm[valid]
    return ola[hop_size:hop_size + orig_len]


def _estimate_noise_psd_causal(power_spec, init_frames=5, smooth_up=0.98, ratio_thresh=2.2):
    """
    Ước lượng phổ công suất nhiễu nhân quả (Causal VAD-gated Exponential Moving Average).
    Chỉ sử dụng dữ liệu từ quá khứ đến khung hiện tại (không nhìn trước tương lai).
    """
    n_frames, n_bins = power_spec.shape
    noise_psd = np.zeros_like(power_spec)
    # Khởi tạo an toàn từ một số khung đầu tiên
    n_init = min(init_frames, n_frames)
    cur_noise = np.median(power_spec[:n_init], axis=0) + 1e-12

    for i in range(n_frames):
        frame_p = power_spec[i]
        # Kiểm tra tỷ số năng lượng tức thời so với nền nhiễu hiện tại (chỉ tính vùng có tín hiệu)
        active = cur_noise > 1e-10
        if np.any(active):
            snr_ratio = float(np.sum(frame_p[active]) / (np.sum(cur_noise[active]) + 1e-12))
        else:
            snr_ratio = 1.0

        if snr_ratio < ratio_thresh:
            # Khung nhiễu / khoảng lặng: cập nhật nhanh hơn
            cur_noise = 0.85 * cur_noise + 0.15 * frame_p
        else:
            # Khung có tiếng nói: theo dõi tối thiểu chậm (minimum tracking)
            cur_noise = np.minimum(cur_noise * 1.005, smooth_up * cur_noise + (1.0 - smooth_up) * frame_p)
        noise_psd[i] = np.maximum(cur_noise, 1e-12)
    return noise_psd


def stft_denoise(
    sig,
    frame_size=FRAME_SIZE,
    hop_size=HOP_SIZE,
    alpha_min=ALPHA_MIN,
    alpha_max=ALPHA_MAX,
    beta=BETA_FLOOR,
    method="berouti",
):
    """
    Khử nhiễu trong miền STFT:
      - method='berouti': Trừ phổ công suất Berouti (1979) với alpha thích nghi theo SNR khung
                          + làm mượt phổ công suất 3 khung chống musical noise.
      - method='wiener_smooth': Bộ lọc Wiener Decision-Directed (Ephraim-Malah, 1984)
                                với làm mượt hệ số khuếch đại G theo thời gian.
    """
    spec, win, pad_len = _stft_wola(sig, frame_size, hop_size)
    mag = np.abs(spec)
    phase = np.angle(spec)
    power = mag ** 2

    noise_psd = _estimate_noise_psd_causal(power)
    n_frames, n_bins = power.shape

    if method == "wiener_smooth":
        a_dd = 0.98
        g_smooth_coef = 0.70
        g_min = np.sqrt(beta)
        gain_mat = np.ones((n_frames, n_bins), dtype=np.float64)
        prev_clean_psd = power[0].copy()
        prev_gain = np.ones(n_bins, dtype=np.float64)

        for i in range(n_frames):
            gamma = power[i] / (noise_psd[i] + 1e-12)
            if i == 0:
                xi = np.maximum(gamma - 1.0, 0.0)
            else:
                xi = a_dd * (prev_clean_psd / (noise_psd[i] + 1e-12)) + (1.0 - a_dd) * np.maximum(gamma - 1.0, 0.0)
            g_inst = np.maximum(xi / (1.0 + xi + 1e-12), g_min)
            g_cur = g_smooth_coef * prev_gain + (1.0 - g_smooth_coef) * g_inst
            gain_mat[i] = g_cur
            prev_gain = g_cur
            prev_clean_psd = (g_cur ** 2) * power[i]

        mag_clean = gain_mat * mag
    else:
        # Làm mượt phổ công suất theo thời gian (3 khung nhân quả: [i-2, i-1, i]) giảm musical noise
        power_sm = np.zeros_like(power)
        for i in range(n_frames):
            s = max(0, i - 2)
            power_sm[i] = np.mean(power[s:i + 1], axis=0)

        # Alpha thích nghi theo SNR hậu nghiệm của từng khung (Berouti et al., 1979)
        frame_snr_db = 10.0 * np.log10(
            (np.sum(power_sm, axis=1) + 1e-12) / (np.sum(noise_psd, axis=1) + 1e-12)
        )
        alpha = np.clip(alpha_max - frame_snr_db * ((alpha_max - alpha_min) / 20.0), alpha_min, alpha_max)
        power_clean = np.maximum(power_sm - alpha[:, None] * noise_psd, beta * noise_psd)
        mag_clean = np.sqrt(power_clean)

    spec_clean = mag_clean * np.exp(1j * phase)
    return _istft_wola(spec_clean, win, pad_len, len(sig), frame_size, hop_size)


def compute_metrics(clean, est, frame_size=FRAME_SIZE, hop_size=HOP_SIZE):
    """
    Tính các thước đo đánh giá trung thực trên tín hiệu gốc (KHÔNG lọc clean):
      - snr: SNR toàn băng (dB)
      - seg_snr: Segmental SNR (dB) trên các khung có tiếng nói
      - si_sdr: Scale-Invariant Signal-to-Distortion Ratio (dB)
      - rmse: Sai số toàn phương trung bình
      - corr: Hệ số tương quan Pearson (có bảo vệ khi phương sai = 0)
    """
    err = est - clean
    snr = 10.0 * np.log10((np.sum(clean ** 2) + 1e-12) / (np.sum(err ** 2) + 1e-12))
    rmse = float(np.sqrt(np.mean(err ** 2)))

    c_std = float(np.std(clean))
    e_std = float(np.std(est))
    if c_std < 1e-12 or e_std < 1e-12:
        corr = 0.0
    else:
        corr = float(np.mean(((clean - np.mean(clean)) / c_std) * ((est - np.mean(est)) / e_std)))

    # SI-SDR
    alpha_scale = np.dot(est, clean) / (np.dot(clean, clean) + 1e-12)
    s_target = alpha_scale * clean
    e_noise = est - s_target
    si_sdr = 10.0 * np.log10((np.sum(s_target ** 2) + 1e-12) / (np.sum(e_noise ** 2) + 1e-12))

    # Segmental SNR trên các khung hoạt động (năng lượng > -35 dB so với đỉnh khung)
    n_frames = max(1, 1 + (len(clean) - frame_size) // hop_size)
    seg_snrs = []
    frame_energies = np.array([
        np.mean(clean[i * hop_size:i * hop_size + frame_size] ** 2) for i in range(n_frames)
    ])
    thresh = np.max(frame_energies) * (10.0 ** (-35.0 / 10.0))
    for i in range(n_frames):
        if frame_energies[i] > thresh:
            s = i * hop_size
            c_fr = clean[s:s + frame_size]
            e_fr = err[s:s + frame_size]
            fr_snr = 10.0 * np.log10((np.sum(c_fr ** 2) + 1e-12) / (np.sum(e_fr ** 2) + 1e-12))
            seg_snrs.append(np.clip(fr_snr, -10.0, 35.0))
    seg_snr = float(np.mean(seg_snrs)) if seg_snrs else float(snr)

    return {
        "snr": float(snr),
        "seg_snr": seg_snr,
        "si_sdr": float(si_sdr),
        "rmse": rmse,
        "corr": corr,
    }
