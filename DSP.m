%% Loc nhieu trang giong noi 2 tang: FIR Hamming (bac 400) + STFT WOLA (Berouti thich nghi vs Wiener Smooth)
clear; clc; close all;
rng(42);

% 1. Cau hinh dong bo voi dsp_core.py
input_wav     = 'clean_voice.wav';
out_dir       = 'dsp_output';
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

target_snr_db = 5.0;        % Muc SNR kiem thu chinh (dB)
f_low         = 120;        % Hz
f_high        = 3400;       % Hz
fir_order     = 400;        % Bac 400 => 401 he so, tre nhom D = 200 mau (12.5 ms @ 16 kHz)
frame_len     = 512;        % Khung STFT (32 ms)
hop_len       = 256;        % Chong lap 50%
alpha_min     = 1.0;        % Gioi han duoi he so tru qua muc Berouti
alpha_max     = 4.0;        % Gioi han tren he so tru qua muc Berouti
beta          = 0.02;       % San pho 2% chong triet tieu hoan toan

% 2. Doc file goc va kiem tra thong so
[x_raw, fs] = audioread(input_wav);
if size(x_raw, 2) > 1
    x_raw = mean(x_raw, 2);
end
info = audioinfo(input_wav);
fprintf('File goc: %s | fs = %d Hz | %d-bit | %.2f s\n', ...
    input_wav, info.SampleRate, info.BitsPerSample, info.Duration);

% Chuan hoa bien do goc ve 0.50 de tranh clip khi tron nhieu o ca 0 dB
clean = x_raw / (max(abs(x_raw)) + 1e-12) * 0.50;

% 3. Tron nhieu trang Gaussian dung muc SNR muc tieu
noise_raw = randn(size(clean));
p_sig = sum(clean.^2);
p_noi = sum(noise_raw.^2) + 1e-12;
gain  = sqrt((p_sig / (10^(target_snr_db / 10))) / p_noi);
noisy = clean + gain * noise_raw;

% 4. Tang 1: Bo loc FIR thong dai Hamming bac 400 (bu tre nhom D = fir_order/2)
h = fir1(fir_order, [f_low f_high] / (fs/2), 'bandpass', hamming(fir_order + 1));
D = fir_order / 2;
y_tmp = filter(h, 1, [noisy; zeros(D, 1)]);
y_stage1 = y_tmp(D+1 : D+length(noisy));

% 5. Tang 2: STFT WOLA + Uoc luong nhieu nhan qua + Berouti thich nghi & Wiener Smooth
y_berouti_only = stft_denoise(noisy,    frame_len, hop_len, alpha_min, alpha_max, beta, 'berouti');
y_berouti      = stft_denoise(y_stage1, frame_len, hop_len, alpha_min, alpha_max, beta, 'berouti');
y_wiener_sm    = stft_denoise(y_stage1, frame_len, hop_len, alpha_min, alpha_max, beta, 'wiener_smooth');

% 6. Tinh chi so trung thuc so truc tiep voi Clean goc (khong loc Clean)
fprintf('\n--- Ket qua danh gia tai SNR = %.1f dB ---\n', target_snr_db);
print_metrics('Noisy x[n]',               clean, noisy,          frame_len, hop_len);
print_metrics('Stage 1 (FIR don thuan)',  clean, y_stage1,       frame_len, hop_len);
print_metrics('STFT Berouti (khong FIR)', clean, y_berouti_only, frame_len, hop_len);
print_metrics('Stage 2 (FIR + Berouti)',  clean, y_berouti,      frame_len, hop_len);
print_metrics('Stage 2 (FIR + WienerSm)', clean, y_wiener_sm,    frame_len, hop_len);

% 7. Can bang am luong theo RMS (co bao ve dinh) truoc khi ghi WAV nghe doi chieu
y_s1_play  = match_rms(y_stage1,    clean, 0.95);
y_s2_play  = match_rms(y_berouti,   clean, 0.95);
y_ws_play  = match_rms(y_wiener_sm, clean, 0.95);

audiowrite(fullfile(out_dir, '01_clean_ref.wav'),          max(min(clean, 1), -1), fs, 'BitsPerSample', 16);
audiowrite(fullfile(out_dir, '02_noisy_input.wav'),        max(min(noisy, 1), -1), fs, 'BitsPerSample', 16);
audiowrite(fullfile(out_dir, '03_stage1_fir.wav'),         y_s1_play, fs, 'BitsPerSample', 16);
audiowrite(fullfile(out_dir, '04_stage2_final.wav'),         y_s2_play, fs, 'BitsPerSample', 16);
audiowrite(fullfile(out_dir, '05_stage2_wiener_smooth.wav'), y_ws_play, fs, 'BitsPerSample', 16);

% 8. Ve do thi dang song va PSD
t = (0:length(clean)-1) / fs;

figure('Name', 'Dang song', 'Color', 'w');
titles = {
    '1. Clean s[n] (Giong goc)',
    sprintf('2. Noisy x[n] (Nhieu trang, SNR = %.1f dB)', target_snr_db),
    sprintf('3. Stage 1 y_1[n] (FIR %d-%d Hz, bac %d)', f_low, f_high, fir_order),
    '4. Stage 2 y_2[n] (FIR + Berouti thich nghi)'
};
sigs   = {clean, noisy, y_s1_play, y_s2_play};
colors = {[0 0.45 0.2], [0.85 0 0], [0 0.25 0.85], [0.4 0 0.6]};

for k = 1:4
    ax = subplot(4, 1, k);
    plot(t, sigs{k}, 'Color', colors{k});
    ylim([-1 1]); grid on;
    set(ax, 'Color', 'w', 'XColor', 'k', 'YColor', 'k', 'GridColor', [0.7 0.7 0.7]);
    title(titles{k}, 'Color', 'k', 'FontWeight', 'bold');
    if k == 4
        xlabel('Thoi gian (s)', 'Color', 'k');
    end
end

figure('Name', 'So sanh Pho trung binh (dB)', 'Color', 'w');
ax2 = axes('Color', 'w', 'XColor', 'k', 'YColor', 'k', 'GridColor', [0.7 0.7 0.7]);
hold on; grid on;
[p_c, f_vec] = pwelch(clean,       hann(512), 256, 512, fs);
[p_n, ~]     = pwelch(noisy,       hann(512), 256, 512, fs);
[p_1, ~]     = pwelch(y_stage1,    hann(512), 256, 512, fs);
[p_2, ~]     = pwelch(y_berouti,   hann(512), 256, 512, fs);
[p_w, ~]     = pwelch(y_wiener_sm, hann(512), 256, 512, fs);
plot(f_vec, 10*log10(p_n + 1e-12), 'Color', [0.85 0 0], 'LineWidth', 1.2);
plot(f_vec, 10*log10(p_1 + 1e-12), 'Color', [0 0.25 0.85], 'LineWidth', 1.3);
plot(f_vec, 10*log10(p_2 + 1e-12), 'Color', [0.4 0 0.6], 'LineWidth', 1.6);
plot(f_vec, 10*log10(p_w + 1e-12), 'm--', 'LineWidth', 1.3);
plot(f_vec, 10*log10(p_c + 1e-12), 'Color', [0 0.5 0.2], 'LineStyle', '--', 'LineWidth', 1.6);
xlim([0 fs/2]);
xlabel('Tan so (Hz)', 'Color', 'k');
ylabel('PSD (dB/Hz)', 'Color', 'k');
title('So sanh pho cong suat trung binh (PSD)', 'Color', 'k', 'FontWeight', 'bold');
legend({'Noisy', 'Stage 1 (FIR)', 'Stage 2 (Berouti)', 'Stage 2 (Wiener Smooth)', 'Clean'}, ...
    'Color', 'w', 'TextColor', 'k', 'EdgeColor', [0.3 0.3 0.3]);

%% ---- Ham phu ----
function y_out = stft_denoise(sig, N, hop, alpha_min, alpha_max, beta, method)
    L = length(sig);
    win = sqrt(hann(N, 'periodic'));
    pad = [zeros(hop, 1); sig; zeros(N, 1)];
    n_frames = 1 + floor((length(pad) - N) / hop);
    n_bins = N / 2 + 1;

    specs = zeros(n_bins, n_frames);
    for i = 1:n_frames
        s = (i-1)*hop + 1;
        fr = pad(s:s+N-1) .* win;
        X = fft(fr, N);
        specs(:, i) = X(1:n_bins);
    end

    mag = abs(specs);
    ph  = angle(specs);
    power = mag.^2;

    % Uoc luong pho cong suat nhieu nhan qua (Causal VAD-gated EMA)
    noise_psd = zeros(size(power));
    n_init = min(5, n_frames);
    cur_noise = median(power(:, 1:n_init), 2) + 1e-12;
    for i = 1:n_frames
        fp = power(:, i);
        active = cur_noise > 1e-10;
        if any(active)
            snr_ratio = sum(fp(active)) / (sum(cur_noise(active)) + 1e-12);
        else
            snr_ratio = 1.0;
        end
        if snr_ratio < 2.2
            cur_noise = 0.85 * cur_noise + 0.15 * fp;
        else
            cur_noise = min(cur_noise * 1.005, 0.98 * cur_noise + 0.02 * fp);
        end
        noise_psd(:, i) = max(cur_noise, 1e-12);
    end

    if strcmp(method, 'wiener_smooth')
        a_dd = 0.98;
        g_sm = 0.70;
        g_min = sqrt(beta);
        gain_mat = ones(n_bins, n_frames);
        prev_clean_psd = power(:, 1);
        prev_gain = ones(n_bins, 1);
        for i = 1:n_frames
            gamma = power(:, i) ./ (noise_psd(:, i) + 1e-12);
            if i == 1
                xi = max(gamma - 1.0, 0.0);
            else
                xi = a_dd * (prev_clean_psd ./ (noise_psd(:, i) + 1e-12)) + (1 - a_dd) * max(gamma - 1.0, 0.0);
            end
            g_inst = max(xi ./ (1.0 + xi + 1e-12), g_min);
            g_cur = g_sm * prev_gain + (1 - g_sm) * g_inst;
            gain_mat(:, i) = g_cur;
            prev_gain = g_cur;
            prev_clean_psd = (g_cur.^2) .* power(:, i);
        end
        mag_clean = gain_mat .* mag;
    else
        % Berouti: lam muot pho 3 khung nhan qua + alpha thich nghi theo SNR khung
        power_sm = zeros(size(power));
        for i = 1:n_frames
            s_idx = max(1, i - 2);
            power_sm(:, i) = mean(power(:, s_idx:i), 2);
        end
        frame_snr_db = 10 * log10((sum(power_sm, 1) + 1e-12) ./ (sum(noise_psd, 1) + 1e-12));
        alpha = min(max(alpha_max - frame_snr_db * ((alpha_max - alpha_min) / 20.0), alpha_min), alpha_max);
        power_clean = max(power_sm - bsxfun(@times, noise_psd, alpha), beta * noise_psd);
        mag_clean = sqrt(power_clean);
    end

    % Tong hop WOLA doi xung + chuan hoa nang luong cua so
    ola = zeros(size(pad));
    w_norm = zeros(size(pad));
    win_sq = win.^2;
    for i = 1:n_frames
        half_spec = mag_clean(:, i) .* exp(1j * ph(:, i));
        full_spec = [half_spec; conj(half_spec(end-1:-1:2))];
        fr_rec = real(ifft(full_spec, N)) .* win;
        s = (i-1)*hop + 1;
        ola(s:s+N-1) = ola(s:s+N-1) + fr_rec;
        w_norm(s:s+N-1) = w_norm(s:s+N-1) + win_sq;
    end
    valid = w_norm > 1e-8;
    ola(valid) = ola(valid) ./ w_norm(valid);
    y_out = ola(hop+1 : hop+L);
end

function out = match_rms(sig, ref, max_pk)
    ref_rms = sqrt(mean(ref.^2));
    sig_rms = sqrt(mean(sig.^2)) + 1e-12;
    out = sig * (ref_rms / sig_rms);
    pk = max(abs(out));
    if pk > max_pk
        out = out * (max_pk / pk);
    end
end

function print_metrics(name, ref, est, frame_len, hop_len)
    err = est - ref;
    snr_all = 10 * log10((sum(ref.^2) + 1e-12) / (sum(err.^2) + 1e-12));
    rmse = sqrt(mean(err.^2));

    alpha_s = dot(est, ref) / (dot(ref, ref) + 1e-12);
    s_tar = alpha_s * ref;
    e_noi = est - s_tar;
    si_sdr = 10 * log10((sum(s_tar.^2) + 1e-12) / (sum(e_noi.^2) + 1e-12));

    n_fr = max(1, 1 + floor((length(ref) - frame_len) / hop_len));
    fe = zeros(1, n_fr);
    for i = 1:n_fr
        s = (i-1)*hop_len + 1;
        fe(i) = mean(ref(s:s+frame_len-1).^2);
    end
    th = max(fe) * 10^(-35/10);
    seg = [];
    for i = 1:n_fr
        if fe(i) > th
            s = (i-1)*hop_len + 1;
            c_fr = ref(s:s+frame_len-1);
            e_fr = err(s:s+frame_len-1);
            fsnr = 10 * log10((sum(c_fr.^2) + 1e-12) / (sum(e_fr.^2) + 1e-12));
            seg(end+1) = min(max(fsnr, -10), 35); %#ok<AGROW>
        end
    end
    seg_snr = mean(seg);

    fprintf('%-26s | SNR: %6.2f dB | SegSNR: %6.2f dB | SI-SDR: %6.2f dB | RMSE: %.4f\n', ...
        name, snr_all, seg_snr, si_sdr, rmse);
end
