%% 真正的方位向上采样的RC拼接逻辑
clear; close all;

%% 参数区
load("FS60_params.mat");
data = load("SAR_Dataset_city2_histeq/rstart 1.mat").channel_1;
c_start = 2200;
channel_1 = data(:, c_start:c_start+nrn-1);
channel_1 = channel_1(1:3:end, :);

q = 3;
mix_ratio = 0.2;
K_boundary = round((nrn/2)*mix_ratio) + round(nrn/4);  % 交界帧180MHz占用行数

% 随机相位阈值
As = 0.55;
% sigma_ref = sqrt(2/pi) * mean(abs(channel_1(:)));
% A_rt = As * sigma_ref;

[U_master_seq, sigma_seq, A_rt] = build_master_threshold_seq(channel_1, q, As);

%% 标准数据
RC_acc   = Range_Compress(channel_1, fc, tnrn, gama, R0, C, Fs, Tp);
RCMC_acc = RCMC(RC_acc, lambda, fnrn, fnan, R0, C, v);
IMG_acc  = SAR_Imaging(RCMC_acc, lambda, Fs, R0, C, v, tnan, Ta, prf);
roi_acc = abs(IMG_acc(nrn/2-R_total/2+1:nrn/2+R_total/2, nan/2-A_num/2:nan/2+A_num/2-1));
roi_acc = roi_acc / max(roi_acc(:) + eps);

%% 方位向上采样, 在上采样尺度下做RC并下采样回原大小
channel_up = azimuth_upsample_fft(channel_1, q);   % nrn x (q*nan)
channel_rt_1bit = quantize_1bit_with_U(channel_up, U_master_seq);
RC_rt_up   = Range_Compress(channel_rt_1bit, fc, tnrn, gama, R0, C, Fs, Tp);
RC_rt_crop = crop_azimuth_doppler_to_width(RC_rt_up, nan);

%% 原数据RC
t1 = U_master_seq(:, 1:3:end); % 这里有个小实验:阈值得时域抽样而不是fft下采样
% t2 = crop_azimuth_doppler_to_width(U_master_seq, nan);
channel_rt_1bit_60 = quantize_1bit_with_U(channel_1, U_master_seq(:, 1:3:end));
RC_rt_down   = Range_Compress(channel_rt_1bit_60, fc, tnrn, gama, R0, C, Fs, Tp);

%% 拼接q3和q1的RC
% 能量对齐
buffer = 50; 
idx_180_edge = max(1, K_boundary - buffer) : K_boundary;
idx_60_edge  = (K_boundary + 1) : min(size(RC_rt_down, 2), K_boundary + buffer);
power_180_edge = mean(abs(RC_rt_crop(:, idx_180_edge)).^2, 'all');
power_60_edge  = mean(abs(RC_rt_down(:, idx_60_edge)).^2, 'all');
scale_factor = sqrt(power_60_edge / power_180_edge);
RC_rt_crop = RC_rt_crop * scale_factor;
RC =[RC_rt_crop(:, 1:K_boundary), RC_rt_down(:, K_boundary+1:end)];     

%% 用原宽度参数成像
RCMC_rt = RCMC(RC, lambda, fnrn, fnan, R0, C, v);
IMG_rt = SAR_Imaging(RCMC_rt, lambda, Fs, R0, C, v, tnan, Ta, prf);
roi_rt = abs(IMG_rt(nrn/2-R_total/2+1:nrn/2+R_total/2,nan/2-A_num/2:nan/2+A_num/2-1));
roi_rt = roi_rt / max(roi_rt(:) + eps);

ssim_rep = ssim(roi_rt, roi_acc);
psnr_rep= psnr(roi_rt, roi_acc);
disp(["q:", q, "psnr:", psnr_rep, "ssim:", ssim_rep]);

%% 方位向FFT上采样
function S_up = azimuth_upsample_fft(S, q)
    [Nr, Na] = size(S);
    Na_up = q * Na;

    Sf = fftshift(fft(S, [], 2), 2);

    pad_total = Na_up - Na;
    pad_left  = floor(pad_total / 2);
    pad_right = pad_total - pad_left;

    Sf_up = [zeros(Nr, pad_left, 'like', Sf), ...
             Sf, ...
             zeros(Nr, pad_right, 'like', Sf)];

    S_up = ifft(ifftshift(Sf_up, 2), [], 2) * q;
end

%% 方位向FFT下采样
function X_crop = crop_azimuth_doppler_to_width(X, target_width)
    [~, Na_up] = size(X);
    if target_width > Na_up
        error('target_width cannot be larger than current width.');
    end

    Xf = fftshift(fft(X, [], 2), 2);

    c = floor(Na_up/2) + 1;
    h = floor(target_width/2);

    if mod(target_width, 2) == 0
        idx = (c-h):(c+h-1);
    else
        idx = (c-h):(c+h);
    end

    Xf_crop = Xf(:, idx);
    X_crop = ifft(ifftshift(Xf_crop, 2), [], 2);
end


%% 1bit随机相位阈值量化
function S1 = quantize_1bit_rt_random_phase(S, A)
    [nrn, nan] = size(S);

    phi = 2*pi*rand(1, nan);
    u = A * exp(1i * phi);
    U = repmat(u, nrn, 1);

    re = ones(size(S), 'like', real(S));
    im = ones(size(S), 'like', real(S));

    re(real(S) + real(U) < 0) = -1;
    im(imag(S) + imag(U) < 0) = -1;

    S1 = complex(re, im);
end

function [U_master_seq, sigma_seq, A_rt] = build_master_threshold_seq(seq60_input, q, As)
    seq_up = azimuth_upsample_fft(seq60_input, q);   % [1200 x (3*4272)]

    sigma_seq = sqrt(2 / pi) * mean(abs(seq_up(:)));
    A_rt = As * sigma_seq;

    phi_seq = 2 * pi * rand(1, size(seq_up, 2));     % 序列级唯一随机相位
    U_master_seq = A_rt * exp(1i * phi_seq);         % [1 x (3*4272)]
end

function S1 = quantize_1bit_with_U(S, U)
    re = ones(size(S), 'like', real(S));
    im = ones(size(S), 'like', real(S));

    re(real(S) + real(U) < 0) = -1;
    im(imag(S) + imag(U) < 0) = -1;

    S1 = complex(re, im);
end