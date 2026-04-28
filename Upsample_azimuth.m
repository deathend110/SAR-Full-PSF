clear;close all;


%% 参数区
load("FS60_params.mat");
data = load("SAR_Dataset_suburb/rstart 3901.mat").channel_1;
c_start = 6657;
channel_1 = data(:, c_start:c_start+nrn-1);
channel_1 = channel_1(1:3:end, :);

data_noisy = gaussian(data, 1.4);
channel_1_noisy = data(:, c_start:c_start+nrn-1);
channel_1_noisy = channel_1_noisy(1:3:end, :);
q = 3;


%% 标准数据
RC_acc   = Range_Compress(channel_1, fc, tnrn, gama, R0, C, Fs, Tp);
RCMC_acc = RCMC(RC_acc, lambda, fnrn, fnan, R0, C, v);
IMG_acc  = SAR_Imaging(RCMC_acc, lambda, Fs, R0, C, v, tnan, Ta, prf);

roi_acc = abs(IMG_acc(nrn/2-R_total/2+1:nrn/2+R_total/2, nan/2-A_num/2:nan/2+A_num/2-1));
roi_acc = roi_acc / max(roi_acc(:) + eps);


%% 方位向上采样
channel_up = azimuth_upsample_fft(channel_1, q);   % nrn x (q*nan)
% nan_up = size(channel_up, 2);
% prf_up = q * prf;
% fnan_up = ((-nan_up/2 : nan_up/2-1).' * prf_up / nan_up);

%% 随机相位阈值
As = 0.65;
sigma_ref = sqrt(2/pi) * mean(abs(channel_up(:)));
A_rt = As * sigma_ref;

%% 在上采样尺度下做1bit+RC
channel_rt_1bit = quantize_1bit_rt_random_phase(channel_up, A_rt);
RC_rt_up   = Range_Compress(channel_rt_1bit, fc, tnrn, gama, R0, C, Fs, Tp);

%% 下采样回原大小
RC_rt_crop = crop_azimuth_doppler_to_width(RC_rt_up, nan);
RCMC = RCMC(RC_rt_crop, lambda, fnrn, fnan, R0, C, v);

%% 用原宽度参数成像
IMG_rt = SAR_Imaging(RCMC, lambda, Fs, R0, C, v, tnan, Ta, prf);
roi_rt = abs(IMG_rt(nrn/2-R_total/2+1:nrn/2+R_total/2,nan/2-A_num/2:nan/2+A_num/2-1));
roi_rt = roi_rt / max(roi_rt(:) + eps);

ssim_rep = ssim(roi_rt, roi_acc);
psnr_rep= psnr(roi_rt, roi_acc);
disp(["q:", q, "psnr:", psnr_rep, "ssim:", ssim_rep]);

% imagesc(roi_rt);axis image;colormap gray;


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

%% 随机相位阈值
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