clear;clc;close all;
% 
% % 数据加载
S180 = load("FS180_params.mat");
S60 = load("FS60_params.mat");
load("SAR_Dataset_city2_histeq/rstart 901.mat")

rng(42);
% 创建一个位于屏幕正中间的窗口
figure(1)
[height,width] = size(channel_1);

STEP = 128; % 滑动步长设为 128
PATCH_SIZE = 512;
SAVE_DIR = "SAR_Dataset_Train/"; % 设置保存路径
if ~exist(SAVE_DIR, 'dir'), mkdir(SAVE_DIR); end

i = 0;
for start = 1:STEP:width-S180.A_num

    % 180Mhz数据
    signal_180 = channel_1(:, start:start+S180.nan-1);
    signal_180_noisy = gaussian(signal_180, 1.4);
    signal_180_noisy_1bit = quantize_1bit(signal_180_noisy);
    
    % 60Mhz数据
    signal_60 = signal_180(1:3:end, :);
    signal_60_noisy_1bit = signal_180_noisy_1bit(1:3:end, :);
    
    % --- 1. 180MHz 1-bit 链路 (Input 1) ---
    Range_Com_tr_ta_50=Range_Compress(signal_60,S60.fc,S60.tnrn,S60.gama,S60.R0,S60.C,S60.Fs,S60.Tp);
    echo_RCMC_tr_ta_50=RCMC(Range_Com_tr_ta_50,S60.lambda,S60.fnrn,S60.fnan,S60.R0,S60.C,S60.v);
    SAR_Image_50=SAR_Imaging(echo_RCMC_tr_ta_50,S60.lambda,S60.Fs,S60.R0,S60.C,S60.v,S60.tnan,S60.Ta,S60.prf);
    SAR_Image_50 = extract_roi(SAR_Image_50, S60);
    img_50 = normalize_image(SAR_Image_50);

    % subplot(131);
    % imagesc(img_50);
    % colorbar;clim([0 1]);axis image;title("60-64bit");
    % s = sprintf('第%d张', i);
    % sgtitle(s, 'FontSize', 14, 'FontWeight', 'bold');
    
    %% 150 1bit- 50 1bit
    Range_Com_tr_ta_50=Range_Compress(signal_180_noisy_1bit,S180.fc,S180.tnrn,S180.gama,S180.R0,S180.C,S180.Fs,S180.Tp);
    Range_Com_tr_ta_50 = Range_Com_tr_ta_50(1:3:end, :);
    echo_RCMC_tr_ta_50=RCMC(Range_Com_tr_ta_50,S60.lambda,S60.fnrn,S60.fnan,S60.R0,S60.C,S60.v);
    SAR_Image_150=SAR_Imaging(echo_RCMC_tr_ta_50,S60.lambda,S60.Fs,S60.R0,S60.C,S60.v,S60.tnan,S60.Ta,S60.prf);
    SAR_Image_50 = extract_roi(SAR_Image_150, S60);
    img_150_1bit = normalize_image(SAR_Image_50);
    % subplot(132);
    % imagesc(img_150_1bit);
    % colorbar;clim([0 1]);axis image;title("180-1bit");
    
    
    Range_Com_tr_ta_50=Range_Compress(signal_60_noisy_1bit,S60.fc,S60.tnrn,S60.gama,S60.R0,S60.C,S60.Fs,S60.Tp);
    echo_RCMC_tr_ta_50=RCMC(Range_Com_tr_ta_50,S60.lambda,S60.fnrn,S60.fnan,S60.R0,S60.C,S60.v);
    SAR_Image_50=SAR_Imaging(echo_RCMC_tr_ta_50,S60.lambda,S60.Fs,S60.R0,S60.C,S60.v,S60.tnan,S60.Ta,S60.prf);
    SAR_Image_50 = extract_roi(SAR_Image_50, S60);
    img_50_1bit = normalize_image(SAR_Image_50);
    

end

function roi = extract_roi(img, meta)
% 从SAR图像中提取感兴趣区域
rngIdx = 1:size(img,1);
azIdx = 1:size(img,2);
if isfield(meta, 'nrn') && isfield(meta, 'R_total')
    r0 = floor(meta.nrn/2 - meta.R_total/2) + 1;
    r1 = r0 + meta.R_total - 1;
    rngIdx = max(1, r0):min(size(img,1), r1);
end
if isfield(meta, 'nan') && isfield(meta, 'A_num')
    a0 = floor(meta.nan/2 - meta.A_num/2) + 1;
    a1 = a0 + meta.A_num - 1;
    azIdx = max(1, a0):min(size(img,2), a1);
end
roi = img(rngIdx, azIdx);
end
movegui('center');   % 将当前窗口移动到屏幕正中间