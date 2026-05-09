clear; close all;

%% =========================================================
%  距离上采样下的阈值计算脚本

%  遍历所有底图，以不同q值进行距离上采样并统计全图最大最小值
%  用于后续的minmax normalization
%% =========================================================

%% === 0. 全局参数配置 ===
DIR_LIST = ["SAR_Dataset_Bangkok_1", "SAR_Dataset_city1_histeq", "SAR_Dataset_city2_histeq", ...
            "SAR_Dataset_SAR_figure","SAR_Dataset_filed", "SAR_Dataset_port", "SAR_Dataset_suburb"];

NUM_SAMPLES_PER_FILE = 10;           % 每条条带数据均匀抽取的窗口数量
% 加载成像参数 (原始数据参数)
S60  = load("FS60_params.mat");
WINDOW_SIZE = S60.nan;

% RT / mixed 参数
q_list        = [2,3,4,5,6,7];       % 距离向上采样倍率
As            = 0.6;     % RT 阈值系数

%% === 1. 遍历工作区下的所有子文件夹 (场景) ===
for q = q_list
    for ROOT_DIR = DIR_LIST
        filePattern = fullfile(ROOT_DIR, 'rstart*.mat'); 
        filestructs = dir(filePattern);
    
        % Linear
        V_MAX_GT_L = 0;
        V_MAX_60_L = 0;
        V_MAX_Q_L = 0;
        V_MIN_GT_L = Inf;
        V_MIN_60_L = Inf;
        V_MIN_Q_L = Inf;
    
        length(filestructs)
        for i = 1:length(filestructs)
            filename = filestructs(i).name;
            filepath = fullfile(ROOT_DIR, filename);
            fprintf('正在进入场景文件夹: %s\n', filepath);
    
            % 初始化用于收集当前场景下所有像素值的巨大数组
            scene_GT  = [];
            scene_q  = [];
            scene_60 = [];
                
            % 动态加载数据 (不论变量名是 channel_1 还是其他)
            tempData = load(filepath);
            varNames = fieldnames(tempData);
            raw_data = tempData.(varNames{1}); 
            raw_data = raw_data(1:3:end, :);
    
            L = size(raw_data, 2); % 获取条带总长度
            
            % 核心算法：无论数据多长，使用 linspace 自动生成 10 个均匀分布的起点索引
            sample_starts = round(linspace(1, L - WINDOW_SIZE + 1, NUM_SAMPLES_PER_FILE));
            
            %% === 3. 对抽出的 10 个窗口进行 RD 成像与 dB 转换 ===
            for k = 1:length(sample_starts)
                start_idx = sample_starts(k);
                
                % 提取当前 1200 长度的原始信号
                signal_60 = raw_data(:, start_idx : start_idx + WINDOW_SIZE - 1);
                
                % ---------- [链路 1] 60MHz 全比特 GT 成像 ----------
                RC_GT = Range_Compress(signal_60, S60.fc, S60.tnrn, S60.gama, S60.R0, S60.C, S60.Fs, S60.Tp);
                RCMC_GT = RCMC(RC_GT, S60.lambda, S60.fnrn, S60.fnan, S60.R0, S60.C, S60.v);
                Img_GT_raw = SAR_Imaging(RCMC_GT, S60.lambda, S60.Fs, S60.R0, S60.C, S60.v, S60.tnan, S60.Ta, S60.prf);
                roi_GT = extract_roi(Img_GT_raw, S60);
        
                % roi_GT_show = normalize_image(roi_GT);
                % subplot(131);
                % imagesc(roi_GT_show);
                % colorbar;clim([0 1]);axis image;title("60Mhz-64bit");
        
    
                % ---------- [链路 2] q倍数上采样1bit成像 ----------
                % 上采样
                signal60_patch_high = range_upsample_fft(signal_60, q);
                % ==================================================================================================
                % 构造上采样后对应的RD参数 
                nrn_up = size(signal60_patch_high, 1);
                Fs_up  = q * S60.Fs;
                Tnrn_up   = 1 / Fs_up;
                Tstart_up = 2 * S60.R0 / S60.C - nrn_up / 2 / Fs_up;
                Tend_up   = 2 * S60.R0 / S60.C + (nrn_up / 2 - 1) / Fs_up;
                tnrn_up   = (Tstart_up : Tnrn_up : Tend_up).';
                % ==================================================================================================
                % 生成RT阈值
                [U_master_patch, sigma_patch, A_rt] = build_master_threshold_seq(signal60_patch_high, As);
                % RT阈值1bit量化
                channel_1bit_high = quantize_1bit_with_U(signal60_patch_high, U_master_patch);
                % RC
                RC_high = Range_Compress(channel_1bit_high, S60.fc, tnrn_up, S60.gama, S60.R0, S60.C, Fs_up, S60.Tp);
                % 下采样
                RC_crop = crop_range_doppler_to_width(RC_high, S60.nrn);
                % 低采样率参数下继续成像
                RCMC_crop = RCMC(RC_crop, S60.lambda, S60.fnrn, S60.fnan, S60.R0, S60.C, S60.v);
                IMG_high  = SAR_Imaging(RCMC_crop, S60.lambda, S60.Fs, S60.R0, S60.C, S60.v, S60.tnan, S60.Ta, S60.prf);
                roi_q = extract_roi(IMG_high, S60);
    
                % roi_q_show = normalize_image(roi_q);
                % subplot(132);
                % imagesc(roi_q_show);
                % colorbar;clim([0 1]);axis image;title("q-upsample-1bit");
                
                % ---------- [链路 3] 60Mhz-1bit成像 ----------
                channel_1bit_60 = quantize_1bit_with_U(signal_60, U_master_patch(1:q:end, 1));
                % RC
                RC_60 = Range_Compress(channel_1bit_60, S60.fc, S60.tnrn, S60.gama, S60.R0, S60.C, S60.Fs, S60.Tp);
                % 低采样率参数下继续成像
                RCMC_60 = RCMC(RC_60, S60.lambda, S60.fnrn, S60.fnan, S60.R0, S60.C, S60.v);
                IMG_60  = SAR_Imaging(RCMC_60, S60.lambda, S60.Fs, S60.R0, S60.C, S60.v, S60.tnan, S60.Ta, S60.prf);
                roi_60 = extract_roi(IMG_60, S60);
                
                % roi_60_show = normalize_image(roi_60);
                % subplot(133);
                % imagesc(roi_60_show);
                % colorbar;clim([0 1]);axis image;title("q-upsample-1bit");
                % 
                % ssim(roi_q_show, roi_GT_show)
                % ssim(roi_60_show, roi_GT_show)
                % ssim(roi_q_show, roi_60_show)
    
                scene_GT  = [scene_GT; roi_GT(:)];
                scene_q  = [scene_q; roi_q(:)];
                scene_60  = [scene_60; roi_60(:)];
            end
        
            
            %% === 4. 计算当前场景的真·全局阈值并保存 ===
            if ~isempty(scene_GT)
                V_MAX_GT_L  = max(prctile(scene_GT, 99.9), V_MAX_GT_L);
                V_MAX_Q_L  = max(prctile(scene_q, 99.9), V_MAX_Q_L);
                V_MAX_60_L  = max(prctile(scene_60, 99.9), V_MAX_60_L);
    
                V_MIN_GT_L  = min(prctile(scene_GT, 0.1), V_MIN_GT_L);
                V_MIN_Q_L  = min(prctile(scene_q, 0.1), V_MIN_Q_L);
                V_MIN_60_L  = min(prctile(scene_60, 0.1), V_MIN_60_L);
                
            else
                disp(['  => 场景 [', filepath, '] 数据读取失败或文件不符合要求。']);
            end
            
        end
        
        save_path = ROOT_DIR + "_rangeq"+ num2str(q) + ".mat";
        threshold_file = fullfile(ROOT_DIR, save_path);
        save(threshold_file, 'V_MAX_GT_L', 'V_MAX_Q_L','V_MAX_60_L', 'V_MIN_GT_L', 'V_MIN_Q_L', 'V_MIN_60_L');
        
        disp(['  => 场景', filepath, '全局阈值提取成功并保存至:',save_path]);
        disp(['     V_MAX_GT_L  = ', num2str(V_MAX_GT_L)]);
        disp(['     V_MAX_Q_L = ', num2str(V_MAX_Q_L)]);
        disp(['     V_MAX_60_L = ', num2str(V_MAX_60_L)]);
        disp(['     V_MIN_GT_L  = ', num2str(V_MIN_GT_L)]);
        disp(['     V_MIN_Q_L  = ', num2str(V_MIN_Q_L)]);
        disp(['     V_MIN_60_L  = ', num2str(V_MIN_60_L)]);
    
    end
    
    fprintf('%d倍上采样的全局阈值统计完毕！', q);
end
% 一次生成全局RT阈值（方位向要用，但是距离向不用，因为RT的阈值波动是以列为单位的，距离向列数不变，不影响
function [U_master_seq, sigma_seq, A_rt] = build_master_threshold_seq(seq_up, As)
    
    % 上采样后的阈值和没有上采样的阈值是一致的，这里可以统一用sigma_seq
    sigma_seq = sqrt(2 / pi) * mean(abs(seq_up(:)));
    A_rt = As * sigma_seq;

    phi_seq = 2 * pi * rand(size(seq_up, 1), 1);     % 序列级唯一随机相位
    U_master_seq = A_rt * exp(1i * phi_seq);         % [1 x (4272)]
end

% 附带RT阈值的1bit量化
function S1 = quantize_1bit_with_U(S, U)
    re = ones(size(S), 'like', real(S));
    im = ones(size(S), 'like', real(S));

    re(real(S) + real(U) < 0) = -1;
    im(imag(S) + imag(U) < 0) = -1;

    S1 = complex(re, im);
end

% 距离向上采样
function S_up = range_upsample_fft(S, q)
    [Nr, Na] = size(S);
    Nr_up = q * Nr;

    Sf = fftshift(fft(S, [], 1), 1);

    pad_total = Nr_up - Nr;
    pad_top    = floor(pad_total / 2);
    pad_bottom = pad_total - pad_top;

    Sf_up = [zeros(pad_top, Na, 'like', Sf); ...
             Sf; ...
             zeros(pad_bottom, Na, 'like', Sf)];

    S_up = ifft(ifftshift(Sf_up, 1), [], 1) * q;
end

%% 距离向FFT下采样
function X_crop = crop_range_doppler_to_width(X, target_height)
    [Nr_up, ~] = size(X);
    if target_height > Nr_up
        error('target_height cannot be larger than current height.');
    end

    Xf = fftshift(fft(X, [], 1), 1);

    c = floor(Nr_up/2) + 1;
    h = floor(target_height/2);

    if mod(target_height, 2) == 0
        idx = (c-h):(c+h-1);
    else
        idx = (c-h):(c+h);
    end

    Xf_crop = Xf(idx, :);
    X_crop = ifft(ifftshift(Xf_crop, 1), [], 1);
end


function roi = extract_roi(img, meta)
% 从SAR图像中提取感兴趣区域
img = abs(img);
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