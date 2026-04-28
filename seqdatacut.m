clear; clc; close all;

DIR_LIST = ["SAR_Dataset_Bangkok_1", "SAR_Dataset_city1_histeq", "SAR_Dataset_city2_histeq", ...
            "SAR_Dataset_SAR_figure","SAR_Dataset_filed", "SAR_Dataset_port", "SAR_Dataset_suburb"];

% DIR_LIST = ["SAR_Dataset_filed", "SAR_Dataset_port", "SAR_Dataset_suburb"];

%% ==================== 配置参数 ====================
N_SEQ      = 16;    % 序列总帧数（固定）
N_SIDE     = 4;     % 每侧纯180MHz帧数（可调）
                    %   N_SIDE=4 → 4+1+6+1+4=16  ≈ 1:1
                    %   N_SIDE=2 → 2+1+10+1+2=16 ≈ 1:3
                    %   N_SIDE=1 → 1+1+12+1+1=16 ≈ 1:6
N_STEP     = N_SIDE;%   序列间的不重复帧。
STEP       = 128;   % 帧间方位步长（与 dataCut512 一致）
PATCH_SIZE = 512;

dict = dictionary(4, "1-1", 3, "1-2", 2, "1-3", 1, "1-6");

BASE_DIR   = sprintf("SAR_Sequence_Dataset_mixrate_%s", dict(N_SIDE));
if ~exist(BASE_DIR, 'dir'), mkdir(BASE_DIR); end

DB_DIR = fullfile(BASE_DIR, 'DB');
if ~exist(DB_DIR, 'dir'), mkdir(DB_DIR); end

Linear_DIR = fullfile(BASE_DIR, 'Linear');
if ~exist(Linear_DIR, 'dir'), mkdir(Linear_DIR); end

rng(42);

assert(N_SIDE >= 1 && N_SIDE <= floor((N_SEQ - 2) / 2), ...
    'N_SIDE 需满足 1 <= N_SIDE <= %d', floor((N_SEQ - 2) / 2));

%% ==================== 推导参数 ====================
S180 = load("FS180_params.mat");
S60  = load("FS60_params.mat");

SEQ_STEP   = N_STEP * STEP;  % 序列间滑动步长（不重叠）
K_boundary = round(S60.nrn * 2 * N_SIDE / N_SEQ);  % 交界帧180MHz占用行数

% 帧类型向量（1×N_SEQ）：0=60MHz，1=180MHz，2=交界
frame_type = zeros(1, N_SEQ, 'single');
frame_type(1           : N_SIDE)          = 1;  % 左侧纯180MHz
frame_type(N_SIDE + 1)                   = 0.5;  % 左交界帧
frame_type(N_SIDE + 2  : N_SEQ-N_SIDE-1) = 0;  % 中间纯60MHz
frame_type(N_SEQ - N_SIDE)               = 0.5;  % 右交界帧
frame_type(N_SEQ-N_SIDE+1 : N_SEQ)       = 1;  % 右侧纯180MHz

r_s = 44;  % patch 距离向起始行（与 dataCut512 一致）
a_s = 1;   % patch 方位向起始列


fprintf('K_boundary=%d 列 (共 %d 列：%.1f%% 来自180MHz)\n', ...
    K_boundary, S60.nrn, K_boundary/S60.nrn*100);
fprintf('帧类型分布: ');
disp(frame_type);

seq_idx = 1;

%% ==================== 主循环 ====================
for d = 1:length(DIR_LIST)
    tic;
    ROOT_DIR = DIR_LIST(d);
    filePattern = fullfile(ROOT_DIR, 'rstart*.mat');
    filestructs = dir(filePattern);

    THpath = fullfile(ROOT_DIR, ROOT_DIR+".mat");
    load(THpath);  % V_MAX_GT, V_MIN_GT, V_MAX_180, V_MIN_180, V_MAX_60, V_MIN_60
    
    SAVE_DIR_DB = fullfile(DB_DIR, ROOT_DIR);
    if ~exist(SAVE_DIR_DB, 'dir'), mkdir(SAVE_DIR_DB); end
    
    SAVE_DIR_Linear = fullfile(Linear_DIR, ROOT_DIR);
    if ~exist(SAVE_DIR_Linear, 'dir'), mkdir(SAVE_DIR_Linear); end

    fprintf('\n[%s] 共 %d 个场景文件\n', ROOT_DIR, length(filestructs));

    for i = 1:length(filestructs)
        filepath = fullfile(ROOT_DIR, filestructs(i).name);
        fprintf('  正在处理: %s\n', filestructs(i).name);

        tempData  = load(filepath);
        varNames  = fieldnames(tempData);
        channel_1 = tempData.(varNames{1});   % [3600 x width]
        channel_1_noisy = gaussian(channel_1, 1.4);
        channel_1_1bit = quantize_1bit(channel_1_noisy);
        [~, width] = size(channel_1);

        max_start = width - (N_SEQ - 1) * STEP - S180.nan + 1;
        if max_start < 1
            warning('文件 %s 列数不足，跳过', filestructs(i).name);
            continue;
        end

        % 生成序列起点：均匀步进，末尾不足一个步长时从尾部对齐补一个序列
        seq_starts = 1 : SEQ_STEP : max_start;
        if seq_starts(end) < max_start
            seq_starts(end+1) = max_start;
        end

        for seq_start = seq_starts

            seq_GT      = zeros(PATCH_SIZE, PATCH_SIZE, N_SEQ);
            seq_GT_L    = zeros(PATCH_SIZE, PATCH_SIZE, N_SEQ);
            seq_input   = zeros(PATCH_SIZE, PATCH_SIZE, N_SEQ);
            seq_input_L = zeros(PATCH_SIZE, PATCH_SIZE, N_SEQ);

            for k = 0 : N_SEQ - 1
                col_s = seq_start + k * STEP;

                %% 提取原始信号
                signal_180            = channel_1(:, col_s : col_s + S180.nan - 1);  % [3600 x 1200]
                signal_180_noisy_1bit = channel_1_1bit(:, col_s : col_s + S180.nan - 1);
                signal_60             = signal_180(1:3:end, :);                       % [1200 x 1200]
                signal_60_noisy_1bit  = signal_180_noisy_1bit(1:3:end, :);            % [1200 x 1200]

                %% --- GT 链：60MHz 64-bit（每帧都算）---
                RC  = Range_Compress(signal_60, S60.fc, S60.tnrn, S60.gama, ...
                                     S60.R0, S60.C, S60.Fs, S60.Tp);
                RC  = RCMC(RC, S60.lambda, S60.fnrn, S60.fnan, S60.R0, S60.C, S60.v);
                img = SAR_Imaging(RC, S60.lambda, S60.Fs, S60.R0, S60.C, S60.v, ...
                                  S60.tnan, S60.Ta, S60.prf);
                roi  = extract_roi(img, S60);
                norm   = sar_normalize_modality(roi, V_MAX_GT, V_MIN_GT);
                norm_L = minmaxnormalize_image(roi, V_MAX_GT_L, V_MIN_GT_L);
                seq_GT(:,:,k+1)   = norm(r_s : r_s+PATCH_SIZE-1, a_s : a_s+PATCH_SIZE-1);
                seq_GT_L(:,:,k+1) = norm_L(r_s : r_s+PATCH_SIZE-1, a_s : a_s+PATCH_SIZE-1);

                %% --- Input 链（按帧类型分支）---
                ftype = frame_type(k + 1);

                if ftype == 1
                    %% 纯 180MHz 1-bit
                    RC = Range_Compress(signal_180_noisy_1bit, S180.fc, S180.tnrn, S180.gama, ...
                                        S180.R0, S180.C, S180.Fs, S180.Tp);
                    RC = RC(1:3:end, :);  % 下采样至 [1200 x 1200]
                    RC = RCMC(RC, S60.lambda, S60.fnrn, S60.fnan, S60.R0, S60.C, S60.v);
                    img  = SAR_Imaging(RC, S60.lambda, S60.Fs, S60.R0, S60.C, S60.v, ...
                                       S60.tnan, S60.Ta, S60.prf);
                    roi  = extract_roi(img, S60);
                    norm   = sar_normalize_modality(roi, V_MAX_180, V_MIN_180);
                    norm_L = minmaxnormalize_image(roi, V_MAX_180_L, V_MIN_180_L);
                    % colormap(gray); imagesc(norm_L); axis image;axis off;
                    % movegui(gcf, 'center');
                elseif ftype == 0
                    %% 纯 60MHz 1-bit
                    RC = Range_Compress(signal_60_noisy_1bit, S60.fc, S60.tnrn, S60.gama, ...
                                        S60.R0, S60.C, S60.Fs, S60.Tp);
                    RC = RCMC(RC, S60.lambda, S60.fnrn, S60.fnan, S60.R0, S60.C, S60.v);
                    img  = SAR_Imaging(RC, S60.lambda, S60.Fs, S60.R0, S60.C, S60.v, ...
                                       S60.tnan, S60.Ta, S60.prf);
                    roi  = extract_roi(img, S60);
                    norm   = sar_normalize_modality(roi, V_MAX_60, V_MIN_60);
                    norm_L = minmaxnormalize_image(roi, V_MAX_60_L, V_MIN_60_L);
                    
                else
                    %% 交界帧：距离向拼接
                    %  前 K_boundary 列来自 180MHz RC（3:1下采样后），其余来自 60MHz RC
                    RC_180 = Range_Compress(signal_180_noisy_1bit, S180.fc, S180.tnrn, S180.gama, ...
                                            S180.R0, S180.C, S180.Fs, S180.Tp);
                    RC_180 = RC_180(1:3:end, :);                                      % [1200 x 1200]
                    RC_60  = Range_Compress(signal_60_noisy_1bit, S60.fc, S60.tnrn, S60.gama, ...
                                            S60.R0, S60.C, S60.Fs, S60.Tp);           % [1200 x 1200]
                    % RC_180对齐RC_60的能量
                    % 提取交界处附近的局部区域（比如各取交界线前后 50 列）来计算能量
                    buffer = 50; 
                    idx_180_edge = max(1, K_boundary - buffer) : K_boundary;
                    idx_60_edge  = (K_boundary + 1) : min(size(RC_60, 2), K_boundary + buffer);
                    power_180_edge = mean(abs(RC_180(:, idx_180_edge)).^2, 'all');
                    power_60_edge  = mean(abs(RC_60(:, idx_60_edge)).^2, 'all');
                    scale_factor = sqrt(power_60_edge / power_180_edge);
                    RC_180 = RC_180 * scale_factor;

                    RC = [RC_180(:,    1:K_boundary), RC_60(:, K_boundary+1:end)];                                % [1200 x 1200]
                    RC = RCMC(RC, S60.lambda, S60.fnrn, S60.fnan, S60.R0, S60.C, S60.v);
                    img  = SAR_Imaging(RC, S60.lambda, S60.Fs, S60.R0, S60.C, S60.v, ...
                                       S60.tnan, S60.Ta, S60.prf);
                    roi  = extract_roi(img, S60);
                    norm   = sar_normalize_modality(roi, V_MAX_60,   V_MIN_60);
                    norm_L = minmaxnormalize_image(roi,  V_MAX_60_L, V_MIN_60_L);
                    % colormap(gray); imagesc(norm_L); axis image;axis off;
                    % movegui(gcf, 'center');
                end

                seq_input(:,:,k+1)   = norm(r_s : r_s+PATCH_SIZE-1, a_s : a_s+PATCH_SIZE-1);
                seq_input_L(:,:,k+1) = norm_L(r_s : r_s+PATCH_SIZE-1, a_s : a_s+PATCH_SIZE-1);
            end
            
            
            
            save_name = sprintf('DB_seq_%06d.mat', seq_idx);
            save_path = fullfile(SAVE_DIR_DB, save_name);
            save(save_path, 'seq_GT', 'seq_input', 'frame_type', '-v7.3');

            save_name_L = sprintf('L_seq_%06d.mat', seq_idx);
            save_path = fullfile(SAVE_DIR_Linear, save_name_L);
            save(save_path, 'seq_GT_L', 'seq_input_L', 'frame_type', '-v7.3');
            seq_idx = seq_idx + 1;
        end
        
        fprintf("共%d个seq\n", (seq_idx-1));

    end
    t = toc;
    fprintf("%s共花费%.2fs\n", ROOT_DIR, t);
end

fprintf('\n完成！共生成 %d 个序列，保存于 %s\n', seq_idx - 1, BASE_DIR);


%% ==================== 辅助函数 ====================
function roi = extract_roi(img, meta)
rngIdx = 1:size(img, 1);
azIdx  = 1:size(img, 2);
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
