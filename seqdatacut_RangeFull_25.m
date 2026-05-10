clear; clc; close all;

%% =========================================================
%  附属脚本：生成距离向全上采样序列数据集（15帧，去高斯噪声净化版）
%  当前脚本对应 q=2，全帧均走“距离向上采样 -> RT 1-bit量化 -> 距离压缩后降回60MHz距离采样 -> 成像”链路。
%  主要用于和 RangeMix q=3 的混合采样数据做对应对比。

%  核心逻辑：
%  1) 15帧序列，STEP=128，512有效轴逻辑长度为 2304。
%  2) 每条序列先切 1200x2992 的 60MHz 大块，再逐帧取 1200x1200 patch。
%  3) 序列级生成同一个 master 随机相位RT阈值场，距离向上采样后沿距离维扩展。
%  4) GT 使用60MHz clean回波成像；input 使用距离向 q 倍上采样后的RT 1-bit链路成像。
%  5) 成像ROI为600x600，中心裁成512x512，堆成 512x512x15 的Linear序列。
%  6) HDF5(.mat) 仅保存 Linear 一套：seq_GT_L、seq_input_L、frame_mode_id、mode_mask_512_all等。
%% =========================================================

%% ==================== 配置区 ====================
DIR_LIST = ["SAR_Dataset_Bangkok_1", "SAR_Dataset_city1_histeq", ...
            "SAR_Dataset_city2_histeq", "SAR_Dataset_SAR_figure", ...
            "SAR_Dataset_filed", "SAR_Dataset_port", "SAR_Dataset_suburb"];

% 序列参数
N_SEQ          = 15;
STEP           = 128;
SEQ_STEP       = 3 * STEP;       % 序列之间滑动步长，可调整
SIG_H          = 1200;           % 每帧输入信号高度
SIG_W          = 1200;           % 每帧输入信号宽度
IMG_VALID      = 600;            % 成像后有效区域大小
PATCH_SIZE     = 512;            % 最终入序列 patch
VALID_MARGIN   = (SIG_W - PATCH_SIZE) / 2;   % 344
LOGIC_LEN_512  = PATCH_SIZE + (N_SEQ - 1) * STEP;   % 2304
INPUT_LEN_1200 = SIG_W      + (N_SEQ - 1) * STEP;   % 2992

% RT / mixed 参数
q             = 2;       % 距离向上采样倍率
As            = 0.6;     % RT 阈值系数

% 数据集命名
BASE_TAG = "Sequence_Dataset_RangeFull_q" + string(q) + "_rt_only";

rng(42);

%% ==================== 参数加载 ====================
S60 = load("FS60_params.mat");

% 全高mask
global_mode_mask_512 = ones(1, LOGIC_LEN_512);

%% ==================== 输出目录 ====================
BASE_DIR = BASE_TAG;
if ~exist(BASE_DIR, 'dir'), mkdir(BASE_DIR); end
disp(BASE_DIR);

TRAIN_L_DIR  = fullfile(BASE_DIR, 'Linear', 'traindata');
TEST_L_DIR   = fullfile(BASE_DIR, 'Linear', 'testdata');

if ~exist(TRAIN_L_DIR,  'dir'), mkdir(TRAIN_L_DIR);  end
if ~exist(TEST_L_DIR,   'dir'), mkdir(TEST_L_DIR);   end

global_train_idx = 1;
global_test_idx  = 1;

for d = 1:length(DIR_LIST)
    tic;
    ROOT_DIR = DIR_LIST(d);
    core_name = strrep(ROOT_DIR, 'SAR_Dataset_', '');

    % 搜索并排序轨迹文件
    filePattern = fullfile(ROOT_DIR, 'rstart*.mat');
    filestructs = dir(filePattern);
    [~, sort_idx] = sort({filestructs.name});
    filestructs = filestructs(sort_idx);

    num_files = length(filestructs);
    if num_files < 2
        warning('底图 [%s] 下文件不足 2 个，跳过。', ROOT_DIR);
        continue;
    end

    % 90% / 10% 划分 test
    num_test = round(num_files * 0.10);
    if num_test == 0 && num_files >= 2
        num_test = 1;
    end

    train_files = filestructs(1 : end - num_test);
    test_files  = filestructs(end - num_test + 1 : end);

    % 载入该底图归一化参数文件
    save_path = ROOT_DIR + "_rangeq"+ num2str(q) + ".mat";
    THpath = fullfile(ROOT_DIR, save_path);
    load(THpath);

    fprintf('\n[%s] 共 %d 条轨迹 | 训练集: %d 条 (%.1f%%) | 测试集: %d 条\n', ...
        ROOT_DIR, num_files, length(train_files), ...
        (length(train_files) / num_files) * 100, length(test_files));

    split_sets  = {train_files, test_files};
    split_names = {'Train', 'Test'};

    for split_id = 1:2
        current_files = split_sets{split_id};
        current_mode  = split_names{split_id};

        for i = 1:length(current_files)
            filepath = fullfile(ROOT_DIR, current_files(i).name);
            fprintf('  正在处理 [%s]: %s\n', current_mode, current_files(i).name);

            tempData = load(filepath);
            varNames = fieldnames(tempData);
            raw_data = tempData.(varNames{1});    % 原始高采样率回波

            % 不再加高斯噪声，直接构造 60MHz clean / input 母体 1200x18000
            channel_60_clean = raw_data(1:3:end, :);
            channel_60_input = channel_60_clean;

            [h60, width60] = size(channel_60_clean);

            % 能切出 1200x2992 大块的起点
            max_start = width60 - INPUT_LEN_1200 + 1;
            if max_start < 1
                continue;
            end

            block_starts = 1 : SEQ_STEP : max_start;
            if block_starts(end) < max_start
                block_starts(end + 1) = max_start;
            end

            for block_start = block_starts
                % ========== 切当前序列的大块：1200 x 2992 ==========
                seq60_clean = extract_sequence_block_60mhz(channel_60_clean, block_start, SIG_H, INPUT_LEN_1200);
                seq60_input = extract_sequence_block_60mhz(channel_60_input, block_start, SIG_H, INPUT_LEN_1200);

                % ========== 序列级 master 阈值场（无高斯噪声） ==========
                [U_master_seq, sigma_seq, A_rt] = build_master_threshold_seq(seq60_input, q, As);

                % ========== 序列容器 ==========
                seq_GT_L    = zeros(PATCH_SIZE, PATCH_SIZE, N_SEQ, 'single');
                seq_input_L = zeros(PATCH_SIZE, PATCH_SIZE, N_SEQ, 'single');

                frame_mode_id     = zeros(1, N_SEQ, 'uint8');
                mode_mask_512_all = zeros(N_SEQ, PATCH_SIZE, 'uint8');

                for k = 1:N_SEQ
                    % ---------- 当前帧 patch ----------
                    [signal60_clean_patch, signal60_input_patch, U_master_patch] = ...
                        get_frame_patches(seq60_clean, seq60_input, U_master_seq, k, STEP, SIG_W);

                    % ---------- 当前帧模式掩码 ----------
                    [mode_mask_512, mode_mask_1200, frame_mode] = ...
                        get_frame_mode_masks(global_mode_mask_512, k, STEP, PATCH_SIZE, SIG_W, VALID_MARGIN);

                    % ---------- GT 成像 ----------
                    RC_gt   = Range_Compress(signal60_clean_patch, S60.fc, S60.tnrn, S60.gama, S60.R0, S60.C, S60.Fs, S60.Tp);
                    RCMC_gt = RCMC(RC_gt, S60.lambda, S60.fnrn, S60.fnan, S60.R0, S60.C, S60.v);
                    IMG_gt  = SAR_Imaging(RCMC_gt, S60.lambda, S60.Fs, S60.R0, S60.C, S60.v, S60.tnan, S60.Ta, S60.prf);
                    roi_gt = abs(IMG_gt(S60.nrn/2-S60.R_total/2+1:S60.nrn/2+S60.R_total/2, S60.nan/2-S60.A_num/2:S60.nan/2+S60.A_num/2-1));
                    img_gt_l_600 = single(minmaxnormalize_image(roi_gt, V_MAX_GT_L, V_MIN_GT_L));
                    seq_GT_L(:,:,k)    = crop_center(img_gt_l_600,  PATCH_SIZE);
                    % imagesc(img_gt_l_600);axis image;colormap gray;

                    % ---------- input 成像 ----------
                    % 上采样
                    signal60_patch_high = range_upsample_fft(signal60_input_patch, q);
                    % ==================================================================================================
                    % 构造上采样后对应的RD参数 
                    nrn_up = size(signal60_patch_high, 1);
                    Fs_up  = q * S60.Fs;
                    Tnrn_up   = 1 / Fs_up;
                    Tstart_up = 2 * S60.R0 / S60.C - nrn_up / 2 / Fs_up;
                    Tend_up   = 2 * S60.R0 / S60.C + (nrn_up / 2 - 1) / Fs_up;
                    tnrn_up   = (Tstart_up : Tnrn_up : Tend_up).';
                    % ==================================================================================================
                    % RT阈值1bit量化
                    channel_1bit_high = quantize_1bit_with_U(signal60_patch_high, U_master_patch);
                    % RC
                    RC_high = Range_Compress(channel_1bit_high, S60.fc, tnrn_up, S60.gama, S60.R0, S60.C, Fs_up, S60.Tp);
                    % 下采样
                    RC_crop = crop_range_doppler_to_width(RC_high, S60.nrn);
                    % 低采样率参数下继续成像
                    RCMC_crop = RCMC(RC_crop, S60.lambda, S60.fnrn, S60.fnan, S60.R0, S60.C, S60.v);
                    IMG_high  = SAR_Imaging(RCMC_crop, S60.lambda, S60.Fs, S60.R0, S60.C, S60.v, S60.tnan, S60.Ta, S60.prf);
                    roi_crop = abs(IMG_high(S60.nrn/2-S60.R_total/2+1:S60.nrn/2+S60.R_total/2, S60.nan/2-S60.A_num/2:S60.nan/2+S60.A_num/2-1));
                    norm_L_high = single(minmaxnormalize_image(roi_crop, V_MAX_Q_L, V_MIN_Q_L));
                    % 距离向上采样后再进行 1bit 阈值量化，虽然仍是 1bit 信号，但由于带限插值与相干成像增益，
                    % 重建图像的线性幅度分布可能更接近 60MHz GT，而不再与 180MHz 直降采样链路一致。
                    % roi_crop = roi_crop / prctile(roi_crop(:), 99);
                    % imagesc(norm_L_high);axis image;colormap gray;
                    seq_input_L(:,:,k) = crop_center(norm_L_high,  PATCH_SIZE);
                    

                    frame_mode_id(k)       = encode_frame_mode(frame_mode);
                    mode_mask_512_all(k,:) = uint8(mode_mask_512);
                end

                % ========== 命名 ==========
                if split_id == 1
                    save_name_l = sprintf('%s_L_seq_%06d.mat', core_name, global_train_idx);
                    save_path_l = fullfile(TRAIN_L_DIR, save_name_l);
                else
                    save_name_l = sprintf('%s_L_seq_%06d.mat', core_name, global_test_idx);
                    save_path_l = fullfile(TEST_L_DIR, save_name_l);
                end

                % ========== 转 uint8 保存 ==========
                seq_GT_L_u8    = to_uint8_image(seq_GT_L);
                seq_input_L_u8 = to_uint8_image(seq_input_L);

                save_sequence_hdf5( ...
                    save_path_l, ...
                    seq_GT_L_u8, seq_input_L_u8, ...
                    frame_mode_id, mode_mask_512_all, sigma_seq, A_rt);

                if split_id == 1
                    global_train_idx = global_train_idx + 1;
                else
                    global_test_idx = global_test_idx + 1;
                end
            end
        end
    end

    t = toc;
    fprintf("✅ [%s] 处理完毕！耗时: %.2fs\n", ROOT_DIR, t);
end

fprintf('\n🎉 全部完成。\n');


%% =========================================================
%% ==================== 局部函数区 =========================
%% =========================================================

% 裁剪4000+的整体信号块
function seq_block = extract_sequence_block_60mhz(channel_60, block_start, sig_h, block_len)
    row_end = sig_h;
    col_end = block_start + block_len - 1;

    if size(channel_60, 1) < row_end
        error('extract_sequence_block_60mhz: 行数不足');
    end
    if size(channel_60, 2) < col_end
        error('extract_sequence_block_60mhz: 列数不足');
    end

    seq_block = channel_60(1:row_end, block_start:col_end);
end

% 一次生成全局RT阈值（方位向要用，但是距离向不用，因为RT的阈值波动是以列为单位的，距离向列数不变，不影响
function [U_master_seq, sigma_seq, A_rt] = build_master_threshold_seq(seq60_input, q, As)
    seq_up = range_upsample_fft(seq60_input, q);   % [q*1200 x 2992]
    
    % 上采样后的阈值和没有上采样的阈值是一致的，这里可以统一用sigma_seq
    sigma_seq = sqrt(2 / pi) * mean(abs(seq_up(:)));
    A_rt = As * sigma_seq;

    phi_seq = 2 * pi * rand(size(seq_up, 1), 1);     % 序列级唯一随机相位
    U_master_seq = A_rt * exp(1i * phi_seq);         % [q*1200 x 1]
end

% 从整段序列信号中截取一patch的信号（1200，1200）
function [signal60_clean_patch, signal60_input_patch, U_master_patch] = ...
    get_frame_patches(seq60_clean, seq60_input, U_master_seq, k, step, sig_w)

    input_s = 1 + (k - 1) * step;
    input_e = input_s + sig_w - 1;

    signal60_clean_patch = seq60_clean(:, input_s:input_e);
    signal60_input_patch = seq60_input(:, input_s:input_e);

    U_master_patch = U_master_seq;   % [1 x 1200]
end

% 生成一patch的信号对应的掩码（1200，1200）
function [mode_mask_512, mode_mask_1200, frame_mode] = ...
    get_frame_mode_masks(global_mode_mask_512, k, step, patch_size, sig_w, valid_margin)

    valid_s = 1 + (k - 1) * step;
    valid_e = valid_s + patch_size - 1;

    mode_mask_512 = global_mode_mask_512(valid_s:valid_e);

    mode_mask_1200 = [ ...
        repmat(mode_mask_512(1),   1, valid_margin), ...
        mode_mask_512, ...
        repmat(mode_mask_512(end), 1, valid_margin) ...
    ];

    assert(numel(mode_mask_1200) == sig_w, 'mode_mask_1200 长度必须为 1200');

    if all(mode_mask_512)
        frame_mode = "high";
    elseif all(~mode_mask_512)
        frame_mode = "low";
    else
        frame_mode = "mixed";
    end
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


% 从600的图片中裁剪512的区域
function patch = crop_center(img, patch_size)
    [h, w] = size(img);
    assert(patch_size <= h && patch_size <= w, 'crop_center: patch_size 超出图像范围');

    r0 = floor((h - patch_size) / 2) + 1;
    c0 = floor((w - patch_size) / 2) + 1;

    patch = img(r0:r0 + patch_size - 1, c0:c0 + patch_size - 1);
end


function out = to_uint8_image(x)
    x = max(0, min(1, x));
    out = uint8(round(x * 255));
end

function id = encode_frame_mode(frame_mode)
    switch string(frame_mode)
        case "low"
            id = uint8(1);
        case "high"
            id = uint8(2);
        case "mixed"
            id = uint8(3);
        case "gt"
            id = uint8(4);
        otherwise
            id = uint8(0);
    end
end

function save_sequence_hdf5( ...
    save_path_l, ...
    seq_GT_L_u8, seq_input_L_u8, ...
    frame_mode_id, mode_mask_512_all, sigma_seq, A_rt)

    chunk_sz = [128, 128, size(seq_GT_L_u8, 3)];
    max_retries = 3;

    success_l = false;
    for retry_idx = 1:max_retries
        try
            if exist(save_path_l, 'file'), delete(save_path_l); end

            h5create(save_path_l, '/seq_GT_L',    size(seq_GT_L_u8),    ...
                'Datatype', 'uint8', 'ChunkSize', chunk_sz, 'Deflate', 5);
            h5create(save_path_l, '/seq_input_L', size(seq_input_L_u8), ...
                'Datatype', 'uint8', 'ChunkSize', chunk_sz, 'Deflate', 5);

            h5create(save_path_l, '/frame_mode_id', size(frame_mode_id), 'Datatype', 'uint8');
            h5create(save_path_l, '/mode_mask_512_all', size(mode_mask_512_all), 'Datatype', 'uint8');
            h5create(save_path_l, '/sigma_seq', 1, 'Datatype', 'single');
            h5create(save_path_l, '/A_rt',      1, 'Datatype', 'single');

            h5write(save_path_l, '/seq_GT_L',    seq_GT_L_u8);
            h5write(save_path_l, '/seq_input_L', seq_input_L_u8);
            h5write(save_path_l, '/frame_mode_id', frame_mode_id);
            h5write(save_path_l, '/mode_mask_512_all', mode_mask_512_all);
            h5write(save_path_l, '/sigma_seq', single(sigma_seq));
            h5write(save_path_l, '/A_rt',      single(A_rt));

            success_l = true;
            break;
        catch ME
            fprintf('  ⚠️ Linear 写入失败 (第 %d 次): %s\n', retry_idx, ME.message);
            pause(2);
        end
    end

    if ~success_l
        error('Linear 文件写入失败: %s', save_path_l);
    end
end
