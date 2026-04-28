clear; clc; close all;

%% 混合帧实验配置
% 这组参数固定一个场景、一个原始回波文件、一个序列块和一帧 mixed，
% 直接复用 seqdatacut_azimuth_25.m 的生成链路来做单帧诊断。
rng(42);

cfg.root_dir = "SAR_Dataset_Bangkok_1";
cfg.file_name = "rstart 1.mat";
cfg.block_start = 1;
cfg.frame_idx = 4;      % 第 3 帧是 mixed：高/低混合的第一帧
cfg.q = 3;
cfg.As = 0.6;
cfg.trans_width = 64;
cfg.edge_buffer = 50;

result = run_mixed_frame_experiment(cfg);

%% 最小验证：先确保拿到的确实是 mixed 帧，并且图像尺寸与指标有效
assert(result.frame_mode == "mixed", "目标帧不是 mixed，测试配置无效。");
assert(all(size(result.gt_db_512) == [512, 512]), "GT 图尺寸不正确。");
assert(all(size(result.mix_db_512) == [512, 512]), "mix 图尺寸不正确。");
assert(isfinite(result.psnr_db_dataset), "按原脚本口径计算的 PSNR 无效。");
assert(isfinite(result.ssim_db_dataset), "按原脚本口径计算的 SSIM 无效。");
assert(isfinite(result.psnr_db_gt_norm), "按 GT 统一口径计算的 PSNR 无效。");
assert(isfinite(result.ssim_db_gt_norm), "按 GT 统一口径计算的 SSIM 无效。");

%% 输出实验结果
fprintf("scene              = %s\n", result.root_dir);
fprintf("file               = %s\n", result.file_name);
fprintf("block_start        = %d\n", result.block_start);
fprintf("frame_idx          = %d\n", result.frame_idx);
fprintf("frame_mode         = %s\n", result.frame_mode);
fprintf("sigma_seq          = %.6f\n", result.sigma_seq);
fprintf("A_rt               = %.6f\n", result.A_rt);
fprintf("mix_scale_factor   = %.6f\n", result.mix_dbg.scale_factor);
fprintf("mixed_boundaries   = %s\n", mat2str(result.mix_dbg.boundaries));
fprintf("\n");
fprintf("[按原脚本归一化口径]\n");
fprintf("psnr_db_dataset    = %.6f dB\n", result.psnr_db_dataset);
fprintf("ssim_db_dataset    = %.6f\n", result.ssim_db_dataset);
fprintf("psnr_l_dataset     = %.6f dB\n", result.psnr_l_dataset);
fprintf("ssim_l_dataset     = %.6f\n", result.ssim_l_dataset);
fprintf("\n");
fprintf("[统一使用 GT 归一化口径]\n");
fprintf("psnr_db_gt_norm    = %.6f dB\n", result.psnr_db_gt_norm);
fprintf("ssim_db_gt_norm    = %.6f\n", result.ssim_db_gt_norm);
fprintf("psnr_l_gt_norm     = %.6f dB\n", result.psnr_l_gt_norm);
fprintf("ssim_l_gt_norm     = %.6f\n", result.ssim_l_gt_norm);

show_experiment(result);

function result = run_mixed_frame_experiment(cfg)
    %% 从主脚本继承的固定配置
    n_seq = 25;
    step = 128;
    sig_h = 1200;
    sig_w = 1200;
    img_valid = 600;
    patch_size = 512;
    valid_margin = (sig_w - patch_size) / 2;
    logic_len_512 = patch_size + (n_seq - 1) * step;
    input_len_1200 = sig_w + (n_seq - 1) * step;

    %% 读取参数、阈值和原始数据
    s60 = load("FS60_params.mat");
    norm_ctx = load(fullfile(cfg.root_dir, cfg.root_dir + ".mat"));

    file_path = fullfile(cfg.root_dir, cfg.file_name);
    temp_data = load(file_path);
    var_names = fieldnames(temp_data);
    raw_data = temp_data.(var_names{1});

    % 这里严格复用主脚本设定：输入支路直接使用 60MHz clean 回波。
    channel_60_clean = raw_data(1:3:end, :);
    channel_60_input = channel_60_clean;

    if size(channel_60_clean, 1) < sig_h
        error("60MHz 数据高度不足 %d。", sig_h);
    end

    max_start = size(channel_60_clean, 2) - input_len_1200 + 1;
    if cfg.block_start < 1 || cfg.block_start > max_start
        error("block_start 超出范围，合法范围为 [1, %d]。", max_start);
    end

    if cfg.frame_idx < 1 || cfg.frame_idx > n_seq
        error("frame_idx 超出范围，合法范围为 [1, %d]。", n_seq);
    end

    %% 构造当前序列块和 master 随机相位阈值
    global_mode_mask_512 = build_global_mode_mask_512(logic_len_512);

    seq60_clean = extract_sequence_block_60mhz( ...
        channel_60_clean, cfg.block_start, sig_h, input_len_1200);
    seq60_input = extract_sequence_block_60mhz( ...
        channel_60_input, cfg.block_start, sig_h, input_len_1200);

    [u_master_seq, sigma_seq, a_rt] = build_master_threshold_seq( ...
        seq60_input, cfg.q, cfg.As);

    [signal60_clean_patch, signal60_input_patch, u_master_patch] = ...
        get_frame_patches(seq60_clean, seq60_input, u_master_seq, ...
        cfg.frame_idx, step, sig_w, cfg.q);

    [mode_mask_512, mode_mask_1200, frame_mode] = ...
        get_frame_mode_masks(global_mode_mask_512, cfg.frame_idx, ...
        step, patch_size, sig_w, valid_margin);

    %% 走完整的 GT / mixed 成像链路
    [img_gt_db_600, img_gt_l_600, roi_gt_600] = imaging_interface_experiment( ...
        signal60_clean_patch, [], [], "gt", s60, cfg.q, ...
        cfg.trans_width, cfg.edge_buffer, img_valid, norm_ctx);

    [img_mix_db_600, img_mix_l_600, roi_mix_600, mix_dbg] = imaging_interface_experiment( ...
        signal60_input_patch, u_master_patch, mode_mask_1200, frame_mode, ...
        s60, cfg.q, cfg.trans_width, cfg.edge_buffer, img_valid, norm_ctx);

    gt_db_512 = crop_center(img_gt_db_600, patch_size);
    gt_l_512 = crop_center(img_gt_l_600, patch_size);
    mix_db_512 = crop_center(img_mix_db_600, patch_size);
    mix_l_512 = crop_center(img_mix_l_600, patch_size);

    roi_gt_512 = crop_center(roi_gt_600, patch_size);
    roi_mix_512 = crop_center(roi_mix_600, patch_size);

    %% 原脚本口径：直接比较导出的 DB / Linear 图
    [psnr_db_dataset, ssim_db_dataset] = calc_metrics(mix_db_512, gt_db_512);
    [psnr_l_dataset, ssim_l_dataset] = calc_metrics(mix_l_512, gt_l_512);

    %% 统一 GT 口径：排除 mixed / high 与 low 使用不同阈值带来的评价偏差
    gt_db_gt_norm = normalize_one(roi_gt_512, norm_ctx.V_MAX_GT, norm_ctx.V_MIN_GT, "db");
    mix_db_gt_norm = normalize_one(roi_mix_512, norm_ctx.V_MAX_GT, norm_ctx.V_MIN_GT, "db");
    gt_l_gt_norm = normalize_one(roi_gt_512, norm_ctx.V_MAX_GT_L, norm_ctx.V_MIN_GT_L, "linear");
    mix_l_gt_norm = normalize_one(roi_mix_512, norm_ctx.V_MAX_GT_L, norm_ctx.V_MIN_GT_L, "linear");

    [psnr_db_gt_norm, ssim_db_gt_norm] = calc_metrics(mix_db_gt_norm, gt_db_gt_norm);
    [psnr_l_gt_norm, ssim_l_gt_norm] = calc_metrics(mix_l_gt_norm, gt_l_gt_norm);

    result = struct();
    result.root_dir = cfg.root_dir;
    result.file_name = cfg.file_name;
    result.block_start = cfg.block_start;
    result.frame_idx = cfg.frame_idx;
    result.frame_mode = frame_mode;
    result.mode_mask_512 = mode_mask_512;
    result.mode_mask_1200 = mode_mask_1200;
    result.sigma_seq = sigma_seq;
    result.A_rt = a_rt;
    result.mix_dbg = mix_dbg;

    result.gt_db_512 = gt_db_512;
    result.gt_l_512 = gt_l_512;
    result.mix_db_512 = mix_db_512;
    result.mix_l_512 = mix_l_512;
    result.gt_db_gt_norm = gt_db_gt_norm;
    result.gt_l_gt_norm = gt_l_gt_norm;
    result.mix_db_gt_norm = mix_db_gt_norm;
    result.mix_l_gt_norm = mix_l_gt_norm;

    result.psnr_db_dataset = psnr_db_dataset;
    result.ssim_db_dataset = ssim_db_dataset;
    result.psnr_l_dataset = psnr_l_dataset;
    result.ssim_l_dataset = ssim_l_dataset;
    result.psnr_db_gt_norm = psnr_db_gt_norm;
    result.ssim_db_gt_norm = ssim_db_gt_norm;
    result.psnr_l_gt_norm = psnr_l_gt_norm;
    result.ssim_l_gt_norm = ssim_l_gt_norm;
end

function global_mode_mask_512 = build_global_mode_mask_512(logic_len)
    % 全局有效轴模式与主脚本保持一致：H(640)-L(896)-H(512)-L(896)-H(640)。
    assert(logic_len == 3584, "当前固定逻辑长度应为 3584。");
    global_mode_mask_512 = false(1, logic_len);
    global_mode_mask_512(1:640) = true;
    global_mode_mask_512(1537:2048) = true;
    global_mode_mask_512(2945:3584) = true;
end

function seq_block = extract_sequence_block_60mhz(channel_60, block_start, sig_h, block_len)
    % 先切出完整序列块，再从这个块中按帧滑窗，保证和主脚本一致。
    row_end = sig_h;
    col_end = block_start + block_len - 1;
    seq_block = channel_60(1:row_end, block_start:col_end);
end

function [u_master_seq, sigma_seq, a_rt] = build_master_threshold_seq(seq60_input, q, as_coeff)
    % master 阈值先在方位向上采样尺度下生成，然后每帧从中截取对应片段。
    seq_up = azimuth_upsample_fft(seq60_input, q);
    sigma_seq = sqrt(2 / pi) * mean(abs(seq_up(:)));
    a_rt = as_coeff * sigma_seq;
    phi_seq = 2 * pi * rand(1, size(seq_up, 2));
    u_master_seq = a_rt * exp(1i * phi_seq);
end

function [signal60_clean_patch, signal60_input_patch, u_master_patch] = ...
    get_frame_patches(seq60_clean, seq60_input, u_master_seq, frame_idx, step, sig_w, q)
    % 一帧 mixed 的输入来自 1200 列 patch，同时取出同位置的高采样阈值。
    input_s = 1 + (frame_idx - 1) * step;
    input_e = input_s + sig_w - 1;

    signal60_clean_patch = seq60_clean(:, input_s:input_e);
    signal60_input_patch = seq60_input(:, input_s:input_e);

    fine_s = q * (input_s - 1) + 1;
    fine_e = fine_s + q * sig_w - 1;
    u_master_patch = u_master_seq(fine_s:fine_e);
end

function [mode_mask_512, mode_mask_1200, frame_mode] = ...
    get_frame_mode_masks(global_mode_mask_512, frame_idx, step, patch_size, sig_w, valid_margin)
    % 512 列是真正评估区域，1200 列掩膜通过边缘复制扩展到成像输入宽度。
    valid_s = 1 + (frame_idx - 1) * step;
    valid_e = valid_s + patch_size - 1;

    mode_mask_512 = global_mode_mask_512(valid_s:valid_e);
    mode_mask_1200 = [ ...
        repmat(mode_mask_512(1), 1, valid_margin), ...
        mode_mask_512, ...
        repmat(mode_mask_512(end), 1, valid_margin)];

    if all(mode_mask_512)
        frame_mode = "high";
    elseif all(~mode_mask_512)
        frame_mode = "low";
    else
        frame_mode = "mixed";
    end

    assert(numel(mode_mask_1200) == sig_w, "mode_mask_1200 长度必须为 1200。");
end

function [img_db_600, img_l_600, roi600, dbg] = imaging_interface_experiment( ...
    signal60_patch, u_master_patch, mode_mask_1200, frame_mode, ...
    s60, q, trans_width, edge_buffer, img_valid, norm_ctx)
    % 这里直接复用主脚本的分支逻辑，确保 mixed 帧不是近似替代链路。
    dbg = struct();

    switch string(frame_mode)
        case "gt"
            rc = Range_Compress( ...
                signal60_patch, ...
                s60.fc, s60.tnrn, s60.gama, s60.R0, s60.C, s60.Fs, s60.Tp);
            norm_key = "gt";

        case "low"
            rc = build_low_rc(signal60_patch, u_master_patch, s60, q);
            norm_key = "low";

        case "high"
            rc = build_high_rc(signal60_patch, u_master_patch, s60, q);
            norm_key = "high";

        case "mixed"
            [rc, dbg] = build_mixed_rc_from_master( ...
                signal60_patch, u_master_patch, mode_mask_1200, ...
                s60, q, trans_width, edge_buffer);
            norm_key = "mixed";

        otherwise
            error("未知 frame_mode: %s", string(frame_mode));
    end

    rcmc_out = RCMC(rc, s60.lambda, s60.fnrn, s60.fnan, s60.R0, s60.C, s60.v);
    img = SAR_Imaging(rcmc_out, s60.lambda, s60.Fs, s60.R0, s60.C, ...
        s60.v, s60.tnan, s60.Ta, s60.prf);

    roi600 = extract_valid_image(abs(img), s60, img_valid);
    [img_db_600, img_l_600] = normalize_roi_pair(roi600, norm_key, norm_ctx);
end

function rc_low = build_low_rc(signal60_patch, u_master_patch, s60, q)
    % low 分支：直接在 coarse grid 上量化，再走 60MHz RC。
    [nrn, ~] = size(signal60_patch);
    u_low_vec = u_master_patch(1:q:end);
    u_low = repmat(u_low_vec, nrn, 1);
    sig_low_1bit = quantize_1bit_with_U(signal60_patch, u_low);
    rc_low = Range_Compress( ...
        sig_low_1bit, ...
        s60.fc, s60.tnrn, s60.gama, s60.R0, s60.C, s60.Fs, s60.Tp);
end

function rc_high = build_high_rc(signal60_patch, u_master_patch, s60, q)
    % high 分支：先做方位向上采样，在高采样尺度量化，再裁回原宽度。
    [nrn, nan0] = size(signal60_patch);
    signal_up = azimuth_upsample_fft(signal60_patch, q);
    u_high = repmat(u_master_patch, nrn, 1);
    sig_high_1bit = quantize_1bit_with_U(signal_up, u_high);

    rc_high_up = Range_Compress( ...
        sig_high_1bit, ...
        s60.fc, s60.tnrn, s60.gama, s60.R0, s60.C, s60.Fs, s60.Tp);

    rc_high = crop_azimuth_doppler_to_width(rc_high_up, nan0);
end

function [rc_mix, dbg] = build_mixed_rc_from_master( ...
    signal60_patch, u_master_patch, mode_mask, s60, q, trans_width, edge_buffer)
    % mixed 分支完整复刻主脚本：
    % 先分别生成 low / high 两条 RC，再做边界能量对齐和软权重混合。
    [nrn, nan0] = size(signal60_patch);
    mode_mask = reshape(logical(mode_mask), 1, []);

    u_low_vec = u_master_patch(1:q:end);
    u_low = repmat(u_low_vec, nrn, 1);
    sig_low_1bit = quantize_1bit_with_U(signal60_patch, u_low);
    rc_low = Range_Compress( ...
        sig_low_1bit, ...
        s60.fc, s60.tnrn, s60.gama, s60.R0, s60.C, s60.Fs, s60.Tp);

    signal_up = azimuth_upsample_fft(signal60_patch, q);
    u_high = repmat(u_master_patch, nrn, 1);
    sig_high_1bit = quantize_1bit_with_U(signal_up, u_high);
    rc_high_up = Range_Compress( ...
        sig_high_1bit, ...
        s60.fc, s60.tnrn, s60.gama, s60.R0, s60.C, s60.Fs, s60.Tp);
    rc_high = crop_azimuth_doppler_to_width(rc_high_up, nan0);

    boundaries = find(diff(double(mode_mask)) ~= 0);
    scale_list = [];

    for b = boundaries
        left_is_high = mode_mask(b);
        right_is_high = mode_mask(b + 1);

        idx_left = max(1, b - edge_buffer + 1):b;
        idx_right = (b + 1):min(nan0, b + edge_buffer);

        if left_is_high && ~right_is_high
            p_high = mean(abs(rc_high(:, idx_left)).^2, "all");
            p_low = mean(abs(rc_low(:, idx_right)).^2, "all");
        elseif ~left_is_high && right_is_high
            p_high = mean(abs(rc_high(:, idx_right)).^2, "all");
            p_low = mean(abs(rc_low(:, idx_left)).^2, "all");
        else
            continue;
        end

        if p_high > 0 && p_low > 0
            scale_list(end + 1) = sqrt(p_low / p_high); %#ok<AGROW>
        end
    end

    if isempty(scale_list)
        scale_factor = 1;
    else
        scale_factor = median(scale_list);
    end

    rc_high = rc_high * scale_factor;

    w_high = build_soft_weight_from_mask(mode_mask, trans_width);
    w = repmat(w_high, nrn, 1);
    rc_mix = w .* rc_high + (1 - w) .* rc_low;

    dbg = struct();
    dbg.scale_factor = scale_factor;
    dbg.w_high = w_high;
    dbg.boundaries = boundaries;
    dbg.mode_mask = mode_mask;
end

function s1 = quantize_1bit_with_U(s, u)
    % 复数 1-bit 量化：实部和虚部分别做带偏置符号量化。
    re = ones(size(s), "like", real(s));
    im = ones(size(s), "like", real(s));
    re(real(s) + real(u) < 0) = -1;
    im(imag(s) + imag(u) < 0) = -1;
    s1 = complex(re, im);
end

function w_high = build_soft_weight_from_mask(mode_mask, trans_width)
    % 在 high/low 边界上做线性软过渡，避免硬切造成明显接缝。
    nan0 = numel(mode_mask);
    w_high = double(mode_mask);
    half_w = trans_width / 2;
    boundaries = find(diff(double(mode_mask)) ~= 0);

    for b = boundaries
        l = max(1, b - half_w + 1);
        r = min(nan0, b + half_w);
        len = r - l + 1;

        if mode_mask(b) == 1 && mode_mask(b + 1) == 0
            ramp = linspace(1, 0, len);
        else
            ramp = linspace(0, 1, len);
        end

        w_high(l:r) = ramp;
    end
end

function s_up = azimuth_upsample_fft(s, q)
    % 方位向频域补零上采样，与主脚本保持相同实现。
    [nr, na] = size(s);
    na_up = q * na;
    sf = fftshift(fft(s, [], 2), 2);

    pad_total = na_up - na;
    pad_left = floor(pad_total / 2);
    pad_right = pad_total - pad_left;

    sf_up = [zeros(nr, pad_left, "like", sf), sf, zeros(nr, pad_right, "like", sf)];
    s_up = ifft(ifftshift(sf_up, 2), [], 2) * q;
end

function x_crop = crop_azimuth_doppler_to_width(x, target_width)
    % high 支路 RC 在上采样宽度生成，再在方位多普勒域裁回原宽度。
    [~, na_up] = size(x);
    xf = fftshift(fft(x, [], 2), 2);
    c = floor(na_up / 2) + 1;
    h = floor(target_width / 2);

    if mod(target_width, 2) == 0
        idx = (c - h):(c + h - 1);
    else
        idx = (c - h):(c + h);
    end

    xf_crop = xf(:, idx);
    x_crop = ifft(ifftshift(xf_crop, 2), [], 2);
end

function roi = extract_valid_image(img_abs, meta, valid_size)
    roi0 = extract_roi(img_abs, meta);
    roi = crop_center(roi0, valid_size);
end

function roi = extract_roi(img, meta)
    % 和主脚本一样，先截取成像有效区，再从中裁实验图。
    rng_idx = 1:size(img, 1);
    az_idx = 1:size(img, 2);

    if isfield(meta, "nrn") && isfield(meta, "R_total")
        r0 = floor(meta.nrn / 2 - meta.R_total / 2) + 1;
        r1 = r0 + meta.R_total - 1;
        rng_idx = max(1, r0):min(size(img, 1), r1);
    end

    if isfield(meta, "nan") && isfield(meta, "A_num")
        a0 = floor(meta.nan / 2 - meta.A_num / 2) + 1;
        a1 = a0 + meta.A_num - 1;
        az_idx = max(1, a0):min(size(img, 2), a1);
    end

    roi = img(rng_idx, az_idx);
end

function patch = crop_center(img, patch_size)
    [h, w] = size(img);
    r0 = floor((h - patch_size) / 2) + 1;
    c0 = floor((w - patch_size) / 2) + 1;
    patch = img(r0:r0 + patch_size - 1, c0:c0 + patch_size - 1);
end

function [img_db, img_l] = normalize_roi_pair(roi_mag, mode_key, norm_ctx)
    [vmax_db, vmin_db, vmax_l, vmin_l] = pick_norm_pair(norm_ctx, mode_key);
    img_db = normalize_one(roi_mag, vmax_db, vmin_db, "db");
    img_l = normalize_one(roi_mag, vmax_l, vmin_l, "linear");
end

function [vmax_db, vmin_db, vmax_l, vmin_l] = pick_norm_pair(norm_ctx, mode_key)
    % 这里完整保留主脚本的归一化口径选择逻辑。
    switch string(mode_key)
        case "gt"
            vmax_db = norm_ctx.V_MAX_GT;
            vmin_db = norm_ctx.V_MIN_GT;
            vmax_l = norm_ctx.V_MAX_GT_L;
            vmin_l = norm_ctx.V_MIN_GT_L;

        case "low"
            vmax_db = norm_ctx.V_MAX_60;
            vmin_db = norm_ctx.V_MIN_60;
            vmax_l = norm_ctx.V_MAX_60_L;
            vmin_l = norm_ctx.V_MIN_60_L;

        case {"high", "mixed"}
            if isfield(norm_ctx, "V_MAX_RT") && isfield(norm_ctx, "V_MIN_RT")
                vmax_db = norm_ctx.V_MAX_RT;
                vmin_db = norm_ctx.V_MIN_RT;
                vmax_l = norm_ctx.V_MAX_RT_L;
                vmin_l = norm_ctx.V_MIN_RT_L;
            elseif isfield(norm_ctx, "V_MAX_180") && isfield(norm_ctx, "V_MIN_180")
                vmax_db = norm_ctx.V_MAX_180;
                vmin_db = norm_ctx.V_MIN_180;
                vmax_l = norm_ctx.V_MAX_180_L;
                vmin_l = norm_ctx.V_MIN_180_L;
            else
                vmax_db = norm_ctx.V_MAX_60;
                vmin_db = norm_ctx.V_MIN_60;
                vmax_l = norm_ctx.V_MAX_60_L;
                vmin_l = norm_ctx.V_MIN_60_L;
            end
    end
end

function out = normalize_one(img, vmax, vmin, mode_kind)
    % 输出统一限制到 [0, 1]，便于直接计算 PSNR / SSIM。
    if mode_kind == "db"
        if exist("sar_normalize_modality", "file")
            out = sar_normalize_modality(img, vmax, vmin);
        else
            img_db = 20 * log10(abs(img) + 1e-5);
            out = (img_db - vmin) ./ (vmax - vmin + eps);
        end
    else
        if exist("minmaxnormalize_image", "file")
            out = minmaxnormalize_image(img, vmax, vmin);
        else
            out = (img - vmin) ./ (vmax - vmin + eps);
        end
    end

    out = max(0, min(1, out));
end

function [psnr_val, ssim_val] = calc_metrics(pred, gt)
    pred = single(pred);
    gt = single(gt);
    psnr_val = psnr(pred, gt);
    ssim_val = ssim(pred, gt);
end

function show_experiment(result)
    % 图像面板便于直接观察 mixed 帧和 GT 的差异分布。
    figure(1);
    tiledlayout(2, 3, "Padding", "compact", "TileSpacing", "compact");

    nexttile;
    imagesc(result.gt_db_512);
    axis image off;
    title("GT dB");
    colormap gray;

    nexttile;
    imagesc(result.mix_db_512);
    axis image off;
    title("mix dB");

    nexttile;
    imagesc(abs(result.mix_db_512 - result.gt_db_512));
    axis image off;
    title("|mix - GT| dB");

    nexttile;
    imagesc(result.gt_l_512);
    axis image off;
    title("GT Linear");

    nexttile;
    imagesc(result.mix_l_512);
    axis image off;
    title("mix Linear");

    nexttile;
    imagesc(abs(result.mix_l_512 - result.gt_l_512));
    axis image off;
    title("|mix - GT| Linear");
end
