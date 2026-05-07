clear; clc; close all;

%% 混合率扫描实验
% 目标：
% 1. 抽取当前 seqdatacut_azimuth_25.m 的 mix 成像链路。
% 2. 任取一张原始回波，构造单边界的高/低采样率混合掩膜。
% 3. 将高采样占比从 0% 扫到 100%，统计 PSNR / SSIM 曲线。

rng(42);

%% ==================== 实验配置 ====================
cfg.root_dir = "SAR_Dataset_city2_histeq";
cfg.file_name = "rstart 1.mat";
cfg.col_start = 2200;

cfg.sig_h = 1200;
cfg.sig_w = 1200;
cfg.img_valid = 600;
cfg.patch_size = 512;

cfg.q = 3;
cfg.As = 0.6;
cfg.trans_width = 64;
cfg.edge_buffer = 50;
cfg.mix_ratio_list = linspace(0, 1, 21);

%% ==================== 运行实验 ====================
result = run_mix_ratio_curve_experiment(cfg);

%% ==================== 最小验证 ====================
assert(isfield(result, "mix_ratio_list"), "缺少 mix_ratio_list。");
assert(isfield(result, "psnr_curve"), "缺少 psnr_curve。");
assert(isfield(result, "ssim_curve"), "缺少 ssim_curve。");
assert(numel(result.mix_ratio_list) == numel(result.psnr_curve), "PSNR 曲线长度不匹配。");
assert(numel(result.mix_ratio_list) == numel(result.ssim_curve), "SSIM 曲线长度不匹配。");
assert(all(isfinite(result.psnr_curve)), "PSNR 曲线包含无效值。");
assert(all(isfinite(result.ssim_curve)), "SSIM 曲线包含无效值。");

%% ==================== 输出结果 ====================
fprintf("scene           = %s\n", result.root_dir);
fprintf("file            = %s\n", result.file_name);
fprintf("col_start       = %d\n", result.col_start);
fprintf("sigma_patch     = %.6f\n", result.sigma_patch);
fprintf("A_rt            = %.6f\n", result.A_rt);
fprintf("best_ratio      = %.1f%%\n", result.best_ratio * 100);
fprintf("best_psnr       = %.6f dB\n", result.best_psnr);
fprintf("best_ssim       = %.6f\n", result.best_ssim);

plot_mix_ratio_curves(result);

function result = run_mix_ratio_curve_experiment(cfg)
    %% 读取参数和原始回波
    s60 = load("FS60_params.mat");

    file_path = fullfile(cfg.root_dir, cfg.file_name);
    temp_data = load(file_path);
    var_names = fieldnames(temp_data);
    raw_data = temp_data.(var_names{1});

    % 与 seqdatacut_azimuth_25.m 一致：基础输入先降为 60MHz。
    channel_60_clean = raw_data(1:3:end, :);
    signal60_clean_patch = extract_patch(channel_60_clean, cfg.col_start, cfg.sig_h, cfg.sig_w);
    signal60_input_patch = signal60_clean_patch;

    % 当前脚本中的 RT 阈值生成方式：先在方位向上采样尺度生成整列共享阈值。
    [u_master_patch, sigma_patch, a_rt] = build_master_threshold_patch( ...
        signal60_input_patch, cfg.q, cfg.As);

    % GT 参考图：纯 60MHz clean 成像。
    roi_gt = build_gt_roi(signal60_clean_patch, s60, cfg.img_valid, cfg.patch_size);
    gt_img = roi_gt / max(roi_gt(:) + eps);

    num_ratio = numel(cfg.mix_ratio_list);
    psnr_curve = zeros(1, num_ratio);
    ssim_curve = zeros(1, num_ratio);
    boundary_curve = zeros(1, num_ratio);
    scale_curve = zeros(1, num_ratio);

    snapshot_idx = unique(round(linspace(1, num_ratio, 5)));
    snapshots = struct();

    for i = 1:num_ratio
        mix_ratio = cfg.mix_ratio_list(i);
        mode_mask_1200 = build_mode_mask_from_ratio(cfg.sig_w, mix_ratio);

        % 这里直接复刻当前 seqdatacut_azimuth_25.m 的 mixed RC 流程。
        [rc_mix, dbg] = build_mixed_rc_from_master( ...
            signal60_input_patch, u_master_patch, mode_mask_1200, ...
            s60, cfg.q, cfg.trans_width, cfg.edge_buffer);

        roi_mix = build_mix_roi(rc_mix, s60, cfg.img_valid, cfg.patch_size);
        mix_img = roi_mix / max(roi_mix(:) + eps);

        [psnr_curve(i), ssim_curve(i)] = calc_metrics(mix_img, gt_img);
        boundary_curve(i) = sum(mode_mask_1200);
        scale_curve(i) = dbg.scale_factor;

        if any(snapshot_idx == i)
            field_name = sprintf("ratio_%03d", round(mix_ratio * 100));
            snapshots.(field_name) = mix_img;
        end
    end

    [best_psnr, best_idx] = max(psnr_curve);
    best_ratio = cfg.mix_ratio_list(best_idx);
    best_ssim = ssim_curve(best_idx);

    result = struct();
    result.root_dir = cfg.root_dir;
    result.file_name = cfg.file_name;
    result.col_start = cfg.col_start;
    result.sigma_patch = sigma_patch;
    result.A_rt = a_rt;
    result.mix_ratio_list = cfg.mix_ratio_list;
    result.gt_img = gt_img;
    result.psnr_curve = psnr_curve;
    result.ssim_curve = ssim_curve;
    result.boundary_curve = boundary_curve;
    result.scale_curve = scale_curve;
    result.best_ratio = best_ratio;
    result.best_psnr = best_psnr;
    result.best_ssim = best_ssim;
    result.snapshots = snapshots;
end

function patch = extract_patch(channel_60, col_start, sig_h, sig_w)
    % 从 60MHz 原始回波中截一个固定 patch，便于比较不同混合率。
    row_end = sig_h;
    col_end = col_start + sig_w - 1;

    if size(channel_60, 1) < row_end
        error("输入数据行数不足，无法截取 %d 行。", sig_h);
    end
    if size(channel_60, 2) < col_end
        error("输入数据列数不足，无法截取从 %d 开始的 %d 列。", col_start, sig_w);
    end

    patch = channel_60(1:row_end, col_start:col_end);
end

function [u_master_patch, sigma_patch, a_rt] = build_master_threshold_patch(signal60_input_patch, q, as_coeff)
    % 与主脚本一致：阈值在高采样尺度生成，并在一整列上共享。
    signal_up = azimuth_upsample_fft(signal60_input_patch, q);
    sigma_patch = sqrt(2 / pi) * mean(abs(signal_up(:)));
    a_rt = as_coeff * sigma_patch;
    phi_patch = 2 * pi * rand(1, size(signal_up, 2));
    u_master_patch = a_rt * exp(1i * phi_patch);
end

function roi_gt = build_gt_roi(signal60_clean_patch, s60, img_valid, patch_size)
    % GT 链路不掺入 mixed 逻辑，只保留 60MHz clean 成像结果。
    rc_gt = Range_Compress( ...
        signal60_clean_patch, ...
        s60.fc, s60.tnrn, s60.gama, s60.R0, s60.C, s60.Fs, s60.Tp);
    rcmc_gt = RCMC(rc_gt, s60.lambda, s60.fnrn, s60.fnan, s60.R0, s60.C, s60.v);
    img_gt = SAR_Imaging(rcmc_gt, s60.lambda, s60.Fs, s60.R0, s60.C, ...
        s60.v, s60.tnan, s60.Ta, s60.prf);

    roi_gt_600 = extract_valid_image(abs(img_gt), s60, img_valid);
    roi_gt = crop_center(roi_gt_600, patch_size);
end

function roi_mix = build_mix_roi(rc_mix, s60, img_valid, patch_size)
    % mixed RC 拼接完成后，再统一走 RCMC 和成像。
    rcmc_mix = RCMC(rc_mix, s60.lambda, s60.fnrn, s60.fnan, s60.R0, s60.C, s60.v);
    img_mix = SAR_Imaging(rcmc_mix, s60.lambda, s60.Fs, s60.R0, s60.C, ...
        s60.v, s60.tnan, s60.Ta, s60.prf);

    roi_mix_600 = extract_valid_image(abs(img_mix), s60, img_valid);
    roi_mix = crop_center(roi_mix_600, patch_size);
end

function mode_mask = build_mode_mask_from_ratio(sig_w, mix_ratio)
    % 这里人为构造单边界 mask：
    % 左边是 high，右边是 low，high 的列数直接等于混合率。
    k_boundary = round(sig_w * mix_ratio);
    mode_mask = false(1, sig_w);
    if k_boundary > 0
        mode_mask(1:k_boundary) = true;
    end
end

function rc_low = build_low_rc(signal60_patch, u_master_patch, s60, q)
    % 与主脚本一致：coarse grid 上做 1-bit 量化，再进行 60MHz RC。
    [nrn, ~] = size(signal60_patch);
    u_low_vec = u_master_patch(1:q:end);
    u_low = repmat(u_low_vec, nrn, 1);
    sig_low_1bit = quantize_1bit_with_U(signal60_patch, u_low);
    rc_low = Range_Compress( ...
        sig_low_1bit, ...
        s60.fc, s60.tnrn, s60.gama, s60.R0, s60.C, s60.Fs, s60.Tp);
end

function rc_high = build_high_rc(signal60_patch, u_master_patch, s60, q)
    % 与主脚本一致：先方位向上采样，再量化，再裁回原宽度。
    [nrn, nan0] = size(signal60_patch);
    signal_up = azimuth_upsample_fft(signal60_patch, q);
    u_high = repmat(u_master_patch, nrn, 1);
    sig_high_1bit = quantize_1bit_with_U(signal_up, u_high);

    rc_high_up = Range_Compress( ...
        sig_high_1bit, ...
        s60.fc, s60.tnrn, s60.gama, s60.R0, s60.C, s60.Fs, s60.Tp);
    rc_high = crop_azimuth_doppler_to_width(rc_high_up, nan0);
end

function [RC_mix, dbg] = build_mixed_rc_from_master( ...
    signal60_patch, U_master_patch, mode_mask, S60, q, trans_width, edge_buffer)
    % 这里完整复刻当前 seqdatacut_azimuth_25.m 的 mixed RC 流程：
    % 1. 先生成 RC_low / RC_high
    % 2. 用边界局部能量做 scale_factor
    % 3. 按 mode_mask 直接硬拼接
    [nrn, nan0] = size(signal60_patch);
    assert(nan0 == 1200, "signal60_patch 宽度必须是 1200。");
    assert(numel(U_master_patch) == q * nan0, "U_master_patch 长度必须是 q*1200。");
    assert(numel(mode_mask) == nan0, "mode_mask 长度必须是 1200。");

    mode_mask = reshape(logical(mode_mask), 1, []);
    dbg = struct();

    u_low_vec = U_master_patch(1:q:end);
    U_low = repmat(u_low_vec, nrn, 1);
    sig_low_1bit = quantize_1bit_with_U(signal60_patch, U_low);
    RC_low = Range_Compress( ...
        sig_low_1bit, ...
        S60.fc, S60.tnrn, S60.gama, S60.R0, S60.C, S60.Fs, S60.Tp);

    signal_up = azimuth_upsample_fft(signal60_patch, q);
    U_high = repmat(U_master_patch, nrn, 1);
    sig_high_1bit = quantize_1bit_with_U(signal_up, U_high);
    RC_high_up = Range_Compress( ...
        sig_high_1bit, ...
        S60.fc, S60.tnrn, S60.gama, S60.R0, S60.C, S60.Fs, S60.Tp);
    RC_high = crop_azimuth_doppler_to_width(RC_high_up, nan0);

    if all(~mode_mask)
        RC_mix = RC_low;
        dbg.scale_factor = 1;
        dbg.boundaries = [];
        dbg.splice_mode = "hard";
        return;
    elseif all(mode_mask)
        RC_mix = RC_high;
        dbg.scale_factor = 1;
        dbg.boundaries = [];
        dbg.splice_mode = "hard";
        return;
    end

    boundaries = find(diff(double(mode_mask)) ~= 0);
    scale_list = [];

    for b = boundaries
        left_is_high = mode_mask(b);
        right_is_high = mode_mask(b + 1);

        idx_left = max(1, b - edge_buffer + 1):b;
        idx_right = (b + 1):min(nan0, b + edge_buffer);

        if left_is_high && ~right_is_high
            p_high = mean(abs(RC_high(:, idx_left)).^2, "all");
            p_low = mean(abs(RC_low(:, idx_right)).^2, "all");
        elseif ~left_is_high && right_is_high
            p_high = mean(abs(RC_high(:, idx_right)).^2, "all");
            p_low = mean(abs(RC_low(:, idx_left)).^2, "all");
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

    RC_high = RC_high * scale_factor;
    RC_mix = RC_low;
    RC_mix(:, mode_mask) = RC_high(:, mode_mask);

    dbg.scale_factor = scale_factor;
    dbg.boundaries = boundaries;
    dbg.splice_mode = "hard";
    dbg.trans_width = trans_width;
end

function s1 = quantize_1bit_with_U(s, u)
    % 与主脚本一致：实部和虚部分别做带偏置的符号量化。
    re = ones(size(s), "like", real(s));
    im = ones(size(s), "like", real(s));
    re(real(s) + real(u) < 0) = -1;
    im(imag(s) + imag(u) < 0) = -1;
    s1 = complex(re, im);
end

function s_up = azimuth_upsample_fft(s, q)
    % 与主脚本一致：方位向 FFT 补零上采样。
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
    % high 支路 RC 会先在高采样宽度生成，再从方位多普勒域裁回原宽度。
    [~, na_up] = size(x);
    if target_width > na_up
        error("target_width cannot be larger than current width.");
    end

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
    % 与主脚本一致：先取物理有效区，再裁中心固定区域。
    roi0 = extract_roi(img_abs, meta);
    roi = crop_center(roi0, valid_size);
end

function roi = extract_roi(img, meta)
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
    assert(patch_size <= h && patch_size <= w, "crop_center: patch_size 超出图像范围。");

    r0 = floor((h - patch_size) / 2) + 1;
    c0 = floor((w - patch_size) / 2) + 1;
    patch = img(r0:r0 + patch_size - 1, c0:c0 + patch_size - 1);
end

function [psnr_val, ssim_val] = calc_metrics(pred, gt)
    pred = single(pred);
    gt = single(gt);
    psnr_val = psnr(pred, gt);
    ssim_val = ssim(pred, gt);
end

function plot_mix_ratio_curves(result)
    ratio_percent = result.mix_ratio_list * 100;

    figure(1);
    tiledlayout(2, 2, "Padding", "compact", "TileSpacing", "compact");

    nexttile;
    yyaxis left;
    plot(ratio_percent, result.psnr_curve, "-o", "LineWidth", 1.5, "MarkerSize", 4);
    ylabel("PSNR (dB)");
    yyaxis right;
    plot(ratio_percent, result.ssim_curve, "-s", "LineWidth", 1.5, "MarkerSize", 4);
    ylabel("SSIM");
    xlabel("High 混合率 (%)");
    title("混合率与成像指标");
    grid on;

    nexttile;
    plot(ratio_percent, result.boundary_curve, "-^", "LineWidth", 1.5, "MarkerSize", 4);
    hold on;
    plot(ratio_percent, result.scale_curve, "-d", "LineWidth", 1.5, "MarkerSize", 4);
    xlabel("High 混合率 (%)");
    legend("边界列位置", "能量对齐系数", "Location", "best");
    title("拼接边界与缩放系数");
    grid on;

    nexttile;
    imagesc(result.gt_img);
    axis image off;
    title("GT 图");
    colormap gray;

    nexttile;
    field_names = fieldnames(result.snapshots);
    if ~isempty(field_names)
        imagesc(result.snapshots.(field_names{min(3, numel(field_names))}));
        axis image off;
        title(strrep(field_names{min(3, numel(field_names))}, "_", " "));
    else
        axis off;
    end
end
