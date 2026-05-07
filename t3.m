clear; clc; close all;

%% 单条序列逐帧指标实验
% 目标：
% 1. 从 Sequence_Dataset_AzimuthMix_q3_rt_only\DB 或 Linear 中读取一条序列。
% 2. 自动适配 DB / Linear 两种 HDF5 变量名。
% 3. 逐帧计算 input 与 GT 的 PSNR / SSIM。
% 4. 绘制指标曲线，并把每帧 input/GT 图像显示出来。
% 5. 在每帧标题背景上标注帧类型：low / high / mixed / gt。
%
% DB 文件变量:
%   /seq_GT
%   /seq_input
%
% Linear 文件变量:
%   /seq_GT_L
%   /seq_input_L

%% ====================== 配置区 ======================

cfg.base_dir = "G:\MATLAB-G\SAR Full PSF\Sequence_Dataset_AzimuthMix_q3_rt_only";

% 可选:
%   "DB"      -> 读取 base_dir\DB\split
%   "Linear"  -> 读取 base_dir\Linear\split
%   "auto"    -> 优先找 Linear\split，找不到再找 DB\split
cfg.data_kind = "Linear";

% 根据你的生成脚本，一般是 traindata / testdata
cfg.split = "traindata";

% 默认取排序后的第一条序列；改这里可以切换别的样本
cfg.seq_index = 850;

% 根据配置自动构造 data_dir
cfg.data_dir = resolve_data_dir(cfg);

fprintf("读取目录: %s\n", cfg.data_dir);

if ~isfolder(cfg.data_dir)
    error("数据目录不存在: %s", cfg.data_dir);
end

%% ====================== 主流程 ======================

result = run_sequence_frame_metrics_experiment(cfg);

%% ====================== 最小验证 ======================

assert(isfield(result, "seq_name"), "缺少序列文件名。");
assert(isfield(result, "psnr_list"), "缺少 PSNR 列表。");
assert(isfield(result, "ssim_list"), "缺少 SSIM 列表。");
assert(isfield(result, "frame_mode_id"), "缺少 frame_mode_id。");
assert(numel(result.psnr_list) == numel(result.ssim_list), "PSNR/SSIM 长度不一致。");
assert(numel(result.psnr_list) == numel(result.frame_mode_id), "指标数量与帧类型数量不一致。");
assert(all(isfinite(result.psnr_list)), "PSNR 列表包含无效值。");
assert(all(isfinite(result.ssim_list)), "SSIM 列表包含无效值。");

%% ====================== 输出结果摘要 ======================

fprintf("\n========== Sequence Summary ==========\n");
fprintf("seq_name          = %s\n", result.seq_name);
fprintf("seq_path          = %s\n", result.seq_path);
fprintf("data_kind         = %s\n", result.data_kind);
fprintf("gt_var            = %s\n", result.var_info.gt_name);
fprintf("input_var         = %s\n", result.var_info.input_name);
fprintf("num_frames        = %d\n", result.num_frames);
fprintf("mean_psnr         = %.6f dB\n", mean(result.psnr_list));
fprintf("mean_ssim         = %.6f\n", mean(result.ssim_list));
fprintf("best_psnr_frame   = %d (%.6f dB)\n", ...
    result.best_psnr_frame, result.psnr_list(result.best_psnr_frame));
fprintf("best_ssim_frame   = %d (%.6f)\n", ...
    result.best_ssim_frame, result.ssim_list(result.best_ssim_frame));

fprintf("\n========== Type Summary ==========\n");
for i = 1:numel(result.type_summary)
    item = result.type_summary(i);
    fprintf("%-8s count=%2d mean_psnr=%.6f dB mean_ssim=%.6f\n", ...
        item.type_name, item.count, item.mean_psnr, item.mean_ssim);
end

plot_sequence_metrics(result);
show_sequence_frames(result);

%% ========================================================================
%                               函数区
% ========================================================================

function data_dir = resolve_data_dir(cfg)
    % 根据 cfg.base_dir / cfg.data_kind / cfg.split 得到最终读取目录。
    %
    % cfg.data_kind:
    %   "DB"      -> base_dir\DB\split
    %   "Linear"  -> base_dir\Linear\split
    %   "auto"    -> 优先 Linear，找不到再 DB

    data_kind = string(cfg.data_kind);

    switch data_kind
        case "DB"
            data_dir = fullfile(cfg.base_dir, "DB", cfg.split);

        case "Linear"
            data_dir = fullfile(cfg.base_dir, "Linear", cfg.split);

        case "auto"
            data_dir_linear = fullfile(cfg.base_dir, "Linear", cfg.split);
            data_dir_db     = fullfile(cfg.base_dir, "DB",     cfg.split);

            if isfolder(data_dir_linear)
                data_dir = data_dir_linear;
            elseif isfolder(data_dir_db)
                data_dir = data_dir_db;
            else
                error("auto 模式下没有找到 Linear 或 DB 目录:\n%s\n%s", ...
                    data_dir_linear, data_dir_db);
            end

        otherwise
            error("未知 cfg.data_kind: %s。只能是 DB / Linear / auto。", data_kind);
    end
end

function result = run_sequence_frame_metrics_experiment(cfg)
    % 读取单条序列文件，逐帧计算指标并整理可视化所需数据。

    files = dir(fullfile(cfg.data_dir, "*.mat"));
    if isempty(files)
        error("数据目录中没有找到 .mat 序列文件: %s", cfg.data_dir);
    end

    [~, order] = sort({files.name});
    files = files(order);

    if cfg.seq_index < 1 || cfg.seq_index > numel(files)
        error("seq_index 超出范围，合法范围是 [1, %d]。", numel(files));
    end

    seq_path = fullfile(files(cfg.seq_index).folder, files(cfg.seq_index).name);

    % 自动检测 DB / Linear 变量名
    [seq_gt, seq_input, frame_mode_id, data_kind, var_info] = read_sequence_auto(seq_path);

    num_frames = size(seq_gt, 3);

    psnr_list = zeros(1, num_frames);
    ssim_list = zeros(1, num_frames);
    frame_type_name = strings(1, num_frames);
    frame_type_color = zeros(num_frames, 3);

    for k = 1:num_frames
        gt = seq_gt(:, :, k);
        input_img = seq_input(:, :, k);

        psnr_list(k) = psnr(input_img, gt);
        ssim_list(k) = ssim(input_img, gt);

        [frame_type_name(k), frame_type_color(k, :)] = decode_frame_type(frame_mode_id(k));
    end

    [~, best_psnr_frame] = max(psnr_list);
    [~, best_ssim_frame] = max(ssim_list);

    type_summary = summarize_by_type(psnr_list, ssim_list, frame_type_name);

    result = struct();
    result.seq_name = files(cfg.seq_index).name;
    result.seq_path = seq_path;

    result.data_kind = data_kind;
    result.var_info = var_info;

    result.seq_gt = seq_gt;
    result.seq_input = seq_input;
    result.frame_mode_id = frame_mode_id;
    result.frame_type_name = frame_type_name;
    result.frame_type_color = frame_type_color;

    result.psnr_list = psnr_list;
    result.ssim_list = ssim_list;
    result.num_frames = num_frames;
    result.best_psnr_frame = best_psnr_frame;
    result.best_ssim_frame = best_ssim_frame;
    result.type_summary = type_summary;
end

function [seq_gt, seq_input, frame_mode_id, data_kind, var_info] = read_sequence_auto(seq_path)
    % 自动识别当前 HDF5 .mat 文件是 DB 版本还是 Linear 版本。
    %
    % DB 文件变量:
    %   /seq_GT
    %   /seq_input
    %
    % Linear 文件变量:
    %   /seq_GT_L
    %   /seq_input_L

    if ~isfile(seq_path)
        error("序列文件不存在: %s", seq_path);
    end

    info = h5info(seq_path);
    dataset_names = string({info.Datasets.Name});

    has_seq_GT      = any(dataset_names == "seq_GT");
    has_seq_input   = any(dataset_names == "seq_input");
    has_seq_GT_L    = any(dataset_names == "seq_GT_L");
    has_seq_input_L = any(dataset_names == "seq_input_L");
    has_frame_mode  = any(dataset_names == "frame_mode_id");

    if ~has_frame_mode
        fprintf("当前文件包含的数据集:\n");
        disp(dataset_names.');
        error("文件中缺少 /frame_mode_id: %s", seq_path);
    end

    if has_seq_GT && has_seq_input
        data_kind = "DB";
        gt_name = "/seq_GT";
        input_name = "/seq_input";

    elseif has_seq_GT_L && has_seq_input_L
        data_kind = "Linear";
        gt_name = "/seq_GT_L";
        input_name = "/seq_input_L";

    else
        fprintf("当前文件包含的数据集:\n");
        disp(dataset_names.');
        error("无法识别该文件是 DB 还是 Linear。缺少 seq_GT/seq_input 或 seq_GT_L/seq_input_L。");
    end

    seq_gt = single(h5read(seq_path, gt_name));
    seq_input = single(h5read(seq_path, input_name));
    frame_mode_id = double(h5read(seq_path, "/frame_mode_id"));

    % 自动归一化：
    % 如果是 uint8 保存的 0~255，则除以 255；
    % 如果本来就是 0~1，则不重复除。
    seq_gt = normalize_to_01_if_needed(seq_gt);
    seq_input = normalize_to_01_if_needed(seq_input);

    % 尺寸检查
    if ndims(seq_gt) ~= 3 || ndims(seq_input) ~= 3
        error("seq_gt 和 seq_input 必须是 H x W x T 三维序列。当前 GT=%s, input=%s", ...
            mat2str(size(seq_gt)), mat2str(size(seq_input)));
    end

    if ~isequal(size(seq_gt), size(seq_input))
        error("GT 和 input 尺寸不一致: GT=%s, input=%s", ...
            mat2str(size(seq_gt)), mat2str(size(seq_input)));
    end

    if numel(frame_mode_id) ~= size(seq_gt, 3)
        error("frame_mode_id 数量和序列帧数不一致: frame_mode_id=%d, frames=%d", ...
            numel(frame_mode_id), size(seq_gt, 3));
    end

    frame_mode_id = frame_mode_id(:).';

    var_info = struct();
    var_info.gt_name = gt_name;
    var_info.input_name = input_name;
    var_info.frame_mode_name = "/frame_mode_id";
    var_info.dataset_names = dataset_names;

    fprintf("\n========== Read Sequence ==========\n");
    fprintf("读取文件: %s\n", seq_path);
    fprintf("识别类型: %s\n", data_kind);
    fprintf("GT变量  : %s\n", gt_name);
    fprintf("Input变量: %s\n", input_name);
    fprintf("序列尺寸: %s\n", mat2str(size(seq_gt)));
end

function img = normalize_to_01_if_needed(img)
    % 如果数据是 0~255，转成 0~1。
    % 如果本来已经是 0~1，则保持不变。
    %
    % 注意:
    % 你的 seqdatacut_azimuth_25.m 里最终保存的是 uint8，
    % 所以正常情况下这里会除以 255。

    max_val = max(img(:));
    min_val = min(img(:));

    if max_val > 1.5
        img = img / 255;
    end

    % 防止极少数异常数值影响 psnr / ssim
    img = min(max(img, 0), 1);

    if min_val < 0 || max_val > 255
        warning("图像数值范围异常: min=%.6f, max=%.6f。已裁剪到 [0,1]。", ...
            min_val, max_val);
    end
end

function [type_name, color_rgb] = decode_frame_type(frame_mode_id)
    % frame_mode_id 与 seqdatacut_azimuth_25.m 中 encode_frame_mode 保持一致。
    %
    % 1 -> low
    % 2 -> high
    % 3 -> mixed
    % 4 -> gt

    switch uint8(frame_mode_id)
        case 1
            type_name = "low";
            color_rgb = [0.74, 0.86, 1.00];

        case 2
            type_name = "high";
            color_rgb = [1.00, 0.84, 0.62];

        case 3
            type_name = "mixed";
            color_rgb = [0.82, 0.94, 0.78];

        case 4
            type_name = "gt";
            color_rgb = [0.92, 0.92, 0.92];

        otherwise
            type_name = "unknown";
            color_rgb = [0.88, 0.88, 0.88];
    end
end

function type_summary = summarize_by_type(psnr_list, ssim_list, frame_type_name)
    % 按 low / high / mixed / gt 汇总平均指标，便于快速比较不同帧类型。

    type_order = ["low", "high", "mixed", "gt", "unknown"];
    type_summary = struct("type_name", {}, "count", {}, "mean_psnr", {}, "mean_ssim", {});

    idx_out = 0;

    for i = 1:numel(type_order)
        mask = frame_type_name == type_order(i);

        if ~any(mask)
            continue;
        end

        idx_out = idx_out + 1;
        type_summary(idx_out).type_name = type_order(i); %#ok<AGROW>
        type_summary(idx_out).count = nnz(mask); %#ok<AGROW>
        type_summary(idx_out).mean_psnr = mean(psnr_list(mask)); %#ok<AGROW>
        type_summary(idx_out).mean_ssim = mean(ssim_list(mask)); %#ok<AGROW>
    end
end

function plot_sequence_metrics(result)
    % 画逐帧 PSNR / SSIM 曲线，并用背景色区分帧类型。

    frame_idx = 1:result.num_frames;

    figure(1);
    tiledlayout(2, 1, "Padding", "compact", "TileSpacing", "compact");

    nexttile;
    hold on;

    for k = 1:result.num_frames
        add_frame_background(frame_idx(k), result.frame_type_color(k, :));
    end

    plot(frame_idx, result.psnr_list, "-o", ...
        "LineWidth", 1.5, ...
        "MarkerSize", 5, ...
        "Color", [0.15, 0.35, 0.80]);

    ylabel("PSNR (dB)");
    xlabel("Frame Index");
    title(sprintf("Per-frame PSNR | %s | %s", result.seq_name, result.data_kind), ...
        "Interpreter", "none");
    grid on;
    xlim([1, result.num_frames]);

    nexttile;
    hold on;

    for k = 1:result.num_frames
        add_frame_background(frame_idx(k), result.frame_type_color(k, :));
    end

    plot(frame_idx, result.ssim_list, "-o", ...
        "LineWidth", 1.5, ...
        "MarkerSize", 5, ...
        "Color", [0.10, 0.55, 0.25]);

    ylabel("SSIM");
    xlabel("Frame Index");
    title("Per-frame SSIM");
    grid on;
    xlim([1, result.num_frames]);
end

function add_frame_background(frame_idx, color_rgb)
    % 兼容新旧 MATLAB：
    % 新版本可以用 xregion；
    % 老版本如果没有 xregion，则用 patch 代替。

    yl = ylim;

    if exist("xregion", "file") == 2 || exist("xregion", "builtin") == 5
        xregion(frame_idx - 0.5, frame_idx + 0.5, ...
            "FaceColor", color_rgb, ...
            "FaceAlpha", 0.18);
    else
        patch( ...
            [frame_idx - 0.5, frame_idx + 0.5, frame_idx + 0.5, frame_idx - 0.5], ...
            [yl(1), yl(1), yl(2), yl(2)], ...
            color_rgb, ...
            "FaceAlpha", 0.18, ...
            "EdgeColor", "none");
    end
end

function show_sequence_frames(result)
    % 每帧显示 input 和 GT 的并排图像，标题背景标记帧类型并附上指标。

    figure(2);

    % 原脚本默认 25 帧，所以 5x5。
    % 如果帧数不是 25，也自动算一个接近方形的布局。
    n = result.num_frames;
    n_col = ceil(sqrt(n));
    n_row = ceil(n / n_col);

    tiledlayout(n_row, n_col, "Padding", "compact", "TileSpacing", "compact");

    for k = 1:result.num_frames
        nexttile;

        input_img = result.seq_input(:, :, k);
        gt_img = result.seq_gt(:, :, k);

        pair_img = [input_img, gt_img];

        imagesc(pair_img);
        axis image off;
        colormap gray;
        clim([0, 1]);

        title_str = sprintf("#%02d | %s | P %.2f | S %.3f", ...
            k, result.frame_type_name(k), result.psnr_list(k), result.ssim_list(k));

        t = title(title_str, ...
            "FontSize", 8, ...
            "Interpreter", "none");

        t.BackgroundColor = result.frame_type_color(k, :);
        t.Color = [0.10, 0.10, 0.10];
    end

    sgtitle(sprintf("Input | GT per frame : %s | %s", result.seq_name, result.data_kind), ...
        "Interpreter", "none");
end