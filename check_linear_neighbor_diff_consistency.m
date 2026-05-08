clear; clc; close all;

%% =========================================================
%  作用:
%  从 Sequence_Dataset_AzimuthMix_q3_rt_only/Linear 中随机抽取一条序列，
%  检查相邻两帧的重叠区间是否近似一致。
%
%  说明:
%  - Linear 数据保存的是 /seq_input_L
%  - 相邻两帧的重叠区域为:
%      前一帧的后 (512 - 128) = 384 列
%      后一帧的前 (512 - 128) = 384 列
%  - 这里比较的是这两个重叠块之间的差异是否稳定
%  - 适合快速验证 seqdatacut_azimuth_25.m 生成的序列是否符合预期
%% =========================================================

%% ==================== 配置 ====================
cfg.base_dir = "G:\MATLAB-G\SAR Full PSF\Sequence_Dataset_AzimuthMix_q3_rt_only";
cfg.split    = "all";      % "all" / "traindata" / "testdata"
cfg.seq_index = [2115];        % 留空表示随机抽取；也可手动填第几个文件
cfg.show_figure = true;    % 是否显示统计图
cfg.tol_rel = 0.05;        % 相对容差，越小越严格
cfg.step = 128;            % 生成脚本里的滑动步长

rng("shuffle");

%% ==================== 选文件 ====================
data_dir = fullfile(cfg.base_dir, "Linear");
seq_files = collect_sequence_files(data_dir, cfg.split);

if isempty(seq_files)
    error("未在以下目录找到 .mat 序列文件: %s", data_dir);
end

if isempty(cfg.seq_index)
    seq_index = randi(numel(seq_files));
else
    seq_index = cfg.seq_index;
    if seq_index < 1 || seq_index > numel(seq_files)
        error("seq_index 超出范围 [1, %d]。", numel(seq_files));
    end
end

seq_path = fullfile(seq_files(seq_index).folder, seq_files(seq_index).name);

%% ==================== 读取序列 ====================
[seq_input, frame_mode_id, var_info] = read_linear_sequence(seq_path);

num_frames = size(seq_input, 3);
if num_frames < 2
    error("序列帧数不足 2，无法比较相邻帧。");
end

frame_h = size(seq_input, 1);
frame_w = size(seq_input, 2);
if frame_w <= cfg.step
    error("帧宽必须大于步长，当前 frame_w=%d, step=%d。", frame_w, cfg.step);
end

overlap_w = frame_w - cfg.step;
tail_idx = (frame_w - overlap_w + 1) : frame_w;
head_idx = 1 : overlap_w;

%% ==================== 相邻差异统计 ====================
pair_mean_abs = zeros(1, num_frames - 1);
pair_rms      = zeros(1, num_frames - 1);
pair_fro      = zeros(1, num_frames - 1);
pair_max_abs  = zeros(1, num_frames - 1);
pair_corr     = zeros(1, num_frames - 1);
pair_mse      = zeros(1, num_frames - 1);

for k = 1:num_frames - 1
    a = double(seq_input(:, tail_idx, k));
    b = double(seq_input(:, head_idx, k + 1));
    d = b - a;

    pair_mean_abs(k) = mean(abs(d), "all");
    pair_rms(k)      = sqrt(mean(d.^2, "all"));
    pair_fro(k)      = norm(d, "fro");
    pair_max_abs(k)  = max(abs(d), [], "all");
    pair_corr(k)     = corr2(a, b);
    pair_mse(k)      = mean(d.^2, "all");
end

ref_metric = pair_mean_abs;
metric_mean = mean(ref_metric);
metric_std  = std(ref_metric);
metric_rel_dev = abs(ref_metric - metric_mean) ./ max(metric_mean, eps);

is_consistent = all(metric_rel_dev <= cfg.tol_rel);

%% ==================== 输出结果 ====================
fprintf("\n========== Sequence ==========\n");
fprintf("file        : %s\n", seq_files(seq_index).name);
fprintf("path        : %s\n", seq_path);
fprintf("var_name    : %s\n", var_info.input_name);
fprintf("frames      : %d\n", num_frames);
fprintf("frame_size  : %d x %d\n", frame_h, frame_w);
fprintf("overlap     : %d columns\n", overlap_w);
fprintf("compare     : prev(:, %d:%d) vs next(:, 1:%d)\n", tail_idx(1), tail_idx(end), overlap_w);

fprintf("\n========== Neighbor Diff ==========\n");
fprintf("metric      : mean(abs(overlap_next-overlap_prev))\n");
fprintf("mean        : %.6f\n", metric_mean);
fprintf("std         : %.6f\n", metric_std);
fprintf("rel_tol     : %.2f%%\n", cfg.tol_rel * 100);
fprintf("consistent  : %s\n", string(is_consistent));

fprintf("\n%-6s %-10s %-10s %-10s %-10s %-10s %-10s\n", ...
    "Pair", "MeanAbs", "RMS", "MSE", "Fro", "MaxAbs", "Corr");
for k = 1:num_frames - 1
    fprintf("%-6d %-10.6f %-10.6f %-10.6f %-10.6f %-10.6f %-10.6f\n", ...
        k, pair_mean_abs(k), pair_rms(k), pair_mse(k), pair_fro(k), pair_max_abs(k), pair_corr(k));
end

[~, worst_idx] = max(metric_rel_dev);
fprintf("\nworst_pair  : %d -> %d\n", worst_idx, worst_idx + 1);
fprintf("worst_dev   : %.6f (%.2f%%)\n", metric_rel_dev(worst_idx), metric_rel_dev(worst_idx) * 100);

if ~isempty(frame_mode_id)
    fprintf("\n========== Frame Modes ==========\n");
    for k = 1:num_frames
        fprintf("frame %02d : %s (%d)\n", k, decode_frame_mode(frame_mode_id(k)), frame_mode_id(k));
    end
end

%% ==================== 可视化 ====================
if cfg.show_figure
    figure("Color", "w", "Name", "Neighbor Difference Consistency");
    tiledlayout(2, 1, "Padding", "compact", "TileSpacing", "compact");

    nexttile;
    plot(1:num_frames - 1, pair_mean_abs, "-o", "LineWidth", 1.5, "MarkerSize", 4);
    grid on;
    xlabel("Pair Index");
    ylabel("Mean Abs Diff");
    title("Adjacent Frame Difference Magnitude");

    nexttile;
    plot(1:num_frames - 1, metric_rel_dev * 100, "-o", "LineWidth", 1.5, "MarkerSize", 4);
    yline(cfg.tol_rel * 100, "--r", "Tolerance");
    grid on;
    xlabel("Pair Index");
    ylabel("Relative Deviation (%)");
    title("Deviation From Mean Diff");

    figure("Color", "w", "Name", "Overlap Preview");
    tiledlayout(1, 3, "Padding", "compact", "TileSpacing", "compact");
    a0 = double(seq_input(:, tail_idx, 1));
    b0 = double(seq_input(:, head_idx, 2));
    nexttile; imagesc(a0); axis image off; colormap gray; title("Frame 1 tail");
    nexttile; imagesc(b0); axis image off; colormap gray; title("Frame 2 head");
    nexttile; imagesc(abs(b0 - a0)); axis image off; colormap gray; title("Abs diff");
end

%% ==================== 局部函数 ====================
function seq_files = collect_sequence_files(data_dir, split_name)
    seq_files = struct('name', {}, 'folder', {}, 'date', {}, 'bytes', {}, 'isdir', {}, 'datenum', {});

    split_name = string(split_name);
    if split_name == "all"
        split_dirs = ["traindata", "testdata"];
    else
        split_dirs = split_name;
    end

    for i = 1:numel(split_dirs)
        d = fullfile(data_dir, split_dirs(i));
        if ~isfolder(d)
            continue;
        end
        seq_files = [seq_files; dir(fullfile(d, "*.mat"))]; %#ok<AGROW>
    end

    if ~isempty(seq_files)
        [~, order] = sort({seq_files.name});
        seq_files = seq_files(order);
    end
end

function [seq_input, frame_mode_id, var_info] = read_linear_sequence(seq_path)
    if ~isfile(seq_path)
        error("文件不存在: %s", seq_path);
    end

    info = h5info(seq_path);
    dataset_names = string({info.Datasets.Name});

    if any(dataset_names == "seq_input_L")
        input_name = "/seq_input_L";
    elseif any(dataset_names == "seq_input")
        input_name = "/seq_input";
    else
        error("未找到 /seq_input_L 或 /seq_input: %s", seq_path);
    end

    if any(dataset_names == "frame_mode_id")
        mode_name = "/frame_mode_id";
    else
        mode_name = "";
    end

    seq_input = double(h5read(seq_path, input_name));
    seq_input = squeeze(seq_input);

    if ~isempty(mode_name)
        frame_mode_id = double(h5read(seq_path, mode_name));
        frame_mode_id = frame_mode_id(:).';
    else
        frame_mode_id = [];
    end

    if ndims(seq_input) ~= 3
        error("读取结果不是三维序列，size = %s", mat2str(size(seq_input)));
    end

    var_info = struct();
    var_info.input_name = input_name;
    var_info.mode_name = mode_name;
end

function name = decode_frame_mode(mode_id)
    switch uint8(mode_id)
        case 1
            name = "low";
        case 2
            name = "high";
        case 3
            name = "mixed";
        case 4
            name = "gt";
        otherwise
            name = "unknown";
    end
end
