clear; clc; close all;

%% === 0. 全局参数配置 ===
DIR_LIST = ["SAR_Dataset_Bangkok_1", "SAR_Dataset_city1_histeq", "SAR_Dataset_city2_histeq", ...
            "SAR_Dataset_SAR_figure","SAR_Dataset_filed", "SAR_Dataset_port", "SAR_Dataset_suburb"];

% DIR_LIST = ["SAR_Dataset_filed", "SAR_Dataset_port", "SAR_Dataset_suburb"];

NUM_SAMPLES_PER_FILE = 10;           % 每条条带数据均匀抽取的窗口数量
% 加载成像参数 (假设存放在工作区根目录)
S180 = load("FS180_params.mat");
WINDOW_SIZE = S180.nan;
S60  = load("FS60_params.mat");



%% === 1. 遍历工作区下的所有子文件夹 (场景) ===

for ROOT_DIR = DIR_LIST
    filePattern = fullfile(ROOT_DIR, 'rstart*.mat'); 
    filestructs = dir(filePattern);
    
    % dB
    V_MAX_GT = 0;
    V_MAX_180 = 0;
    V_MAX_60 = 0;
    V_MIN_GT = Inf;
    V_MIN_180 = Inf;
    V_MIN_60 = Inf;

    % Linear
    V_MAX_GT_L = 0;
    V_MAX_180_L = 0;
    V_MAX_60_L = 0;
    V_MIN_GT_L = Inf;
    V_MIN_180_L = Inf;
    V_MIN_60_L = Inf;

    length(filestructs)
    for i = 1:length(filestructs)
        filename = filestructs(i).name;
        filepath = fullfile(ROOT_DIR, filename);
        fprintf('正在进入场景文件夹: %s\n', filepath);
        
    
        % 初始化用于收集当前场景下所有像素 dB 值的巨大数组
        scene_db_GT  = [];
        scene_db_180 = [];
        scene_db_60  = [];

        % 初始化用于收集当前场景下所有像素值的巨大数组
        scene_GT  = [];
        scene_180 = [];
        scene_60  = [];
            
        % 动态加载数据 (不论变量名是 channel_1 还是其他)
        tempData = load(filepath);
        varNames = fieldnames(tempData);
        raw_data = tempData.(varNames{1}); 
        
        L = size(raw_data, 2); % 获取条带总长度
        
        % 核心算法：无论数据多长，使用 linspace 自动生成 10 个均匀分布的起点索引
        sample_starts = round(linspace(1, L - WINDOW_SIZE + 1, NUM_SAMPLES_PER_FILE));
        
        %% === 3. 对抽出的 10 个窗口进行 RD 成像与 dB 转换 ===
        for k = 1:length(sample_starts)
            start_idx = sample_starts(k);
            
            % 提取当前 1200 长度的原始信号
            signal_180 = raw_data(:, start_idx : start_idx + WINDOW_SIZE - 1);
            
            % 模拟 1-bit 加噪链路
            signal_180_noisy = gaussian(signal_180, 1.4);
            signal_180_noisy_1bit = quantize_1bit(signal_180_noisy);
            
            % 获取 60MHz 对应的数据
            signal_60 = signal_180(1:3:end, :);
            signal_60_noisy_1bit = signal_180_noisy_1bit(1:3:end, :);
            
            % ---------- [链路 1] 60MHz 全比特 GT 成像 ----------
            RC_GT = Range_Compress(signal_60, S60.fc, S60.tnrn, S60.gama, S60.R0, S60.C, S60.Fs, S60.Tp);
            RCMC_GT = RCMC(RC_GT, S60.lambda, S60.fnrn, S60.fnan, S60.R0, S60.C, S60.v);
            Img_GT_raw = SAR_Imaging(RCMC_GT, S60.lambda, S60.Fs, S60.R0, S60.C, S60.v, S60.tnan, S60.Ta, S60.prf);
            roi_GT = extract_roi(Img_GT_raw, S60);
    
            % roi_GT_show = normalize_image(roi_GT);
            % subplot(131);
            % imagesc(roi_GT_show);
            % colorbar;clim([0 1]);axis image;title("60Mhz-64bit");
    
            % ---------- [链路 2] 180MHz-1bit 降采样成像 ----------
            RC_180 = Range_Compress(signal_180_noisy_1bit, S180.fc, S180.tnrn, S180.gama, S180.R0, S180.C, S180.Fs, S180.Tp);
            RC_180_down = RC_180(1:3:end, :); % 距离向 3 倍降采样
            RCMC_180 = RCMC(RC_180_down, S60.lambda, S60.fnrn, S60.fnan, S60.R0, S60.C, S60.v);
            Img_180_raw = SAR_Imaging(RCMC_180, S60.lambda, S60.Fs, S60.R0, S60.C, S60.v, S60.tnan, S60.Ta, S60.prf);
            roi_180 = extract_roi(Img_180_raw, S60);
            
            % roi_180_show = normalize_image(roi_180);
            % subplot(132);
            % imagesc(roi_180_show);
            % colorbar;clim([0 1]);axis image;title("180Mhz-1bit");
    
            % ---------- [链路 3] 60MHz-1bit 成像 ----------
            RC_60 = Range_Compress(signal_60_noisy_1bit, S60.fc, S60.tnrn, S60.gama, S60.R0, S60.C, S60.Fs, S60.Tp);
            RCMC_60 = RCMC(RC_60, S60.lambda, S60.fnrn, S60.fnan, S60.R0, S60.C, S60.v);
            Img_60_raw = SAR_Imaging(RCMC_60, S60.lambda, S60.Fs, S60.R0, S60.C, S60.v, S60.tnan, S60.Ta, S60.prf);
            roi_60 = extract_roi(Img_60_raw, S60);
    
            % roi_60_show = normalize_image(roi_60);
            % subplot(133);
            % imagesc(roi_60_show);
            % colorbar;clim([0 1]);axis image;title("60Mhz-1bit");
    
            % ---------- 将复数转换为 dB 并拼接收集 ----------
            % 加 1e-5 防止对数爆负无穷
            db_GT  = 20 * log10(abs(roi_GT) + 1e-5);
            db_180 = 20 * log10(abs(roi_180) + 1e-5);
            db_60  = 20 * log10(abs(roi_60) + 1e-5);
            
            L_GT = abs(roi_GT);
            L_180 = abs(roi_180);
            L_60 = abs(roi_60);

            % 将 600x600 的矩阵展平为一维列向量，拼接到场景收集器中
            scene_db_GT  = [scene_db_GT; db_GT(:)];
            scene_db_180 = [scene_db_180; db_180(:)];
            scene_db_60  = [scene_db_60; db_60(:)];

            scene_GT  = [scene_GT; L_GT(:)];
            scene_180 = [scene_180; L_180(:)];
            scene_60  = [scene_60; L_60(:)];
        end
    
        
        %% === 4. 计算当前场景的真·全局阈值并保存 ===
        if ~isempty(scene_db_GT)
            % 取 99.9% 分位数作为 V_max，
            V_MAX_GT  = max(prctile(scene_db_GT, 99.9), V_MAX_GT);
            V_MAX_180 = max(prctile(scene_db_180, 99.9), V_MAX_180);
            V_MAX_60  = max(prctile(scene_db_60, 99.9), V_MAX_60);
            % 0.1%分位数 Vmin
            V_MIN_GT  = min(prctile(scene_db_GT, 0.1), V_MIN_GT);
            V_MIN_180 = min(prctile(scene_db_180, 0.1), V_MIN_180);
            V_MIN_60  = min(prctile(scene_db_60, 0.1), V_MIN_60);

            V_MAX_GT_L  = max(prctile(scene_GT, 99.9), V_MAX_GT_L);
            V_MAX_180_L = max(prctile(scene_180, 99.9), V_MAX_180_L);
            V_MAX_60_L  = max(prctile(scene_60, 99.9), V_MAX_60_L);

            V_MIN_GT_L  = min(prctile(scene_GT, 0.1), V_MIN_GT_L);
            V_MIN_180_L = min(prctile(scene_180, 0.1), V_MIN_180_L);
            V_MIN_60_L  = min(prctile(scene_60, 0.1), V_MIN_60_L);
            
        else
            disp(['  => 场景 [', folderName, '] 数据读取失败或文件不符合要求。']);
        end
        
    end
    
    save_path = ROOT_DIR + ".mat";
    threshold_file = fullfile(ROOT_DIR, save_path);
    save(threshold_file, 'V_MAX_GT', 'V_MAX_180', 'V_MAX_60','V_MIN_GT', 'V_MIN_180', 'V_MIN_60', ...
        'V_MAX_GT_L', 'V_MAX_180_L', 'V_MAX_60_L','V_MIN_GT_L', 'V_MIN_180_L', 'V_MIN_60_L');
    
    disp(['  => 场景', filepath, '全局阈值提取成功并保存至:',save_path]);
    % disp(['     V_MAX_GT  = ', num2str(V_MAX_GT), ' dB']);
    % disp(['     V_MAX_180 = ', num2str(V_MAX_180), ' dB']);
    % disp(['     V_MAX_60  = ', num2str(V_MAX_60), ' dB']);
    % disp(['     V_MIN_GT  = ', num2str(V_MIN_GT), ' dB']);
    % disp(['     V_MIN_180 = ', num2str(V_MIN_180), ' dB']);
    % disp(['     V_MIN_60  = ', num2str(V_MIN_60), ' dB']);
end


disp('所有场景的全局阈值计算完毕！');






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