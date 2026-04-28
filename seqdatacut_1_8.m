clear; clc; close all;

%% 距离向上采样生成序列数据

DIR_LIST =["SAR_Dataset_Bangkok_1", "SAR_Dataset_city1_histeq", "SAR_Dataset_city2_histeq", ...
            "SAR_Dataset_SAR_figure", "SAR_Dataset_filed", "SAR_Dataset_port", "SAR_Dataset_suburb"];

%% ==================== 配置参数 ====================
N_SEQ      = 16;    % 序列总帧数（固定）
N_SIDE     = 4;     % 每侧纯180MHz帧数（可调）
N_STEP     = N_SIDE;% 序列间的不重复帧（产生序列间重叠）
STEP       = 128;   % 帧间方位步长
PATCH_SIZE = 512;

dict = dictionary(4, "1-1", 3, "1-2", 2, "1-3", 1, "1-6");

rng(42);

assert(N_SIDE >= 1 && N_SIDE <= floor((N_SEQ - 2) / 2), ...
    'N_SIDE 需满足 1 <= N_SIDE <= %d', floor((N_SEQ - 2) / 2));

%% ==================== 推导参数 ====================
S180 = load("FS180_params.mat");
S60  = load("FS60_params.mat");

SEQ_STEP   = N_STEP * STEP;  % 控制序列滑动步长 (会产生重叠)
K_boundary = round(S60.nrn * 2 * N_SIDE / N_SEQ);  % 交界帧180MHz占用行数

% 帧类型向量（1×N_SEQ）：0=60MHz，1=180MHz，0.5=交界
frame_type = zeros(1, N_SEQ, 'single');
frame_type(1           : N_SIDE)          = 1;    % 左侧纯180MHz
frame_type(N_SIDE + 1)                   = 0.5;  % 左交界帧
frame_type(N_SIDE + 2  : N_SEQ-N_SIDE-1) = 0;    % 中间纯60MHz
frame_type(N_SEQ - N_SIDE)               = 0.5;  % 右交界帧
frame_type(N_SEQ-N_SIDE+1 : N_SEQ)       = 1;    % 右侧纯180MHz

r_s = 44;  % patch 距离向起始行
a_s = 1;   % patch 方位向起始列

fprintf('K_boundary=%d 列 (共 %d 列：%.1f%% 来自180MHz)\n', K_boundary, S60.nrn, K_boundary/S60.nrn*100);
fprintf('帧类型分布: ');
disp(frame_type);

% 全局计数器 (贯穿所有底图)
global_train_idx = 1;
global_test_idx  = 1;

noisy_factors = [1, 1.4, 1.8]; % 噪声强度 
for noisy_factor  = noisy_factors
    BASE_DIR   = sprintf("Sequence_Dataset_mixrate_%s_%.1f", dict(N_SIDE), noisy_factor);
    if ~exist(BASE_DIR, 'dir'), mkdir(BASE_DIR); end
    disp(BASE_DIR);
    
    % 直接建立训练集和测试集的终极存放目录
    TRAIN_DB_DIR = fullfile(BASE_DIR, 'DB', 'traindata');
    TEST_DB_DIR  = fullfile(BASE_DIR, 'DB', 'testdata');
    TRAIN_L_DIR  = fullfile(BASE_DIR, 'Linear', 'traindata');
    TEST_L_DIR   = fullfile(BASE_DIR, 'Linear', 'testdata');
    
    if ~exist(TRAIN_DB_DIR, 'dir'), mkdir(TRAIN_DB_DIR); end
    if ~exist(TEST_DB_DIR, 'dir'),  mkdir(TEST_DB_DIR);  end
    if ~exist(TRAIN_L_DIR, 'dir'),  mkdir(TRAIN_L_DIR);  end
    if ~exist(TEST_L_DIR, 'dir'),   mkdir(TEST_L_DIR);   end
    
    %% ==================== 主循环 ====================
    for d = 1:length(DIR_LIST)
        tic;
        ROOT_DIR = DIR_LIST(d);
        
        % 提取纯净的底图名称 (例如 'Bangkok_1')
        core_name = strrep(ROOT_DIR, 'SAR_Dataset_', '');
        
        % 读取并排序原始文件，确保每次运行顺序一致
        filePattern = fullfile(ROOT_DIR, 'rstart*.mat');
        filestructs = dir(filePattern);
        [~, sort_idx] = sort({filestructs.name});
        filestructs = filestructs(sort_idx);
        
        num_files = length(filestructs);
        if num_files < 2
            warning('底图 [%s] 下文件不足2个，无法划分，跳过！', ROOT_DIR);
            continue;
        end
        
        % ==========================================================
        % 🌟 核心修改 1：10% 四舍五入，严密划分测试集
        % ==========================================================
        num_test = round(num_files * 0.10);
        % 兜底保护：如果文件太少，四舍五入变成0了，强行保留最后1条作为测试
        if num_test == 0 && num_files >= 2
            num_test = 1;
        end
        
        train_files = filestructs(1 : end - num_test);
        test_files  = filestructs(end - num_test + 1 : end);
        % ==========================================================
        
        % 加载该底图专属的 VMAX / VMIN 物理极值参数
        THpath = fullfile(ROOT_DIR, ROOT_DIR + ".mat");
        load(THpath); 
    
        fprintf('\n[%s] 共 %d 条轨迹 | 训练集: %d 条 (%.1f%%) | 测试集: %d 条\n', ...
            ROOT_DIR, num_files, length(train_files), (length(train_files)/num_files)*100, length(test_files));
    
        % 定义一个包含训练和测试两组数据的 Cell 数组，方便用循环处理
        split_sets = {train_files, test_files};
        split_names = {'Train', 'Test'};
        
        for split_id = 1:2
            current_files = split_sets{split_id};
            current_mode = split_names{split_id};
            
            for i = 1:length(current_files)
                filepath = fullfile(ROOT_DIR, current_files(i).name);
                fprintf('  正在处理 [%s]: %s\n', current_mode, current_files(i).name);
    
                tempData  = load(filepath);
                varNames  = fieldnames(tempData);
                channel_1 = tempData.(varNames{1});   %[3600 x width]
                
                % 全局加噪与量化 (大幅提升速度，避免在小切片里重复算)
                channel_1_noisy = gaussian(channel_1, noisy_factor);
                channel_1_1bit = quantize_1bit(channel_1_noisy);
                [~, width] = size(channel_1);
    
                max_start = width - (N_SEQ - 1) * STEP - S180.nan + 1;
                if max_start < 1
                    continue;
                end
    
                seq_starts = 1 : SEQ_STEP : max_start;
                if seq_starts(end) < max_start
                    seq_starts(end+1) = max_start;
                end
    
                for seq_start = seq_starts
    
                    % ==========================================================
                    % 🌟 核心修改 2：强转 'single' (32位单精度)，G盘容量瞬间节省 50%！
                    % ==========================================================
                    seq_GT      = zeros(PATCH_SIZE, PATCH_SIZE, N_SEQ, 'single');
                    seq_GT_L    = zeros(PATCH_SIZE, PATCH_SIZE, N_SEQ, 'single');
                    seq_input   = zeros(PATCH_SIZE, PATCH_SIZE, N_SEQ, 'single');
                    seq_input_L = zeros(PATCH_SIZE, PATCH_SIZE, N_SEQ, 'single');
    
                    for k = 0 : N_SEQ - 1
                        col_s = seq_start + k * STEP;
    
                        %% 提取原始信号
                        signal_180            = channel_1(:, col_s : col_s + S180.nan - 1);  
                        signal_180_noisy_1bit = channel_1_1bit(:, col_s : col_s + S180.nan - 1);
                        signal_60             = signal_180(1:3:end, :);                       
                        signal_60_noisy_1bit  = signal_180_noisy_1bit(1:3:end, :);            
    
                        %% --- GT 链：60MHz 64-bit ---
                        RC  = Range_Compress(signal_60, S60.fc, S60.tnrn, S60.gama, S60.R0, S60.C, S60.Fs, S60.Tp);
                        RC  = RCMC(RC, S60.lambda, S60.fnrn, S60.fnan, S60.R0, S60.C, S60.v);
                        img = SAR_Imaging(RC, S60.lambda, S60.Fs, S60.R0, S60.C, S60.v, S60.tnan, S60.Ta, S60.prf);
                        roi  = extract_roi(img, S60);
                        
                        % 使用 single() 强制转换，保证存入张量的是 32位数据
                        norm   = single(sar_normalize_modality(roi, V_MAX_GT, V_MIN_GT));
                        norm_L = single(minmaxnormalize_image(roi, V_MAX_GT_L, V_MIN_GT_L));
                        seq_GT(:,:,k+1)   = norm(r_s : r_s+PATCH_SIZE-1, a_s : a_s+PATCH_SIZE-1);
                        seq_GT_L(:,:,k+1) = norm_L(r_s : r_s+PATCH_SIZE-1, a_s : a_s+PATCH_SIZE-1);
    
                        %% --- Input 链 ---
                        ftype = frame_type(k + 1);
    
                        if ftype == 1
                            %% 纯 180MHz 1-bit
                            RC = Range_Compress(signal_180_noisy_1bit, S180.fc, S180.tnrn, S180.gama, S180.R0, S180.C, S180.Fs, S180.Tp);
                            RC = RC(1:3:end, :);  
                            RC = RCMC(RC, S60.lambda, S60.fnrn, S60.fnan, S60.R0, S60.C, S60.v);
                            img  = SAR_Imaging(RC, S60.lambda, S60.Fs, S60.R0, S60.C, S60.v, S60.tnan, S60.Ta, S60.prf);
                            roi  = extract_roi(img, S60);
                            norm   = single(sar_normalize_modality(roi, V_MAX_180, V_MIN_180));
                            norm_L = single(minmaxnormalize_image(roi, V_MAX_180_L, V_MIN_180_L));
                            
                        elseif ftype == 0
                            %% 纯 60MHz 1-bit
                            RC = Range_Compress(signal_60_noisy_1bit, S60.fc, S60.tnrn, S60.gama, S60.R0, S60.C, S60.Fs, S60.Tp);
                            RC = RCMC(RC, S60.lambda, S60.fnrn, S60.fnan, S60.R0, S60.C, S60.v);
                            img  = SAR_Imaging(RC, S60.lambda, S60.Fs, S60.R0, S60.C, S60.v, S60.tnan, S60.Ta, S60.prf);
                            roi  = extract_roi(img, S60);
                            norm   = single(sar_normalize_modality(roi, V_MAX_60, V_MIN_60));
                            norm_L = single(minmaxnormalize_image(roi, V_MAX_60_L, V_MIN_60_L));
                            
                        else
                            %% 交界帧：距离向/方位向拼接
                            RC_180 = Range_Compress(signal_180_noisy_1bit, S180.fc, S180.tnrn, S180.gama, S180.R0, S180.C, S180.Fs, S180.Tp);
                            RC_180 = RC_180(1:3:end, :);                                      
                            RC_60  = Range_Compress(signal_60_noisy_1bit, S60.fc, S60.tnrn, S60.gama, S60.R0, S60.C, S60.Fs, S60.Tp);           
                            
                            % 能量对齐
                            buffer = 50; 
                            idx_180_edge = max(1, K_boundary - buffer) : K_boundary;
                            idx_60_edge  = (K_boundary + 1) : min(size(RC_60, 2), K_boundary + buffer);
                            power_180_edge = mean(abs(RC_180(:, idx_180_edge)).^2, 'all');
                            power_60_edge  = mean(abs(RC_60(:, idx_60_edge)).^2, 'all');
                            scale_factor = sqrt(power_60_edge / power_180_edge);
                            RC_180 = RC_180 * scale_factor;
    
                            RC =[RC_180(:, 1:K_boundary), RC_60(:, K_boundary+1:end)];                                
                            RC = RCMC(RC, S60.lambda, S60.fnrn, S60.fnan, S60.R0, S60.C, S60.v);
                            img  = SAR_Imaging(RC, S60.lambda, S60.Fs, S60.R0, S60.C, S60.v, S60.tnan, S60.Ta, S60.prf);
                            roi  = extract_roi(img, S60);
                            norm   = single(sar_normalize_modality(roi, V_MAX_60,   V_MIN_60));
                            norm_L = single(minmaxnormalize_image(roi,  V_MAX_60_L, V_MIN_60_L));
                        end
    
                        seq_input(:,:,k+1)   = norm(r_s : r_s+PATCH_SIZE-1, a_s : a_s+PATCH_SIZE-1);
                        seq_input_L(:,:,k+1) = norm_L(r_s : r_s+PATCH_SIZE-1, a_s : a_s+PATCH_SIZE-1);
                    end
                    
                    % 【核心保存逻辑】：决定保存路径和名字
                    if split_id == 1 % Train
                        save_name_db = sprintf('%s_DB_seq_%06d.mat', core_name, global_train_idx);
                        save_path_db = fullfile(TRAIN_DB_DIR, save_name_db);
                        save_name_l = sprintf('%s_L_seq_%06d.mat', core_name, global_train_idx);
                        save_path_l = fullfile(TRAIN_L_DIR, save_name_l);
                    else % Test
                        save_name_db = sprintf('%s_DB_seq_%06d.mat', core_name, global_test_idx);
                        save_path_db = fullfile(TEST_DB_DIR, save_name_db);
                        save_name_l = sprintf('%s_L_seq_%06d.mat', core_name, global_test_idx);
                        save_path_l = fullfile(TEST_L_DIR, save_name_l);
                    end
                    
                    % ==========================================================
                    % 🌟 核心修改 3：带有防崩溃重试机制的安全落盘 (保护进度)
                    % ==========================================================
                    success_db = false;
                    success_l  = false;
                    max_retries = 3;
                    
                    % 转uint8保存
                    seq_GT      = uint8(seq_GT * 255);
                    seq_GT_L    = uint8(seq_GT_L * 255);
                    seq_input   = uint8(seq_input * 255);
                    seq_input_L = uint8(seq_input_L * 255);
    
                    % 定义 HDF5 分块大小 (极大提升压缩率与 Python 读取速度)
                    chunk_sz = [128, 128, N_SEQ];
                    
                    for retry_idx = 1:max_retries
                        try
                            % ================= 保存 DB 域 =================
                            if ~success_db
                                % 覆盖写入前必须先删旧文件，否则 h5create 会报错
                                if exist(save_path_db, 'file'), delete(save_path_db); end
                                
                                % 建立内部结构，开启 Deflate 5 级压缩
                                h5create(save_path_db, '/seq_GT', size(seq_GT), 'Datatype', 'uint8', 'ChunkSize', chunk_sz, 'Deflate', 5);
                                h5create(save_path_db, '/seq_input', size(seq_input), 'Datatype', 'uint8', 'ChunkSize', chunk_sz, 'Deflate', 5);
                                h5create(save_path_db, '/frame_type', size(frame_type), 'Datatype', 'single');
                                
                                % 真正写入数据
                                h5write(save_path_db, '/seq_GT', seq_GT);
                                h5write(save_path_db, '/seq_input', seq_input);
                                h5write(save_path_db, '/frame_type', frame_type);
                                
                                success_db = true;
                            end
                             % =============== 保存 Linear 域 ===============
                            if ~success_l
                                if exist(save_path_l, 'file'), delete(save_path_l); end
                                
                                h5create(save_path_l, '/seq_GT_L', size(seq_GT_L), 'Datatype', 'uint8', 'ChunkSize', chunk_sz, 'Deflate', 5);
                                h5create(save_path_l, '/seq_input_L', size(seq_input_L), 'Datatype', 'uint8', 'ChunkSize', chunk_sz, 'Deflate', 5);
                                h5create(save_path_l, '/frame_type', size(frame_type), 'Datatype', 'single');
                                
                                h5write(save_path_l, '/seq_GT_L', seq_GT_L);
                                h5write(save_path_l, '/seq_input_L', seq_input_L);
                                h5write(save_path_l, '/frame_type', frame_type);
                                
                                success_l = true;
                            end
                            break; % 如果都成功，跳出重试
                        catch ME
                            fprintf('  ⚠️ 写入失败 (第 %d 次重试). 暂停 2 秒...\n', retry_idx);
                            pause(2); 
                        end
                    end
    
                    if ~success_db || ~success_l
                        warning('❌ 写入彻底失败，跳过该块以防主程序崩溃: %s', save_name_db);
                    else
                        % 写入成功再自增索引
                        if split_id == 1
                            global_train_idx = global_train_idx + 1;
                        else
                            global_test_idx = global_test_idx + 1;
                        end
                    end
    
                end
            end
        end
        t = toc;
        fprintf("✅ [%s] 处理完毕！该图耗时: %.2fs\n", ROOT_DIR, t);
    end

end

fprintf('\n🎉 完美收工！\n');
fprintf('  -> 生成训练序列: %d 个 (已存入 %s)\n', global_train_idx - 1, TRAIN_DB_DIR);
fprintf('  -> 生成测试序列: %d 个 (已存入 %s)\n', global_test_idx - 1, TEST_DB_DIR);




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