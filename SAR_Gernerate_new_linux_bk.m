%% 服务器运行最终版本
clc;clear;close all;

parallel.gpu.enableCUDAForwardCompatibility(true);
gpu_dev = gpuDevice(1);
reset(gpu_dev); % 清空显存

%% 雷达参数 %%
C=3e8;        % Light speed
Tp=10e-6;   % Pulse length
lambda=0.03125;  % Wavelength
Da=1;      % 天线方位向孔径
atheta=lambda/Da;% 波束宽度
fc=C/lambda;
v=100;   
prf=240;
Fs=180e6;   % Complex sample rate 距离向采样频率
B=45e6;    % Processed bandwith  B=gama*Tp; 
gama=B/Tp;   % Chirp rate  gama距离向调频率
R0=4000;   %斜距
d=2*2*v/prf;
%% 生成原始回波 通道1 %%
squint_angle=0;  %% 正侧式
Ta=R0*atheta/v; % 合成孔径时间 即照射时间
Bd=2*v/Da;                  %233.4564    多普勒带宽                
deltaX=v/prf;  % 方位向分辨率                                               
deltaR=C/Fs/2; % 距离向分辨率     采样点即图像分辨率  
A_num=fix(R0*atheta/deltaX/2)*4;      %% 一个方位向波束内的点数 
R_total=fix(Tp*Fs);                 %% 场景距离向散射点数
nrn=2*fix(Tp*Fs);
nan=2*fix(A_num);     

% 图片处理
img_name = "./TIF/Bangkok_1"; % 请确保图片存在
img_path = img_name + ".tif";
info = imfinfo(img_path);
width = fix(info.Width/300)*300;        %% 飞行总点数
height = fix(info.Height/300)*300;
PSF_whole=imread(img_path);
if length(size(PSF_whole))==3
    PSF_whole = rgb2gray(PSF_whole); 
end
PSF_whole = im2double(PSF_whole).* exp(1i * 2 * pi * randn(size(PSF_whole)));
PSF_whole = padarray(PSF_whole, [0, nan], 0, 'both');
fprintf('仿真源图片：%s, 宽度: %d, 高度: %d\n',img_name, width, height);

Tnrn=1/Fs;         % 距离向两点之间的时间间隔            
Tstart=2*R0/C-nrn/2/Fs;   % 距离向采样开始时间 
Tend=2*R0/C+(nrn/2-1)/Fs; % 距离向采样结束时间
tnrn=(Tstart:Tnrn:Tend)'; % 距离向的时间向量
tnan=(-nan/2:nan/2-1)/prf;% 方位向的时间向量——以一个波束范围的相对量
Tnan=1/prf;    % 方位向的时间间隔 PRT
fnrn=(-nrn/2:nrn/2-1).'*Fs/nrn;
fnan=(-nan/2:nan/2-1).'*prf/nan;
X=(-(width+A_num/2)/2:(width+A_num/2)/2-1)/prf*v;      % 天线方位向的运动位移
X = zeros(size(X));
R_scal=(-nrn/2:nrn/2-1)*deltaR;
A_scal=(-nan/2:nan/2-1)*deltaX;

%% === GPU 加速初始化准备 === %%
jj_idx = nrn/4 : nrn/2+nrn/4;
R_vec = R_scal(jj_idx) + R0;  % 这是一个 1 x num_jj 的行向量

% 1. 将所有常量转换为 single (单精度)，这是 4090 发挥 82TFLOPS 极限算力的核心！
gpu_C      = gpuArray(single(C));
gpu_Tp     = gpuArray(single(Tp));
gpu_fc     = gpuArray(single(fc));
gpu_gama   = gpuArray(single(gama));
gpu_R0     = gpuArray(single(R0));
gpu_atheta = gpuArray(single(atheta));

gpu_tnrn   = gpuArray(single(tnrn));
gpu_R_vec  = gpuArray(single(R_vec));
gpu_A_scal = gpuArray(single(A_scal(1:nan)));
gpu_X      = gpuArray(single(X));

% 图像数据转为 single 复数推入显存
gpu_PSF_whole = gpuArray(single(PSF_whole));

Dataset_Dir = "SAR_Dataset_"+img_name;
if ~exist(Dataset_Dir, 'dir'), mkdir(Dataset_Dir); end

%% === SAR回波生成 (4090 三维张量并行计算) === %%
%% Channel 1 %%
% 显存吃满控制器：决定一次性并行计算多少个方位向点
MAX_II_CHUNK = 160;

r_starts = 11:300:height-300;
for r_start = r_starts
    fprintf("仿真源图片：%s, 当前仿真行数, rstart：%d\n", img_name, r_start);
    s = sprintf("rstart %d.mat", r_start);
    filename = fullfile(Dataset_Dir, s);
    % 预分配复数输出矩阵（显式指定 single 精度）
    gpu_channel_1 = gpuArray(complex(zeros(nrn, width+A_num/2, 'single')));

    tic;
    for k = 1:width+A_num/2
        if mod(k, 100) == 0
            fprintf('进度: k = %d / %d\n', k, width+A_num/2);
        end

        c_start = k + A_num;
        
        R_total_d3 = R_total/3;
        center = gpu_PSF_whole(r_start:r_start+R_total_d3-1, c_start:c_start+nan-1); 
        % center_show = gather(center);
        % imagesc(abs(center_show));axis image;
        center = repelem(center, 3, 1); 
        % center_show = gather(center);
        % imagesc(abs(center_show));axis image;
        % 直接在 GPU 分配单精度复数内存
        gpu_PSF = gpuArray(complex(zeros(nrn, nan, 'single')));
        gpu_PSF(nrn/2-R_total/2+1:nrn/2+R_total/2, :) = center;
        
        valid_ii = find(abs(gpu_A_scal - gpu_X(k)) < gpu_R0 * gpu_atheta / 2);
        echo_k = gpuArray(complex(zeros(nrn, 1, 'single')));
        
        % 张量化批处理
        for chunk_start = 1:MAX_II_CHUNK:length(valid_ii)
            chunk_end = min(chunk_start + MAX_II_CHUNK - 1, length(valid_ii));
            curr_ii = valid_ii(chunk_start:chunk_end);
            N_ii_curr = length(curr_ii);
            
            % 构建 3D 扩展维度 
            % A_scal_curr: 1 x N_ii x 1
            A_scal_curr = reshape(gpu_A_scal(curr_ii), 1, N_ii_curr, 1);
            % R_vec_curr: 1 x 1 x N_jj
            R_vec_curr = reshape(gpu_R_vec, 1, 1, []);
            % tnrn_3D: nrn x 1 x 1
            tnrn_3D = reshape(gpu_tnrn, nrn, 1, 1);
            
            % 1. 斜距与延迟计算 (大小: 1 x N_ii x N_jj)
            fly1_vec = sqrt(R_vec_curr.^2 + (A_scal_curr - gpu_X(k)).^2);
            time_delay = 2 * fly1_vec / gpu_C; 
            
            % 2. 距离窗与相位计算 (隐式扩展为大小: nrn x N_ii x N_jj)
            % 这里是消耗显存的巨兽！数十亿次浮点运算在此瞬间完成
            winr = abs(tnrn_3D - time_delay) < gpu_Tp/2;
            phase = exp(1i*2*pi*gpu_fc*(-time_delay)) .* exp(1i*pi*gpu_gama*(tnrn_3D - time_delay).^2);
            
            % 3. 提取有效 PSF 并在维度上对齐 (大小转换为: 1 x N_ii x N_jj)
            % 取出 N_jj x N_ii 矩阵，并通过 permute 直接倒置维度，无缝匹配隐式扩展
            active_PSF_3D = permute(gpu_PSF(jj_idx, curr_ii), [3, 2, 1]);
            
            % 4. 张量哈达玛乘积并降维 (沿维度2和维度3进行求和累加)
            % 这一步完成了整个核矩阵向量乘法，结果回落到 nrn x 1
            echo_chunk = sum(sum((winr .* phase) .* active_PSF_3D, 3), 2);
            
            % 将批次结果累加
            echo_k = echo_k + echo_chunk;
        end
        
        gpu_channel_1(:,k) = gpu_channel_1(:,k) + echo_k;
        
        % if mod(k, nan) == 0
        %     fprintf('保存一次，进度: k = %d / %d\n', k, width+A_num/2);
        %     channel_1 = gather(gpu_channel_1);
        %     save(filename, 'channel_1', '-v7.3'); 
        % end
    end
    
    t = toc;
    fprintf('保存一次，进度: RS = %d \n, 本次耗时T=%.4f', r_start, t);
    channel_1 = gather(gpu_channel_1);
    save(filename, 'channel_1', '-v7.3');
end





