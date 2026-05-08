function outputImage = repeatRows(inputImage, factor)
    % repeatRows - 将图像的每一行原地复制 factor 倍
    %
    % 输入:
    %   inputImage: 原始图像 (矩阵)
    %   factor: 复制倍数 (正整数)
    %
    % 输出:
    %   outputImage: 行扩展后的图像

    % 1. 获取输入图像的尺寸
    [rows, ~, ~] = size(inputImage);

    % 2. 生成行索引序列
    % 如果 factor = 3, rows = 2, 则 rowIdx 为 [1 1 1 2 2 2]
    rowIdx = ceil((1 : rows * factor) / factor);

    % 3. 使用索引映射生成新图像
    % 这适用于灰度图 (2D) 和彩色图 (3D)
    outputImage = inputImage(rowIdx, :, :);
end