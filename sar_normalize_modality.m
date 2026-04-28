function img_norm = sar_normalize_modality(img_complex, v_max, v_min)
    % img_complex: RD成像后的复数矩阵
    % v_max: 该场景下该模态对应的全局 V_max (dB)
    
    % 1. 转到 dB 域
    img_db = 20 * log10(abs(img_complex) + 1e-5);
    
    % 3. 线性映射到 [0, 1]
    img_norm = (img_db - v_min) / (v_max - v_min);
    
    % 4. 边界截断：超过 1.0 的转为 1.0，低于 0.0 的转为 0.0
    img_norm(img_norm > 1) = 1;
    img_norm(img_norm < 0) = 0;
end