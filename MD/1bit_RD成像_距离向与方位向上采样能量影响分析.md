# 1bit RD成像中距离向与方位向上采样的能量影响分析

本文综合分析 `seqdatacut_azimuth_25.m` 与 `seqdatacut_range_25.m` 中两种上采样方式对 1bit 信号 RD 成像结果的能量影响。重点解释一个现象：

- 方位向上采样 high 路径下，线性归一化使用 `V_MAX_180_L / V_MIN_180_L` 基本可用。
- 距离向上采样 high 路径下，`V_MAX_180_L` 明显偏小，会导致图像过曝；使用接近 GT 的阈值或当前 patch 的 99% 分位数显示时视觉效果更合理。

这里的 GT 指 `Fs=60MHz` 下的全精度原始信号成像结果，而不是 180MHz 高采样真值。

## 1. 共同的数据设定

两份脚本的主流程高度相似：

1. 从 `raw_data` 中取距离向每 3 点抽样，得到 60MHz 信号：

   ```matlab
   channel_60_clean = raw_data(1:3:end, :);
   channel_60_input = channel_60_clean;
   ```

2. GT 路径直接对 `signal60_clean_patch` 做 RD 成像：

   ```matlab
   RC_gt   = Range_Compress(signal60_clean_patch, ... S60.Fs ...);
   RCMC_gt = RCMC(RC_gt, ...);
   IMG_gt  = SAR_Imaging(RCMC_gt, ... S60.Fs ...);
   roi_gt  = abs(...);
   ```

3. input 路径通过 `quantize_1bit_with_U` 变成复数 1bit 信号：

   ```matlab
   re(real(S) + real(U) < 0) = -1;
   im(imag(S) + imag(U) < 0) = -1;
   S1 = complex(re, im);
   ```

量化后每个采样点的幅度固定在 `sqrt(2)`，因此原始幅度本身不会被直接保留；保留下来的是相对于阈值 `U` 的符号结构，以及复信号的相位/零交叉相关信息。后续 RD 成像能否恢复接近 GT 的图像，主要取决于这些符号结构在距离压缩、RCMC 和方位聚焦中的相干累积效果。

## 2. 方位向上采样 high 链路

`seqdatacut_azimuth_25.m` 中 high 路径是：

```matlab
signal60_patch_high = azimuth_upsample_fft(signal60_input_patch, q);
channel_1bit_high = quantize_1bit_with_U(signal60_patch_high, U_master_patch);
RC_high = Range_Compress(channel_1bit_high, S60.fc, S60.tnrn, S60.gama, S60.R0, S60.C, S60.Fs, S60.Tp);
RC_crop = crop_azimuth_doppler_to_width(RC_high, S60.nan);
RCMC_crop = RCMC(RC_crop, ...);
IMG_high  = SAR_Imaging(RCMC_crop, ... S60.Fs ...);
```

关键特点：

- 上采样发生在第 2 维，也就是方位向/慢时间维。
- 距离压缩 `Range_Compress` 仍然使用原来的 `S60.Fs` 和 `S60.tnrn`。
- `Range_Compress` 是沿第 1 维做 FFT 和匹配滤波，方位向列数增加不会改变距离匹配滤波器长度。
- 在进入 `RCMC` 和 `SAR_Imaging` 之前，`RC_high` 又通过 `crop_azimuth_doppler_to_width` 裁回原来的 `S60.nan`。
- 最终方位聚焦仍然使用原始 60MHz 参数下的 `S60.tnan / S60.prf / S60.Ta`。

因此，方位向 high 路径更像是：

```text
60MHz 全精度信号
-> 方位向带限插值
-> 1bit RT阈值量化
-> 原始距离压缩
-> 方位频域裁回原宽度
-> 原始参数 RD 成像
```

它没有改变距离压缩的采样率，也没有在最终成像中增加方位聚焦的有效孔径长度。虽然 1bit 量化会改变纹理和噪声结构，但整体线性幅度尺度仍较容易落在 `180MHz-1bit` 阈值统计的量级附近。因此在当前实验中，`V_MAX_180_L / V_MIN_180_L` 对方位向 high 图像仍然可用。

## 3. 距离向上采样 high 链路

`seqdatacut_range_25.m` 中 high 路径是：

```matlab
signal60_patch_high = range_upsample_fft(signal60_input_patch, q);

nrn_up = size(signal60_patch_high, 1);
Fs_up  = q * S60.Fs;
Tnrn_up   = 1 / Fs_up;
Tstart_up = 2 * S60.R0 / S60.C - nrn_up / 2 / Fs_up;
Tend_up   = 2 * S60.R0 / S60.C + (nrn_up / 2 - 1) / Fs_up;
tnrn_up   = (Tstart_up : Tnrn_up : Tend_up).';

channel_1bit_high = quantize_1bit_with_U(signal60_patch_high, U_master_patch);
RC_high = Range_Compress(channel_1bit_high, S60.fc, tnrn_up, S60.gama, S60.R0, S60.C, Fs_up, S60.Tp);
RC_crop = crop_range_doppler_to_width(RC_high, S60.nrn);
RCMC_crop = RCMC(RC_crop, ...);
IMG_high  = SAR_Imaging(RCMC_crop, ... S60.Fs ...);
```

关键特点：

- 上采样发生在第 1 维，也就是距离向/快时间维。
- 距离压缩不再使用 `S60.Fs / S60.tnrn`，而是显式使用 `Fs_up = q * S60.Fs` 和 `tnrn_up`。
- `Range_Compress` 中匹配滤波器长度由 `fix(Tp * Fs)` 决定。`Fs` 增大为 `q * Fs` 后，匹配滤波器的离散采样点数也约增大为原来的 `q` 倍。
- 当前 `Range_Compress` 没有对匹配滤波器能量做归一化，因此距离压缩后的峰值幅度会受到采样率和滤波器长度影响。
- `crop_range_doppler_to_width` 是在距离频域裁回原高度，它会保留低频/中心带宽成分，但不一定抵消前面更密采样匹配滤波带来的相干增益。

因此，距离向 high 路径更像是：

```text
60MHz 全精度信号
-> 距离向带限插值到 q 倍快时间网格
-> 1bit RT阈值量化
-> q倍采样率下距离压缩
-> 距离频域裁回原高度
-> 原始参数 RCMC 和方位聚焦
```

这条链路不仅仅是插值，而是改变了距离压缩发生的采样网格和匹配滤波离散长度。它对最终线性幅度尺度的影响远大于方位向上采样。

## 4. 为什么距离向 high 更接近 GT 能量

距离向 high 图像线性幅度更接近 GT，可能由以下几个因素共同造成。

### 4.1 距离压缩的相干累积点数增加

`Range_Compress.m` 中匹配滤波器构造为：

```matlab
Hrr = exp(1i*pi*gama*(tnrn(...)-2*R0/c).^2) * ones(1,nan);
```

该滤波器在有效脉冲宽度内基本是单位幅度复 chirp。匹配滤波峰值与有效采样点数有关。当 `Fs_up = q * S60.Fs` 时，`fix(Tp * Fs_up)` 约为原来的 `q` 倍。如果不做能量归一化，距离压缩输出的幅度尺度自然会发生变化。

这不意味着 1bit 信号真实恢复了原始幅度，而是说明在当前实现下，1bit 符号序列经过更密快时间网格上的匹配滤波后，主结构可以获得更强的相干累积。

### 4.2 带限插值保留了连续距离回波结构

`range_upsample_fft` 使用频域补零后 IFFT，并乘以 `q`：

```matlab
Sf_up = [zeros(...); Sf; zeros(...)];
S_up = ifft(ifftshift(Sf_up, 1), [], 1) * q;
```

这相当于对 60MHz 信号做带限插值。它不会创造超出 60MHz 带宽的新信息，但会提供更密的快时间采样点，使 1bit 阈值量化发生在更细的距离采样网格上。对 chirp 匹配滤波而言，这可能更有利于保留距离向相位结构和零交叉结构。

### 4.3 1bit 损失被相干成像部分补偿

`quantize_1bit_with_U` 输出只有符号信息，但 SAR 成像不是逐点显示，而是：

```text
距离压缩 -> RCMC -> 方位聚焦
```

这些步骤都有强相干累积特性。只要 1bit 后的符号结构与原始回波在相位和调频结构上仍然一致，最终图像的主散射结构和线性幅度分布就可能接近 GT。

因此更准确的表述是：

> 距离向上采样后的 1bit 信号没有真正恢复原始采样点幅度，但在当前 RD 链路中保留了足够强的相干结构，并且距离压缩的离散实现带来了更高的有效相干增益，使最终图像的线性幅度分布接近 60MHz GT。

### 4.4 `V_MAX_180_L` 统计的并不是这条链路

`Scene_Normalization.m` 中 `V_MAX_180_L` 来自：

```matlab
signal_180_noisy = gaussian(signal_180, 1.4);
signal_180_noisy_1bit = quantize_1bit(signal_180_noisy);
RC_180 = Range_Compress(signal_180_noisy_1bit, S180.fc, S180.tnrn, S180.gama, S180.R0, S180.C, S180.Fs, S180.Tp);
RC_180_down = RC_180(1:3:end, :);
...
roi_180 = extract_roi(Img_180_raw, S60);
V_MAX_180_L = prctile(abs(roi_180), 99.9);
```

这和 `seqdatacut_range_25.m` 的 high 路径并不等价：

- `Scene_Normalization` 使用真实 180MHz 原始信号，并加高斯噪声后做普通 1bit。
- `range_high` 使用 60MHz 信号插值得到的带限高采样信号，并用 RT 随机阈值量化。
- `Scene_Normalization` 对 `RC_180` 使用 `1:3:end` 直接抽样。
- `range_high` 对 `RC_high` 使用距离频域裁剪。
- 两者的噪声模型、量化模型、降采样方式和频谱保留方式都不同。

所以 `V_MAX_180_L` 偏小并不矛盾，它只是说明 `V_MAX_180_L` 对应的是另一条 180MHz-1bit 链路，而不是当前的距离向 high 链路。

## 5. 为什么方位向 high 没有同样抬高到 GT

方位向 high 和距离向 high 的最大区别是：方位向上采样没有改变距离压缩的采样率和匹配滤波长度。

对方位向 high 来说：

- `Range_Compress` 的 `Fs` 仍是 `S60.Fs`。
- `tnrn` 仍是 `S60.tnrn`。
- 距离压缩峰值尺度不会因为 `q` 增大。
- 在 `SAR_Imaging` 前已经裁回 `S60.nan`。
- 最终方位聚焦仍使用原始 `S60.tnan / S60.Ta / S60.prf`。

因此，方位向 high 的上采样主要改变的是 1bit 量化前的慢时间采样密度，以及随后被方位频域裁剪保留下来的符号结构。它对最终线性幅度的绝对尺度影响较弱，不会像距离向 high 那样通过匹配滤波离散长度直接改变相干峰值。

这解释了为什么方位向 high 使用 `V_MAX_180_L` 仍然可用，而距离向 high 使用 `V_MAX_180_L` 会过曝。

## 6. 对神经网络数据集归一化的建议

不建议每个 patch 单独用 99% 分位数做归一化。这样会破坏序列内部帧间能量关系，使网络看到的每帧都被独立拉伸，削弱真实的时序亮度变化。

更合理的策略是：

1. 对每条成像链路离线统计固定阈值。
2. 训练集、验证集和测试集使用同一套固定阈值。
3. 同一序列内部所有帧共享同一套阈值。
4. 99% 或 99.9% 分位数只用于估计全局阈值，不用于每个 patch 动态归一化。

建议新增或区分以下阈值：

```text
GT_L             : 60MHz full precision GT
LOW_60_L         : 60MHz 1bit low
AZ_HIGH_L        : 方位向上采样 + 1bit + 裁回
RANGE_HIGH_L     : 距离向上采样 + 1bit + qFs距离压缩 + 裁回
MIXED_AZ_L       : 方位向 mixed 拼接链路
MIXED_RANGE_L    : 距离向 mixed 拼接链路
```

如果暂时不想重跑阈值统计，当前经验上可以这样处理：

- 方位向 high：继续使用 `V_MAX_180_L / V_MIN_180_L`，但标记为经验适配。
- 距离向 high：使用 `V_MAX_GT_L / V_MIN_GT_L` 比 `V_MAX_180_L / V_MIN_180_L` 更合理，但也应标记为临时替代。
- 最稳妥做法：单独统计 `RANGE_HIGH_L`，不要长期借用 GT 阈值。

## 7. 建议的验证实验

为了把现象从视觉判断变成可复现实验，建议在 high 分支中临时打印或保存以下统计量：

```matlab
p_gt_999   = prctile(roi_gt(:), 99.9);
p_high_999 = prctile(roi_crop(:), 99.9);

p_gt_99    = prctile(roi_gt(:), 99);
p_high_99  = prctile(roi_crop(:), 99);

mean_gt    = mean(roi_gt(:));
mean_high  = mean(roi_crop(:));

pow_gt     = mean(abs(roi_gt(:)).^2);
pow_high   = mean(abs(roi_crop(:)).^2);

sat_180_L  = mean(minmaxnormalize_image(roi_crop, V_MAX_180_L, V_MIN_180_L) >= 1, "all");
sat_gt_L   = mean(minmaxnormalize_image(roi_crop, V_MAX_GT_L,  V_MIN_GT_L)  >= 1, "all");
```

重点观察：

- `p_high_999 / p_gt_999` 是否接近 1。
- `p_high_999 / V_MAX_180_L` 是否明显大于 1。
- 使用 `V_MAX_180_L` 时的饱和比例 `sat_180_L` 是否显著偏高。
- 方位向 high 与距离向 high 的上述统计是否有稳定差异。

如果想进一步判断距离压缩归一化是否是主因，可以做一个消融：

```matlab
RC_high = Range_Compress(... Fs_up ...);
RC_high = RC_high / q;          % 或 /sqrt(q)，二者都可作为消融
```

然后比较 `roi_crop` 的分位数是否从 GT 附近回落到 180_L 附近。这个实验可以直接验证“匹配滤波采样点数增大导致能量尺度变化”的贡献。

## 8. 代码一致性风险

当前 `seqdatacut_range_25.m` 还需要额外留意几个实现细节：

1. 距离向 high 的 dB 归一化仍使用 `V_MAX_180 / V_MIN_180`，线性归一化使用 `V_MAX_GT_L / V_MIN_GT_L`。这在实验上可能可用，但语义上是混搭，建议后续用独立的 `RANGE_HIGH_DB` 和 `RANGE_HIGH_L` 阈值替代。

2. 距离向 mixed 分支中，裁剪函数语义上应裁回距离向高度：

   ```matlab
   RC_up = crop_range_doppler_to_width(RC_high, S60.nrn);
   ```

   如果代码中写成 `S60.nan`，而 `S60.nrn == S60.nan == 1200`，短期不会报错；但从语义上看容易埋隐患。建议显式使用 `S60.nrn`。

3. 距离向 RT 阈值 `U_master_patch` 是按列生成的 `1 x 1200` 阈值场，距离向上采样后仍沿行方向隐式复制。也就是说，距离向 fine samples 共享同一列阈值。这个设定会影响 1bit 符号结构，应在实验记录中明确说明。

## 9. 总结

方位向和距离向上采样对 1bit RD 成像能量的影响不对称：

- 方位向上采样主要改变慢时间采样密度，不改变距离压缩采样率和匹配滤波长度，因此线性幅度尺度仍容易落在 `180_L` 阈值附近。
- 距离向上采样会改变快时间采样网格，并使距离压缩在 `q * Fs` 下进行；当前 `Range_Compress` 未做滤波器能量归一化，因此 1bit 符号结构经过更密距离匹配滤波后可能获得更强相干累积，最终幅度分布接近 60MHz GT。
- `V_MAX_180_L` 来自另一条 180MHz-1bit 统计链路，不能直接代表当前距离向 high 链路。
- 数据集训练不应使用 per-patch 99% 动态归一化；应为每种实际成像链路离线统计固定阈值，并在序列内部保持一致。

最终建议是：为 `range_high` 单独统计全局阈值。如果短期需要继续生成数据，使用 `V_MAX_GT_L / V_MIN_GT_L` 作为距离向 high 的线性阈值比使用 `V_MAX_180_L / V_MIN_180_L` 更符合当前观测，但应将其视为经验替代，而不是最终定义。
