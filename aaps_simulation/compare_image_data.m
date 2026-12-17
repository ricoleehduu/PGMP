% =========================================================================
%           数据对比分析脚本: 我们的数据 vs. G-MAR样本数据
% =========================================================================
% 目标:
%   深入对比我们自己生成的.mat文件和G-MAR工程提供的sample_2.mat文件，
%   从以下几个方面进行分析：
%   1. HU值范围与分布 (直方图)
%   2. 图像内容与解剖结构
%   3. 噪声水平与平滑度 (线剖面图)
%   4. 空间信息 (像素尺寸)
%   5. 附带的金属Mask
%
% 发现的差异将直接指导我们如何调整模拟参数以更好地匹配我们的数据。
% =========================================================================

%% ------------------- 用户配置区域 -------------------

% 1. 指定您的.mat文件路径
my_data_path = 'D:\work\2025-03-20\files\3D_CBCT_wo_artifact\mat_dataset\STS24_Train_Labeled_0007_axial_0252_t11.mat';

% 2. 指定G-MAR工程的sample_2.mat文件路径
sample_data_path = 'D:\work\2025-03-20\code\G-MAR\metal_artifact_simulation-deepseek\sample_data\sample_2.mat';

% ----------------------------------------------------

%% 1. 初始化环境
clearvars -except my_data_path sample_data_path;
close all;
clc;

fprintf('================ 数据对比分析 ================ \n');


%% 2. 加载并解析数据
fprintf('\n--- 正在加载数据 ---\n');

% --- 加载您的数据 ---
if ~exist(my_data_path, 'file'), error('找不到您的文件: %s', my_data_path); end
my_data = load(my_data_path);
my_image = my_data.CBCT_slice_HU;
my_metal_mask = my_data.metal_mask;
% 假设像素尺寸 (后续可以从元数据中读取)
my_pixel_size_mm = 0.3; % 假设为 0.3 mm
fprintf('  ✓ 已加载您的数据: %s\n', my_data_path);

% --- 加载G-MAR样本数据 ---
if ~exist(sample_data_path, 'file'), error('找不到G-MAR样本文件: %s', sample_data_path); end
sample_data_struct = load(sample_data_path);
sample_image = sample_data_struct.sample.image;
sample_metal_mask = sample_data_struct.sample.metal;
sample_pixel_size_cm = sample_data_struct.sample.pixel_size; % 单位是cm
sample_pixel_size_mm = sample_pixel_size_cm * 10; % 转换为mm
fprintf('  ✓ 已加载G-MAR样本数据: %s\n', sample_data_path);


%% 3. 数值统计对比 (在命令行窗口输出)
fprintf('\n--- 数值统计对比 ---\n');
fprintf(' | %-20s | %-20s | %-20s |\n', '指标', '您的数据', 'G-MAR样本');
fprintf(' |%s|\n', repmat('-', 69));
fprintf(' | %-20s | %-20s | %-20s |\n', '数据类型', class(my_image), class(sample_image));
fprintf(' | %-20s | %-20s | %-20s |\n', '图像尺寸', mat2str(size(my_image)), mat2str(size(sample_image)));
fprintf(' | %-20s | %-20.2f | %-20.2f |\n', '最小 HU 值', min(my_image(:)), min(sample_image(:)));
fprintf(' | %-20s | %-20.2f | %-20.2f |\n', '最大 HU 值', max(my_image(:)), max(sample_image(:)));
fprintf(' | %-20s | %-20.2f | %-20.2f |\n', '平均 HU 值', mean(my_image(:)), mean(sample_image(:)));
fprintf(' | %-20s | %-20.2f | %-20.2f |\n', 'HU 标准差 (对比度)', std(double(my_image(:))), std(double(sample_image(:))));
fprintf(' | %-20s | %-20.3f | %-20.3f |\n', '像素尺寸 (mm)', my_pixel_size_mm, sample_pixel_size_mm);
fprintf(' | %-20s | %-20d | %-20d |\n', '金属像素数', sum(my_metal_mask(:)), sum(sample_metal_mask(:)));
fprintf(' |%s|\n', repmat('-', 69));


%% 4. 可视化对比
fprintf('\n--- 正在生成可视化对比图 ---\n');

fig = figure('Name', '数据对比分析', 'Position', [50, 50, 1600, 800]);
t = tiledlayout(2, 3, 'Padding', 'normal', 'TileSpacing', 'normal');

% --- 第一行: 图像和直方图 ---

% 您的图像
ax1 = nexttile;
imshow(my_image, []);
title({'您的图像', '(STS24\_Train\_Labeled\_0007\_axial\_0252\_t11)'});
colormap(ax1, gray);
axis on;

% G-MAR样本图像
ax2 = nexttile;
imshow(sample_image, []);
title({'G-MAR 样本图像', '(sample\_2.mat)'});
colormap(ax2, gray);
axis on;

% HU值直方图对比
nexttile;
hold on;
histogram(my_image(:), 'DisplayName', '您的数据', 'FaceAlpha', 0.6);
histogram(sample_image(:), 'DisplayName', 'G-MAR样本', 'FaceAlpha', 0.6);
hold off;
title('HU 值分布直方图');
xlabel('HU 值');
ylabel('像素计数');
legend;
grid on;
xlim([-1500, 3500]); % 限制x轴范围以更好地观察

% --- 第二行: Mask和线剖面图 ---

% 您的金属Mask
ax4 = nexttile;
imshow(my_metal_mask, []);
title('您的金属 Mask');
colormap(ax4, hot);
axis on;

% G-MAR样本金属Mask
ax5 = nexttile;
imshow(sample_metal_mask, []);
title('G-MAR 样本 Mask');
colormap(ax5, hot);
axis on;

% 线剖面图对比 (用于观察噪声和边缘)
nexttile;
profile_row = 256; % 选择图像中间的一行进行对比
my_profile = my_image(profile_row, :);
sample_profile = sample_image(profile_row, :);
hold on;
plot(my_profile, 'b-', 'LineWidth', 1.5, 'DisplayName', '您的数据');
plot(sample_profile, 'r-', 'LineWidth', 1, 'DisplayName', 'G-MAR样本');
hold off;
title(sprintf('水平线剖面图 (第 %d 行)', profile_row));
xlabel('像素位置 (列)');
ylabel('HU 值');
legend;
grid on;
ylim([-1200, 3500]);

sgtitle('您的数据 与 G-MAR样本数据 的全方位对比', 'FontSize', 16, 'FontWeight', 'bold');

fprintf('  ✓ 可视化完成！请查看弹出的图像窗口。\n');
fprintf('\n================================================ \n');