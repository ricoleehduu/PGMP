function visualize_final_results()
% VISUALIZE_FINAL_RESULTS - 可视化并对比最终的金属伪影模拟结果。
%
%   该脚本加载最终生成的成对.mat文件（包含原始图像和带伪影图像），
%   并创建一个2x2的对比图，包含：
%   1. 原始CBCT图像
%   2. 带伪影的图像
%   3. 叠加了金属Mask轮廓的原始图像
%   4. 叠加了牙齿Mask轮廓的原始图像
%   同时，可以选择将这些对比图保存为PNG文件。

    %% ------------------- 用户配置区域 -------------------
    % 1. 最终结果.mat文件所在的目录 (包含 clean_image, artifact_image)
    results_dir = 'D:\work\2025-03-20\files\3D_CBCT_wo_artifact\artifact_experiments\20251118_16_crown_enhancement_v2_v2_anterior_focus\production_dataset_v5_Ram-Lak_eo85';
    
    % 2. 原始.mat文件所在的目录 (用于获取 tooth_mask)
    original_data_dir = 'D:/work/2025-03-20/files/3D_CBCT_wo_artifact/artifact_experiments\20251118_16_crown_enhancement_v2_v2_anterior_focus\mat_dataset';
    
    % 3. (可选) 保存可视化对比图的输出目录
    output_visuals_dir = 'D:\work\2025-03-20\files\3D_CBCT_wo_artifact\artifact_experiments\20251118_16_crown_enhancement_v2_v2_anterior_focus\production_dataset_v5_Ram-Lak_eo85_vis';
    
    % 4. 功能开关
    save_visualizations = true;  % 是否将对比图保存为.png文件
    max_visuals_to_show = inf;    % 最多显示多少个对比图 (设为 inf 显示全部)
    
    % 5. 可视化窗宽窗位 (骨窗)
    window_level = 500;
    window_width = 2500;
    
    % ----------------------------------------------------

    if save_visualizations && ~exist(output_visuals_dir, 'dir')
        mkdir(output_visuals_dir);
    end

    %% 获取所有已生成结果的.mat文件
    result_files = dir(fullfile(results_dir, '*.mat'));
    num_files = length(result_files);
    
    if num_files == 0
        error('在结果目录中找不到任何.mat文件: %s', results_dir);
    end
    
    num_to_show = min(num_files, max_visuals_to_show);
    fprintf('发现 %d 个结果文件。将可视化其中的 %d 个。\n', num_files, num_to_show);

    %% 循环处理并可视化每个结果
    for i = 1:num_to_show
        result_filename = result_files(i).name;
        fprintf('\n--- 可视化文件 %d/%d: %s ---\n', i, num_to_show, result_filename);
        
        % 构建文件路径
        result_filepath = fullfile(results_dir, result_filename);
        original_data_filepath = fullfile(original_data_dir, result_filename);
        
        % --- 数据加载 ---
        try
            % 加载最终结果 (clean, artifact, metal_mask)
            res_data = load(result_filepath);
            
            % 加载原始数据 (获取 tooth_mask)
            if ~exist(original_data_filepath, 'file')
                fprintf('  警告: 找不到对应的原始数据文件，将无法显示牙齿Mask: %s\n', original_data_filepath);
                tooth_mask = zeros(size(res_data.clean_image)); % 创建一个空的mask
            else
                orig_data = load(original_data_filepath);
                tooth_mask = orig_data.tooth_mask;
            end
            
            clean_image = res_data.clean_image;
            artifact_image = res_data.artifact_image;
            metal_mask = res_data.metal_mask;
            
        catch ME
            fprintf('  错误: 加载文件 %s 时失败: %s\n', result_filename, ME.message);
            continue;
        end
        
        % --- 创建可视化图 ---
        % 修改：设置 'Visible' 为 'off' 来关闭图形窗口显示
        fig = figure('Name', result_filename, 'NumberTitle', 'off', 'Position', [100, 100, 1200, 1000], 'Visible', 'off');
        
        % 设置统一的显示范围
        display_range = [window_level - window_width/2, window_level + window_width/2];
        
        % 1. 左上角: 原始图像
        subplot(2, 2, 1);
        imshow(clean_image, display_range);
        title('1. 原始CBCT图像 (无伪影)');
        
        % 2. 右上角: 带伪影图像
        subplot(2, 2, 2);
        imshow(artifact_image, display_range);
        title('2. 模拟伪影后图像');

        % 3. 左下角: 叠加金属Mask轮廓
        subplot(2, 2, 3);
        imshow(clean_image, display_range);
        hold on;
        % 查找金属Mask的边界并用红色绘制
        boundaries_metal = bwboundaries(metal_mask);
        for k = 1:length(boundaries_metal)
            boundary = boundaries_metal{k};
            plot(boundary(:,2), boundary(:,1), 'r', 'LineWidth', 2); % 使用更粗的线条
        end
        hold off;
        title('3. 金属Mask位置 (红色轮廓)');

        % 4. 右下角: 叠加牙齿Mask轮廓
        subplot(2, 2, 4);
        imshow(clean_image, display_range);
        hold on;
        % 将所有牙齿区域二值化，然后查找边界并用青色绘制
        binary_tooth_mask = tooth_mask > 0;
        boundaries_teeth = bwboundaries(binary_tooth_mask);
        for k = 1:length(boundaries_teeth)
            boundary = boundaries_teeth{k};
            plot(boundary(:,2), boundary(:,1), 'c', 'LineWidth', 1);
        end
        hold off;
        title('4. 牙齿Mask (青色轮廓)');
        
        % 添加总标题
        sgtitle(strrep(result_filename, '_', '\_'), 'FontSize', 14, 'FontWeight', 'bold');
        
        % 刷新图像窗口
        drawnow;
        
        % --- 保存可视化结果 ---
        if save_visualizations
            output_png_path = fullfile(output_visuals_dir, [result_filename(1:end-4), '.png']);
            try
                exportgraphics(fig, output_png_path, 'Resolution', 150);
                fprintf('  ✓ 可视化结果已保存至: %s\n', output_png_path);
            catch ME
                fprintf('  ✗ 保存可视化图像失败: %s\n', ME.message);
            end
        end
        
        % 修改：关闭图形窗口以释放资源
        close(fig);
    end
    
    fprintf('\n可视化完成！\n');
    if save_visualizations && num_to_show > 0
        fprintf('所有对比图已保存至: %s\n', output_visuals_dir);
    end
end