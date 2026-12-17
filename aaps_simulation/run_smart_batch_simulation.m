function run_smart_batch_simulation()
% RUN_SMART_BATCH_SIMULATION - 使用最终配置并智能匹配材料，批量生成伪影数据集。

    %% ------------------- 用户配置区域 -------------------
    % 1. 输入.mat文件所在的根目录
    input_base_dir = 'D:\work\2025-03-20\files\3D_CBCT_wo_artifact\mat_dataset';
    
    % 2. 批量生成结果的输出目录
    output_dir = 'D:\work\2025-03-20\files\3D_CBCT_wo_artifact\final_smart_dataset_01_eo85';
    
    % 3. 设置要处理的文件总数 (设为inf则处理全部)
    max_files_to_process = 10; % 示例：处理200个
    
    % ----------------------------------------------------

    % 添加项目路径
    addpath('.\src');
    addpath('.\utils');
    
    if ~exist(output_dir, 'dir'), mkdir(output_dir); end

    %% 获取所有待处理的.mat文件
    mat_files = dir(fullfile(input_base_dir, '*.mat'));
    num_files_total = length(mat_files);
    
    if num_files_total == 0
        error('在输入目录中找不到任何.mat文件: %s', input_base_dir);
    end
    
    % 随机打乱文件顺序
    rng('shuffle'); % 每次运行都使用不同的随机种子
    shuffled_indices = randperm(num_files_total);
    num_to_process = min(num_files_total, max_files_to_process);

    fprintf('发现 %d 个.mat文件。将处理其中随机的 %d 个。\n', num_files_total, num_to_process);
    fprintf('所有模拟将使用 "黄金标准" 配置并智能匹配金属材料。\n');
    
    %% 循环处理每个文件
    success_count = 0;
    
    for i = 1:num_to_process
        file_index = shuffled_indices(i);
        mat_filename = mat_files(file_index).name;
        mat_filepath = fullfile(input_base_dir, mat_filename);
        
        fprintf('\n--- 处理文件 %d/%d: %s ---\n', i, num_to_process, mat_filename);
        
        try
            % 1. 加载数据
            data = load(mat_filepath);
            clean_image = data.CBCT_slice_HU;
            metal_mask = data.metal_mask;
            
            % 2. 获取“黄金标准”配置
            config = get_final_simulation_config(0.03); % 假设像素尺寸为0.3mm=0.03cm
            
            % 3. *** 智能材料匹配 ***
            % 从文件名中解析修复体类型 (crown, filling, implant)
            if contains(mat_filename, 'crown', 'IgnoreCase', true)
                % 牙冠: 70%概率为Iron (钴铬合金), 30%为Titanium
                if rand() < 0.7
                    config.metal_name = 'Iron';
                    config.metal_density = 7.87; % 铁的密度
                else
                    config.metal_name = 'Titanium';
                    config.metal_density = 4.51; % 钛的密度
                end
            elseif contains(mat_filename, 'implant', 'IgnoreCase', true)
                % 种植体: 100%为Titanium
                config.metal_name = 'Titanium';
                config.metal_density = 4.51;
            elseif contains(mat_filename, 'filling', 'IgnoreCase', true)
                % 填充体: 100%为Iron (模拟银汞合金)
                config.metal_name = 'Iron';
                config.metal_density = 7.87;
            else
                 fprintf('  警告: 无法从文件名识别修复体类型，将使用默认Titanium。\n');
                 % 默认使用Titanium
                 config.metal_name = 'Titanium';
                 config.metal_density = 4.51;
            end
            fprintf('  智能匹配: 类型 -> %s, 材料 -> %s\n', strtok(mat_filename, '_'), config.metal_name);

            % 4. 预处理
            image_hu_processed = double(clean_image);
            image_hu_processed(image_hu_processed < -500) = -1000;
            image_mu = hu2mu(image_hu_processed, config.mu_water, config.mu_air);
    
            % 5. 幻影校准
            phantom = create_phantom(512, 512, 200, config.mu_water);
            config.correction_coeff = water_correction(phantom, config);
            
            % 6. 运行模拟
            artifact_mu = metal_artifact_simulation(image_mu, uint8(metal_mask), config);
            
            % 7. 转回HU值
            artifact_image = mu2hu(artifact_mu, config.mu_water, config.mu_air);
            
            % 8. 保存成对的结果
            output_filepath = fullfile(output_dir, mat_filename);
            save(output_filepath, 'clean_image', 'artifact_image', 'metal_mask');
            
            fprintf('  ✓ 成功生成并保存成对数据: %s\n', output_filepath);
            success_count = success_count + 1;
            
        catch ME
            fprintf('  ✗ 错误: 处理文件 %s 失败: %s\n', mat_filename, ME.message);
        end
    end
    
    fprintf('\n========================================\n');
    fprintf('      批量处理完成！\n');
    fprintf('========================================\n');
    fprintf('  成功处理文件数: %d / %d\n', success_count, num_to_process);
    fprintf('  所有成对数据已保存在: %s\n', output_dir);
end