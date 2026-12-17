function run_final_production_batch()
% RUN_FINAL_PRODUCTION_BATCH - 使用最终审定的配置，批量生成金属伪影数据集。

    %% ------------------- 用户配置区域 -------------------
    % 1. 输入.mat文件所在的根目录
    input_dir = 'D:/work/2025-03-20/files/3D_CBCT_wo_artifact/artifact_experiments\20251118_16_crown_enhancement_v2_v2_anterior_focus\mat_dataset';
    
    % 2. 最终批量生成结果的输出目录
    output_dir = 'D:\work\2025-03-20\files\3D_CBCT_wo_artifact\artifact_experiments\20251118_16_crown_enhancement_v2_v2_anterior_focus\production_dataset_v5_Ram-Lak_eo85';
    
    % 3. 设置要处理的文件总数 (设为inf则处理全部)
    max_files_to_process = 1000;
    
    % ----------------------------------------------------

    % 添加项目路径
    addpath('.\src');
    addpath('.\utils');
    
    if ~exist(output_dir, 'dir'), mkdir(output_dir); end

    %% 获取所有待处理的.mat文件
    mat_files = dir(fullfile(input_dir, '*.mat'));
    num_files_total = length(mat_files);
    
    if num_files_total == 0, error('在输入目录中找不到任何.mat文件: %s', input_dir); end
    
    num_to_process = min(num_files_total, max_files_to_process);

    fprintf('发现 %d 个.mat文件。将处理其中的 %d 个。\n', num_files_total, num_to_process);
    fprintf('所有模拟将使用最终审定的生产配置。\n');
    
    %% 循环处理每个文件
    success_count = 0;
    
    for i = 1:num_to_process
        mat_filename = mat_files(i).name;
        mat_filepath = fullfile(input_dir, mat_filename);
        
        fprintf('\n--- 处理文件 %d/%d: %s ---\n', i, num_to_process, mat_filename);
        
        try
            % 1. 加载数据
            data = load(mat_filepath);
            clean_image = data.CBCT_slice_HU;
            metal_mask = data.metal_mask;
            
            % 2. 获取最终生产配置
            % 我们将您审定的配置直接硬编码在这里，或者放在一个专门的函数里
            config = get_production_config(0.03); % 假设像素尺寸0.03cm
            
            % 3. 智能材料匹配 (可选，但推荐)
            if contains(mat_filename, 'implant', 'IgnoreCase', true)
                config.metal_name = 'Titanium'; config.metal_density = 4.51;
            elseif contains(mat_filename, 'crown', 'IgnoreCase', true) || contains(mat_filename, 'filling', 'IgnoreCase', true)
                config.metal_name = 'Iron'; config.metal_density = 7.87; % 假设牙冠和填充体用非钛合金
            end
            fprintf('  智能匹配: 材料 -> %s\n', config.metal_name);
            
            % 4. 运行完整模拟流程
            artifact_image = execute_full_simulation(clean_image, metal_mask, config);
            
            % 5. 保存成对的结果
            output_filepath = fullfile(output_dir, mat_filename);
            save(output_filepath, 'clean_image', 'artifact_image', 'metal_mask');
            
            fprintf('  ✓ 成功生成并保存成对数据: %s\n', output_filepath);
            success_count = success_count + 1;
            
        catch ME
            fprintf('  ✗ 错误: 处理文件 %s 失败: %s\n', mat_filename, ME.message);
        end
    end
    
    fprintf('\n================== 批量处理完成！==================\n');
    fprintf('  成功处理文件数: %d / %d\n', success_count, num_to_process);
    fprintf('  所有成对数据已保存在: %s\n', output_dir);
end

function config = get_production_config(pixel_size)
    % 返回最终审定的、用于批量生产的配置
    filters = {'Ram-Lak','Shepp-Logan','Cosine','Hann','Hamming','None'};
    
    config.data = readtable('xray_characteristic_data.csv');
    config.E0 = 85;
    config.noise_scale = 8;
    config.filter_name = filters{1}; % 'Hann'
    config.freqscale = 1;
    config.mu_water = config.data{config.E0, 'Water'};
    config.mu_air = 0;
    config.T1 = 100;
    config.T2 = 1500;
    config.energy_composition = cast(linspace(1, 120, 120), 'uint8');
    config.polynomial_order_for_correction = 3;
    config.output_size = 512;
    config.pixel_size = pixel_size;
    config.angle_num = 1000;
    config.angle_size = 360 / config.angle_num;
    config.SOD = 20; % cm
    config.SOD = config.SOD / config.pixel_size;
    
    % 金属参数将由主函数动态设定
    config.metal_name = 'Titanium';
    config.metal_density = 4.51;
end

function artifact_image = execute_full_simulation(clean_image, metal_mask, config)
    % 将完整的模拟流程封装在一个函数中
    
    % 预处理
    image_hu_processed = double(clean_image);
    image_hu_processed(image_hu_processed < -500) = -1000;
    image_mu = hu2mu(image_hu_processed, config.mu_water, config.mu_air);
    
    % 幻影校准
    phantom = create_phantom(512, 512, 200, config.mu_water);
    config.correction_coeff = water_correction(phantom, config);
            
    % 运行模拟
    artifact_mu = metal_artifact_simulation(image_mu, uint8(metal_mask), config);
            
    % 转回HU值
    artifact_image = mu2hu(artifact_mu, config.mu_water, config.mu_air);
end