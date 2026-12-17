"""
生成模拟的LI(Lin Interpolation)校正图像

在真实的CBCT金属伪影去除任务中，LI校正是一种常用的预处理方法。
本脚本通过简单的形态学操作来模拟LI校正的效果，用于生成RISE-MAR训练数据。
"""

import os
import numpy as np
import scipy.io as sio
from scipy import ndimage
import yaml

# 加载配置文件
with open('config.yaml', 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

# 路径设置
INPUT_MAT_DIR = config['data_paths']['mat_dataset']

def apply_simple_li_correction(image_hu, metal_mask):
    """
    应用简化的LI校正算法
    
    参数:
    image_hu: HU值图像
    metal_mask: 金属掩码 (0或1)
    
    返回:
    校正后的图像
    """
    # 创建金属掩码的膨胀版本，用于定义插值区域
    structure = ndimage.generate_binary_structure(2, 1)  # 4-connectivity
    dilated_mask = ndimage.binary_dilation(metal_mask, structure=structure, iterations=5)
    
    # 创建插值掩码（仅在金属区域附近）
    interpolation_mask = dilated_mask & ~metal_mask
    
    # 复制原始图像
    corrected_image = image_hu.copy().astype(np.float32)
    
    # 在插值区域进行简单的线性插值
    # 这里使用一种简化的策略：用周围非金属区域的均值替代金属区域的值
    if np.any(metal_mask):
        # 获取金属区域周围非金属区域的均值
        surrounding_values = image_hu[interpolation_mask]
        if len(surrounding_values) > 0:
            mean_surrounding = np.mean(surrounding_values)
            # 用均值填充金属区域
            corrected_image[metal_mask.astype(bool)] = mean_surrounding
    
    return corrected_image

def process_single_mat_file(mat_filename):
    """
    处理单个.mat文件，生成LI校正图像
    """
    # 加载.mat文件
    mat_path = os.path.join(INPUT_MAT_DIR, mat_filename)
    try:
        data = sio.loadmat(mat_path)
    except Exception as e:
        print(f"  错误: 加载 {mat_filename} 失败: {e}")
        return None

    # 提取数据
    try:
        cbct_slice_hu = data['CBCT_slice_HU']  # 原始CBCT切片 (HU值)
        metal_mask = data['metal_mask']        # 金属Mask (0或1)
    except KeyError as e:
        print(f"  错误: {mat_filename} 中缺少必要字段: {e}")
        return None

    # 应用LI校正
    li_corrected_image = apply_simple_li_correction(cbct_slice_hu, metal_mask)
    
    # 更新数据字典
    data['li_corrected_image'] = li_corrected_image
    
    # 保存更新后的.mat文件（覆盖原文件）
    sio.savemat(mat_path, data, do_compression=True)
    
    return True

def batch_process():
    """
    批量处理所有.mat文件，添加LI校正图像
    """
    mat_files = [f for f in os.listdir(INPUT_MAT_DIR) if f.endswith('.mat')]
    if not mat_files:
        print(f"错误: 在 '{INPUT_MAT_DIR}' 中找不到任何 .mat 文件。")
        return

    print(f"发现 {len(mat_files)} 个.mat文件，开始添加LI校正图像...")
    
    success_count = 0
    fail_count = 0
    
    for i, mat_filename in enumerate(mat_files):
        print(f"--- 处理 ({i+1}/{len(mat_files)}): {mat_filename} ---")
        try:
            if process_single_mat_file(mat_filename):
                success_count += 1
                print(f"  成功添加LI校正图像: {mat_filename}")
            else:
                fail_count += 1
        except Exception as e:
            print(f"  发生严重错误: {e}")
            import traceback
            traceback.print_exc()
            fail_count += 1
            
    print("\n" + "="*50)
    print("批量处理完成！")
    print(f"  成功: {success_count} 个")
    print(f"  失败/跳过: {fail_count} 个")

if __name__ == '__main__':
    print("为金属伪影模拟数据生成LI校正图像")
    batch_process()