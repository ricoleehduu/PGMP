"""
将金属伪影模拟数据转换为RISE-MAR格式

输入：
- 金属伪影模拟切片和Mat格式文件 (Slice Pair Mental (CBCT, 金属Mask）牙齿FDI编号，牙齿Mask))

输出：
- png格式（保留正常HU值）的 metal_img, li_img, gt_img, metal_mask
- 包含路径的json文件，格式如下：
    "case_001": {  
        "metal_img": "path/to/artifact_affected_image",
        "li_img": "path/to/LI_corrected_image",
        "gt_img": "path/to/artifact_free_ground_truth",
        "metal_mask": "path/to/metal_mask",
        "root_dir": "optional/path/prefix" 
    }
"""

import os
import numpy as np
import scipy.io as sio
import json
from PIL import Image
import yaml

# 加载配置文件
with open('config.yaml', 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

# 路径设置
INPUT_MAT_DIR = config['data_paths']['mat_dataset']
OUTPUT_RISEMAR_DIR = r'D:\work\2025-03-20\files\3D_CBCT_wo_artifact\risemar_format'
OUTPUT_IMAGES_DIR = os.path.join(OUTPUT_RISEMAR_DIR, 'images')
OUTPUT_MASKS_DIR = os.path.join(OUTPUT_RISEMAR_DIR, 'masks')
OUTPUT_META_DIR = os.path.join(OUTPUT_RISEMAR_DIR, 'meta')

# 创建输出目录
os.makedirs(OUTPUT_IMAGES_DIR, exist_ok=True)
os.makedirs(OUTPUT_MASKS_DIR, exist_ok=True)
os.makedirs(OUTPUT_META_DIR, exist_ok=True)

# HU值范围
HU_WINDOW_MIN = config['image_processing']['hu_window_min']
HU_WINDOW_MAX = config['image_processing']['hu_window_max']

def hu_to_8bit_png(hu_image):
    """
    将HU值图像转换为8位PNG格式
    """
    # 裁剪到显示范围
    hu_image = np.clip(hu_image, HU_WINDOW_MIN, HU_WINDOW_MAX)
    # 归一化到0-255
    normalized = ((hu_image - HU_WINDOW_MIN) / (HU_WINDOW_MAX - HU_WINDOW_MIN) * 255).astype(np.uint8)
    return normalized

def convert_mat_to_risemar_format(mat_filename):
    """
    将单个.mat文件转换为RISE-MAR格式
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
        # 尝试获取LI校正图像，如果不存在则使用原始图像
        if 'li_corrected_image' in data:
            li_image = data['li_corrected_image']
        else:
            li_image = cbct_slice_hu.copy()
            print(f"  警告: {mat_filename} 中未找到LI校正图像，使用原始图像代替")
    except KeyError as e:
        print(f"  错误: {mat_filename} 中缺少必要字段: {e}")
        return None

    # 生成文件名前缀
    case_name = mat_filename.replace('.mat', '')
    
    # 保存图像
    # 1. 金属伪影图像 (metal_img)
    metal_img_array = hu_to_8bit_png(cbct_slice_hu)
    metal_img = Image.fromarray(metal_img_array, mode='L')
    metal_img_path = os.path.join(OUTPUT_IMAGES_DIR, f"{case_name}_metal.png")
    metal_img.save(metal_img_path)
    
    # 2. LI校正图像 (li_img)
    li_img_array = hu_to_8bit_png(li_image)
    li_img = Image.fromarray(li_img_array, mode='L')
    li_img_path = os.path.join(OUTPUT_IMAGES_DIR, f"{case_name}_li.png")
    li_img.save(li_img_path)
    
    # 3. 无伪影图像 (gt_img) - 暂时用原始图像代替
    gt_img_array = hu_to_8bit_png(cbct_slice_hu)
    gt_img = Image.fromarray(gt_img_array, mode='L')
    gt_img_path = os.path.join(OUTPUT_IMAGES_DIR, f"{case_name}_gt.png")
    gt_img.save(gt_img_path)
    
    # 4. 金属Mask (metal_mask)
    metal_mask_array = (metal_mask * 255).astype(np.uint8)  # 转换为0-255范围
    metal_mask_img = Image.fromarray(metal_mask_array, mode='L')
    metal_mask_path = os.path.join(OUTPUT_MASKS_DIR, f"{case_name}_mask.png")
    metal_mask_img.save(metal_mask_path)
    
    # 构建元数据条目
    metadata_entry = {
        case_name: {
            "metal_img": metal_img_path,
            "li_img": li_img_path,
            "gt_img": gt_img_path,
            "metal_mask": metal_mask_path,
            "root_dir": OUTPUT_RISEMAR_DIR
        }
    }
    
    return metadata_entry

def batch_convert():
    """
    批量转换所有.mat文件为RISE-MAR格式
    """
    mat_files = [f for f in os.listdir(INPUT_MAT_DIR) if f.endswith('.mat')]
    if not mat_files:
        print(f"错误: 在 '{INPUT_MAT_DIR}' 中找不到任何 .mat 文件。")
        return

    print(f"发现 {len(mat_files)} 个.mat文件，开始转换为RISE-MAR格式...")
    
    metadata = {}
    success_count = 0
    fail_count = 0
    
    for i, mat_filename in enumerate(mat_files):
        print(f"--- 处理 ({i+1}/{len(mat_files)}): {mat_filename} ---")
        try:
            entry = convert_mat_to_risemar_format(mat_filename)
            if entry:
                metadata.update(entry)
                success_count += 1
                print(f"  成功转换: {mat_filename}")
            else:
                fail_count += 1
        except Exception as e:
            print(f"  发生严重错误: {e}")
            import traceback
            traceback.print_exc()
            fail_count += 1
            
    # 保存元数据
    meta_file_path = os.path.join(OUTPUT_META_DIR, 'paired_simulation.json')
    with open(meta_file_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print("\n" + "="*50)
    print("批量转换完成！")
    print(f"  成功: {success_count} 个")
    print(f"  失败/跳过: {fail_count} 个")
    print(f"  图像已保存至: {OUTPUT_IMAGES_DIR}")
    print(f"  Mask已保存至: {OUTPUT_MASKS_DIR}")
    print(f"  元数据已保存至: {meta_file_path}")

if __name__ == '__main__':
    print("金属伪影模拟数据转换为RISE-MAR格式工具")
    batch_convert()