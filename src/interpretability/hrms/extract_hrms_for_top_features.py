"""
提取Top SHAP特征的高分辨率m/z值
从原始mzML文件中提取指定binning特征对应的dominant peak
"""

import numpy as np
import pandas as pd
import pymzml
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# 配置
MZML_DIR = Path('/Volumes/samsung_T5/zyw/MS')
TOLERANCE = 0.05  # ±0.05 Da窗口

# Top 9关键特征 (从binning后的特征名提取)
TARGET_FEATURES = [
    {'binning_mz': 265.0, 'feature_name': 'mz_265.0000_mean', 'shap_rank': 1},
    {'binning_mz': 647.5, 'feature_name': 'mz_647.5000_mean', 'shap_rank': 2},
    {'binning_mz': 647.4, 'feature_name': 'mz_647.4000_mean', 'shap_rank': 3},
    {'binning_mz': 206.0, 'feature_name': 'mz_206.0000_mean', 'shap_rank': 4},
    {'binning_mz': 202.2, 'feature_name': 'mz_202.2000_mean', 'shap_rank': 5},
    {'binning_mz': 300.9, 'feature_name': 'mz_300.9000_mean', 'shap_rank': 236},
    {'binning_mz': 279.0, 'feature_name': 'mz_279.0000_mean', 'shap_rank': None},
    {'binning_mz': 217.0, 'feature_name': 'mz_217.0000_mean', 'shap_rank': 299},
    {'binning_mz': 188.2, 'feature_name': 'mz_188.2000_mean', 'shap_rank': 61},
]


def extract_peaks_in_window(mzml_file, target_mz, tolerance=0.05):
    """
    从单个mzML文件中提取指定m/z窗口内的所有峰
    
    参数:
        mzml_file: mzML文件路径
        target_mz: 目标m/z (binning中心)
        tolerance: 窗口半宽 (±tolerance Da)
    
    返回:
        list of dict: [{'mz': 265.0156, 'intensity': 5000}, ...]
    """
    peaks_in_window = []
    
    try:
        run = pymzml.run.Reader(str(mzml_file))
        
        mz_min = target_mz - tolerance
        mz_max = target_mz + tolerance
        
        for spec in run:
            if spec.ms_level == 1 and len(spec.mz) > 0:
                # 找到窗口内的峰
                mask = (spec.mz >= mz_min) & (spec.mz <= mz_max)
                
                if np.any(mask):
                    mz_in_window = spec.mz[mask]
                    intensity_in_window = spec.i[mask]
                    
                    for mz, intensity in zip(mz_in_window, intensity_in_window):
                        if intensity > 0:  # 过滤零强度
                            peaks_in_window.append({
                                'mz': mz,
                                'intensity': intensity
                            })
        
        return peaks_in_window
        
    except Exception as e:
        print(f"  ⚠️  读取文件失败 {mzml_file.name}: {e}")
        return []


def find_dominant_peak(all_peaks, n_bins=100):
    """
    从窗口内的所有峰中找到dominant peak
    
    策略:
        1. 将窗口划分为n_bins个小bin
        2. 计算每个小bin的累积强度
        3. 选择累积强度最高的bin的加权平均m/z作为dominant peak
    
    参数:
        all_peaks: list of dict with 'mz' and 'intensity'
        n_bins: 细分bin数量
    
    返回:
        dict: {'dominant_mz': float, 'std': float, 'count': int, 'total_intensity': float}
    """
    if not all_peaks:
        return None
    
    mz_values = np.array([p['mz'] for p in all_peaks])
    intensities = np.array([p['intensity'] for p in all_peaks])
    
    # 方法1: 直接加权平均 (简单但可能受噪声影响)
    weighted_mean_mz = np.average(mz_values, weights=intensities)
    
    # 方法2: 找到最密集的区域
    mz_min, mz_max = mz_values.min(), mz_values.max()
    
    if mz_max - mz_min < 1e-6:  # 所有峰基本在同一位置
        return {
            'dominant_mz': weighted_mean_mz,
            'std': 0.0,
            'count': len(mz_values),
            'total_intensity': intensities.sum(),
            'method': 'single_peak'
        }
    
    # 创建直方图
    hist, bin_edges = np.histogram(mz_values, bins=min(n_bins, len(mz_values)//5 + 1), 
                                    weights=intensities)
    
    # 找到强度最高的bin
    max_bin_idx = np.argmax(hist)
    bin_center = (bin_edges[max_bin_idx] + bin_edges[max_bin_idx + 1]) / 2
    
    # 在该bin附近的峰计算加权平均
    bin_width = (bin_edges[1] - bin_edges[0]) * 2  # 扩大到2倍bin宽度
    mask = np.abs(mz_values - bin_center) <= bin_width
    
    if np.any(mask):
        dominant_mz = np.average(mz_values[mask], weights=intensities[mask])
        dominant_std = np.sqrt(np.average((mz_values[mask] - dominant_mz)**2, 
                                          weights=intensities[mask]))
    else:
        dominant_mz = weighted_mean_mz
        dominant_std = np.std(mz_values)
    
    return {
        'dominant_mz': dominant_mz,
        'std': dominant_std,
        'count': len(mz_values),
        'total_intensity': intensities.sum(),
        'method': 'histogram_binning'
    }


def process_all_features(mzml_files, target_features, max_files=None):
    """
    处理所有目标特征
    
    参数:
        mzml_files: mzML文件列表
        target_features: 目标特征列表
        max_files: 最多处理的文件数 (None表示全部)
    
    返回:
        DataFrame: 提取结果
    """
    results = []
    
    if max_files:
        mzml_files = mzml_files[:max_files]
    
    for feature in target_features:
        target_mz = feature['binning_mz']
        print(f"\n{'='*80}")
        print(f"处理特征: {feature['feature_name']} (binning m/z = {target_mz})")
        print(f"SHAP排名: {feature['shap_rank']}")
        print(f"{'='*80}")
        
        all_peaks = []
        
        # 从所有样本中提取峰
        for mzml_file in tqdm(mzml_files, desc=f"扫描m/z {target_mz}"):
            peaks = extract_peaks_in_window(mzml_file, target_mz, TOLERANCE)
            all_peaks.extend(peaks)
        
        print(f"  共提取到 {len(all_peaks)} 个峰")
        
        if all_peaks:
            # 找到dominant peak
            dominant = find_dominant_peak(all_peaks)
            
            if dominant:
                print(f"  ✅ Dominant m/z: {dominant['dominant_mz']:.4f} ± {dominant['std']:.4f}")
                print(f"     峰数量: {dominant['count']}, 累积强度: {dominant['total_intensity']:.0f}")
                print(f"     方法: {dominant['method']}")
                
                results.append({
                    'binning_feature': feature['feature_name'],
                    'binning_mz': target_mz,
                    'shap_rank': feature['shap_rank'],
                    'dominant_mz': dominant['dominant_mz'],
                    'mz_std': dominant['std'],
                    'peak_count': dominant['count'],
                    'total_intensity': dominant['total_intensity'],
                    'extraction_method': dominant['method']
                })
        else:
            print(f"  ⚠️  未在该窗口找到任何峰")
            results.append({
                'binning_feature': feature['feature_name'],
                'binning_mz': target_mz,
                'shap_rank': feature['shap_rank'],
                'dominant_mz': None,
                'mz_std': None,
                'peak_count': 0,
                'total_intensity': 0,
                'extraction_method': 'no_peaks_found'
            })
    
    return pd.DataFrame(results)


def main():
    """主函数"""
    print("=" * 80)
    print("提取Top SHAP特征的高分辨率m/z值")
    print("=" * 80)
    
    # 获取所有mzML文件
    mzml_files = sorted(MZML_DIR.glob('*.mzML'))
    print(f"\n找到 {len(mzml_files)} 个mzML文件")
    
    if not mzml_files:
        print("错误: 未找到mzML文件")
        return
    
    # 询问是否使用子集进行测试
    print("\n是否使用子集测试? (建议先用50个文件测试)")
    print("1. 使用前50个文件 (快速测试, ~5分钟)")
    print("2. 使用所有文件 (完整分析, ~30-60分钟)")
    
    choice = input("请选择 (1/2, 默认1): ").strip() or '1'
    
    if choice == '1':
        max_files = 50
        print(f"\n使用前{max_files}个文件进行测试")
    else:
        max_files = None
        print(f"\n使用全部{len(mzml_files)}个文件进行分析")
    
    # 处理所有特征
    results_df = process_all_features(mzml_files, TARGET_FEATURES, max_files)
    
    # 保存结果
    output_csv = '/Users/chenxh/kiro/analytical_chemistry/code/analysis/hrms_dominant_peaks.csv'
    results_df.to_csv(output_csv, index=False)
    
    print(f"\n{'='*80}")
    print("✅ 提取完成")
    print(f"{'='*80}")
    print(f"结果已保存至: {output_csv}")
    
    # 显示结果摘要
    print("\n结果摘要:")
    print(results_df[['binning_mz', 'shap_rank', 'dominant_mz', 'mz_std', 'peak_count']].to_string(index=False))
    
    return results_df


if __name__ == '__main__':
    results = main()
