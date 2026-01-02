"""
基于观测到的dominant m/z重新计算精确元素组成
目标: 将ppm误差控制在±10 ppm以内
"""

import pandas as pd
import numpy as np
from itertools import product

# 加载提取的dominant m/z数据
results_df = pd.read_csv('../../../results/tables/hrms_dominant_peaks.csv')

# 元素同位素精确质量 (IUPAC 2016)
ELEMENTS = {
    'C': 12.000000,
    'H': 1.007825,
    'N': 14.003074,
    'O': 15.994915,
    'P': 30.973762,
    'S': 31.972071,
    'Cu': 62.929601,  # 酞菁蓝
    'Fe': 55.934942,  # 磁性组分
    'Si': 27.976927,  # 硅基添加剂
}


def calculate_mass(formula_dict):
    """计算分子式的精确质量"""
    mass = 0.0
    for element, count in formula_dict.items():
        mass += ELEMENTS[element] * count
    return mass


def calculate_rdbe(formula_dict):
    """计算不饱和度 (Ring and Double Bond Equivalents)"""
    C = formula_dict.get('C', 0)
    H = formula_dict.get('H', 0)
    N = formula_dict.get('N', 0)
    
    # RDBE = C - H/2 + N/2 + 1
    rdbe = C - H/2 + N/2 + 1
    return rdbe


def check_nitrogen_rule(formula_dict, observed_mass):
    """检查氮规则: 奇数质量应有奇数个氮"""
    N = formula_dict.get('N', 0)
    mass_is_odd = (int(round(observed_mass)) % 2) == 1
    n_is_odd = (N % 2) == 1
    
    return mass_is_odd == n_is_odd


def generate_formulas(target_mass, tolerance_ppm=10, max_atoms=None):
    """
    生成可能的分子式
    
    参数:
        target_mass: 目标质量
        tolerance_ppm: ppm容差
        max_atoms: 各元素最大原子数限制
    
    返回:
        list of dict: 候选分子式列表
    """
    if max_atoms is None:
        # 根据质量估算合理的原子数范围
        if target_mass < 100:
            max_atoms = {'C': 8, 'H': 20, 'N': 2, 'O': 3, 'P': 0, 'S': 0}
        elif target_mass < 200:
            max_atoms = {'C': 15, 'H': 30, 'N': 3, 'O': 5, 'P': 1, 'S': 1}
        elif target_mass < 300:
            max_atoms = {'C': 20, 'H': 40, 'N': 4, 'O': 6, 'P': 1, 'S': 2}
        elif target_mass < 500:
            max_atoms = {'C': 35, 'H': 70, 'N': 5, 'O': 8, 'P': 2, 'S': 2}
        else:  # 高质量区
            max_atoms = {'C': 50, 'H': 100, 'N': 5, 'O': 10, 'P': 2, 'S': 2}
    
    tolerance_da = target_mass * tolerance_ppm / 1e6
    mass_min = target_mass - tolerance_da
    mass_max = target_mass + tolerance_da
    
    candidates = []
    
    # 生成所有可能的组合 (限制搜索空间以提高效率)
    # 策略: 先估算C原子数，然后搜索其他元素
    c_min = max(0, int(target_mass / 15) - 5)  # 保守估计
    c_max = min(max_atoms['C'], int(target_mass / 12) + 5)
    
    for C in range(c_min, c_max + 1):
        base_mass = C * ELEMENTS['C']
        remaining_mass = target_mass - base_mass
        
        if remaining_mass < 0:
            continue
        
        # H的合理范围 (通常H数量在0.5C到3C之间)
        h_min = max(0, C // 2 - 2)
        h_max = min(max_atoms['H'], C * 3 + 10)
        
        for H in range(h_min, h_max + 1):
            for N in range(0, max_atoms['N'] + 1):
                for O in range(0, max_atoms['O'] + 1):
                    for P in range(0, max_atoms.get('P', 0) + 1):
                        for S in range(0, max_atoms.get('S', 0) + 1):
                            formula = {'C': C, 'H': H, 'N': N, 'O': O, 'P': P, 'S': S}
                            
                            # 移除零计数元素
                            formula = {k: v for k, v in formula.items() if v > 0}
                            
                            if not formula:
                                continue
                            
                            calc_mass = calculate_mass(formula)
                            
                            # 检查质量范围
                            if mass_min <= calc_mass <= mass_max:
                                ppm_error = (calc_mass - target_mass) / target_mass * 1e6
                                
                                # 检查RDBE
                                rdbe = calculate_rdbe(formula)
                                if rdbe < -0.5:  # RDBE应为正或零
                                    continue
                                
                                # 检查氮规则
                                if not check_nitrogen_rule(formula, target_mass):
                                    continue
                                
                                candidates.append({
                                    'formula': formula,
                                    'formula_str': format_formula(formula),
                                    'calc_mass': calc_mass,
                                    'ppm_error': ppm_error,
                                    'rdbe': rdbe
                                })
    
    # 按ppm误差排序
    candidates.sort(key=lambda x: abs(x['ppm_error']))
    
    return candidates


def format_formula(formula_dict):
    """格式化分子式为字符串"""
    # 按元素顺序排列: C, H, N, O, P, S, ...
    element_order = ['C', 'H', 'N', 'O', 'P', 'S', 'Cu', 'Fe', 'Si']
    
    parts = []
    for elem in element_order:
        if elem in formula_dict and formula_dict[elem] > 0:
            count = formula_dict[elem]
            if count == 1:
                parts.append(f"{elem}")
            else:
                # 使用下标数字
                subscript = ''.join([chr(0x2080 + int(d)) for d in str(count)])
                parts.append(f"{elem}{subscript}")
    
    return ''.join(parts) + '⁺'


def suggest_chemical_class(formula_dict, rdbe):
    """根据元素组成和RDBE推断可能的化学类别"""
    C = formula_dict.get('C', 0)
    H = formula_dict.get('H', 0)
    N = formula_dict.get('N', 0)
    O = formula_dict.get('O', 0)
    P = formula_dict.get('P', 0)
    S = formula_dict.get('S', 0)
    
    suggestions = []
    
    # 高N含量 → 季铵盐、胺类
    if N >= 2:
        suggestions.append("季铵类CCA或胺类添加剂")
    
    # 高O含量 → 酯类、醚类
    if O >= 4:
        suggestions.append("蜡酯/聚乙二醇/酯类")
    
    # 高RDBE → 芳香族化合物
    if rdbe >= 4:
        suggestions.append("芳香族化合物/多环结构")
    
    # 低H/C比 → 聚合物碎片
    if H / C < 1.5 and C > 10:
        suggestions.append("聚合物热解产物")
    
    # 高H/C比 → 脂肪族
    if H / C > 2.0:
        suggestions.append("脂肪族/烷基化合物")
    
    # 含P → 阻燃剂、增塑剂
    if P >= 1:
        suggestions.append("含磷添加剂/阻燃剂")
    
    # 含S → 颜料、硫化物
    if S >= 1:
        suggestions.append("含硫添加剂/颜料")
    
    if not suggestions:
        suggestions.append("未归属")
    
    return "; ".join(suggestions)


def process_all_features():
    """处理所有特征的元素组成搜索"""
    print("="*100)
    print("基于观测到的dominant m/z重新搜索精确元素组成")
    print("目标: ppm误差 < ±10 ppm")
    print("="*100)
    
    refined_results = []
    
    for idx, row in results_df.iterrows():
        binning_mz = row['binning_mz']
        dominant_mz = row['dominant_mz']
        shap_rank = row['shap_rank']
        
        if pd.isna(dominant_mz):
            print(f"\n跳过 m/z {binning_mz} (无有效峰)")
            continue
        
        print(f"\n{'='*100}")
        print(f"处理 m/z {binning_mz} (SHAP排名: {shap_rank})")
        print(f"观测到的dominant m/z: {dominant_mz:.4f}")
        print(f"{'='*100}")
        
        # 搜索候选分子式
        candidates = generate_formulas(dominant_mz, tolerance_ppm=10)
        
        print(f"\n找到 {len(candidates)} 个候选分子式 (ppm < ±10)")
        
        if candidates:
            # 显示前5个最佳候选
            print("\nTop 5 候选分子式:")
            for i, cand in enumerate(candidates[:5], 1):
                formula_str = cand['formula_str']
                calc_mass = cand['calc_mass']
                ppm = cand['ppm_error']
                rdbe = cand['rdbe']
                chem_class = suggest_chemical_class(cand['formula'], rdbe)
                
                print(f"{i}. {formula_str:25s} | 理论m/z: {calc_mass:.4f} | "
                      f"Δ: {ppm:+6.2f} ppm | RDBE: {rdbe:4.1f} | {chem_class}")
            
            # 选择最佳候选 (ppm误差最小的)
            best = candidates[0]
            
            refined_results.append({
                'binning_mz': binning_mz,
                'shap_rank': shap_rank,
                'dominant_mz': dominant_mz,
                'mz_std': row['mz_std'],
                'best_formula': best['formula_str'],
                'theoretical_mz': best['calc_mass'],
                'ppm_error': best['ppm_error'],
                'rdbe': best['rdbe'],
                'chemical_class': suggest_chemical_class(best['formula'], best['rdbe']),
                'peak_count': row['peak_count'],
                'total_intensity': row['total_intensity'],
                'alternative_formulas': '; '.join([c['formula_str'] for c in candidates[1:3]])
            })
        else:
            print("  ⚠️  未找到ppm < 10的候选分子式，放宽至±50 ppm")
            candidates_relaxed = generate_formulas(dominant_mz, tolerance_ppm=50)
            
            if candidates_relaxed:
                best = candidates_relaxed[0]
                print(f"  最佳候选 (relaxed): {best['formula_str']} | "
                      f"Δ: {best['ppm_error']:+.2f} ppm")
                
                refined_results.append({
                    'binning_mz': binning_mz,
                    'shap_rank': shap_rank,
                    'dominant_mz': dominant_mz,
                    'mz_std': row['mz_std'],
                    'best_formula': best['formula_str'],
                    'theoretical_mz': best['calc_mass'],
                    'ppm_error': best['ppm_error'],
                    'rdbe': best['rdbe'],
                    'chemical_class': suggest_chemical_class(best['formula'], best['rdbe']) + " (低置信度)",
                    'peak_count': row['peak_count'],
                    'total_intensity': row['total_intensity'],
                    'alternative_formulas': 'N/A'
                })
    
    # 保存结果
    refined_df = pd.DataFrame(refined_results)
    output_csv = '/Users/chenxh/kiro/analytical_chemistry/code/analysis/hrms_refined_attribution.csv'
    refined_df.to_csv(output_csv, index=False)
    
    print(f"\n{'='*100}")
    print("✅ 精确元素组成搜索完成")
    print(f"{'='*100}")
    print(f"结果已保存至: {output_csv}")
    
    return refined_df


if __name__ == '__main__':
    refined_df = process_all_features()
    
    # 生成审稿人友好的表格
    print("\n" + "="*100)
    print("Table S2 (Refined). High-Resolution Mass Spectrometric Data and Chemical Attribution")
    print("="*100)
    
    display_df = refined_df[[
        'binning_mz', 'shap_rank', 'dominant_mz', 'best_formula', 
        'theoretical_mz', 'ppm_error', 'rdbe', 'chemical_class'
    ]].copy()
    
    display_df['dominant_mz'] = display_df['dominant_mz'].apply(lambda x: f"{x:.4f}")
    display_df['theoretical_mz'] = display_df['theoretical_mz'].apply(lambda x: f"{x:.4f}")
    display_df['ppm_error'] = display_df['ppm_error'].apply(lambda x: f"{x:+.2f}")
    display_df['rdbe'] = display_df['rdbe'].apply(lambda x: f"{x:.1f}")
    
    display_df.columns = [
        'Binning m/z', 'SHAP Rank', 'Observed m/z', 'Formula', 
        'Theoretical m/z', 'Δ (ppm)', 'RDBE', 'Chemical Class'
    ]
    
    print("\n" + display_df.to_string(index=False))
    
    print("\n" + "="*100)
    print("统计摘要:")
    print("="*100)
    ppm_errors = refined_df['ppm_error'].abs()
    print(f"ppm误差范围: {ppm_errors.min():.2f} - {ppm_errors.max():.2f}")
    print(f"ppm误差中位数: {ppm_errors.median():.2f}")
    print(f"ppm < 10的特征数: {(ppm_errors < 10).sum()} / {len(refined_df)}")
