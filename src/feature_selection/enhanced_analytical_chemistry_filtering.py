"""
分析化学特征过滤系统 - 增强版
基于化学先验知识的两步过滤策略：
1. 存在性过滤 (Presence Filtering) - 80%阈值
2. 稳定性过滤 (Stability Filtering) - CV<30%阈值

目标：将ICC从0.534提升到0.8-0.9+范围
"""

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from sklearn.feature_selection import f_classif
import warnings
warnings.filterwarnings('ignore')

def load_and_prepare_data():
    """加载并准备数据"""
    print("正在加载数据...")
    
    # 尝试加载预处理的数据
    import joblib
    
    try:
        # 加载预处理的数据
        X = joblib.load('../../github_final/internal_test/hierarchical_matrix.joblib')
        metadata_df = pd.read_pickle('../../github_final/internal_test/hierarchical_metadata.pkl')
        
        print(f"成功加载预处理数据")
        print(f"原始数据形状: {X.shape}")
        
        # 从metadata中提取标签信息
        # 解析label字段获取品牌和型号信息
        labels = metadata_df['label'].values
        brands = []
        models = []
        
        for label in labels:
            parts = label.split('-')
            if len(parts) >= 2:
                brands.append(parts[0])
                models.append(parts[1])
            else:
                brands.append('UNKNOWN')
                models.append('UNKNOWN')
        
        y_brand = np.array(brands)
        y_type = np.array(models)
        
        # 生成特征名称
        feature_cols = [f'mz_{i}' for i in range(X.shape[1])]
        
        print(f"特征数量: {len(feature_cols)}")
        print(f"样本数量: {X.shape[0]}")
        print(f"品牌类别: {np.unique(y_brand)}")
        print(f"型号类别: {np.unique(y_type)}")
        
        # 创建数据框用于兼容性
        data = pd.DataFrame(X, columns=feature_cols)
        data['Brand'] = y_brand
        data['Type'] = y_type
        
        return X, y_brand, y_type, feature_cols, data
        
    except Exception as e:
        print(f"加载预处理数据失败: {e}")
        print("尝试加载原始数据...")
        
        # 回退到原始数据加载方法
        data = pd.read_csv('.kiro/specs/gui-enhancement/gemini-toner-DART/Analysis-toner', sep='\t')
        print(f"原始数据形状: {data.shape}")
        
        # 分离特征和标签
        feature_cols = [col for col in data.columns if col not in ['Brand', 'Type']]
        X = data[feature_cols].values
        y_brand = data['Brand'].values
        y_type = data['Type'].values
        
        print(f"特征数量: {len(feature_cols)}")
        print(f"样本数量: {X.shape[0]}")
        print(f"品牌类别: {np.unique(y_brand)}")
        print(f"型号类别: {np.unique(y_type)}")
        
        return X, y_brand, y_type, feature_cols, data

def presence_filtering(X, presence_threshold=0.8):
    """
    第一步：存在性过滤 (Presence Filtering)
    
    理论基础：
    - 一个化学成分如果是配方的稳定组成部分，应该在绝大多数该配方样品中被检测到
    - 剔除随机出现的背景噪音和污染物离子
    
    操作：保留在超过80%样本中都出现（非零）的特征
    """
    print(f"\n=== 第一步：存在性过滤 (阈值: {presence_threshold*100}%) ===")
    
    # 计算每个特征的非零比例
    non_zero_ratios = np.mean(X != 0, axis=0)
    
    # 选择满足存在性要求的特征
    presence_mask = non_zero_ratios >= presence_threshold
    
    print(f"原始特征数量: {X.shape[1]}")
    print(f"通过存在性过滤的特征数量: {np.sum(presence_mask)}")
    print(f"过滤掉的特征数量: {X.shape[1] - np.sum(presence_mask)}")
    print(f"保留比例: {np.sum(presence_mask)/X.shape[1]*100:.1f}%")
    
    # 统计存在性分布
    print(f"\n存在性统计:")
    print(f"  最小存在比例: {np.min(non_zero_ratios)*100:.1f}%")
    print(f"  最大存在比例: {np.max(non_zero_ratios)*100:.1f}%")
    print(f"  平均存在比例: {np.mean(non_zero_ratios)*100:.1f}%")
    print(f"  中位数存在比例: {np.median(non_zero_ratios)*100:.1f}%")
    
    return presence_mask, non_zero_ratios

def stability_filtering(X_filtered, y_labels, stability_threshold=0.3):
    """
    第二步：稳定性过滤 (Stability Filtering / CV-based Filtering)
    
    理论基础：
    - 稳定存在的信号强度在同一配方的不同样品中应该相对一致
    - 直接对应分析方法的"精密度"要求
    - 远低于原始1741%的极端CV值
    
    操作：保留在每个类别内平均CV都低于30%的特征
    """
    print(f"\n=== 第二步：稳定性过滤 (CV阈值: {stability_threshold*100}%) ===")
    
    unique_labels = np.unique(y_labels)
    n_features = X_filtered.shape[1]
    
    # 计算每个特征在每个类别内的CV
    cv_matrix = np.zeros((len(unique_labels), n_features))
    
    for i, label in enumerate(unique_labels):
        label_mask = y_labels == label
        label_data = X_filtered[label_mask]
        
        print(f"处理类别 {label}: {np.sum(label_mask)} 个样本")
        
        # 只对非零值计算CV
        for j in range(n_features):
            feature_values = label_data[:, j]
            non_zero_values = feature_values[feature_values > 0]
            
            if len(non_zero_values) > 1:
                mean_val = np.mean(non_zero_values)
                std_val = np.std(non_zero_values)
                cv = std_val / mean_val if mean_val > 0 else np.inf
                cv_matrix[i, j] = cv
            else:
                cv_matrix[i, j] = np.inf  # 如果样本太少，设为无穷大
    
    # 计算每个特征的平均CV (忽略无穷大值)
    mean_cv_per_feature = np.zeros(n_features)
    for j in range(n_features):
        finite_cvs = cv_matrix[:, j][np.isfinite(cv_matrix[:, j])]
        if len(finite_cvs) > 0:
            mean_cv_per_feature[j] = np.mean(finite_cvs)
        else:
            mean_cv_per_feature[j] = np.inf
    
    # 选择满足稳定性要求的特征
    stability_mask = mean_cv_per_feature <= stability_threshold
    
    print(f"通过存在性过滤的特征数量: {n_features}")
    print(f"通过稳定性过滤的特征数量: {np.sum(stability_mask)}")
    print(f"过滤掉的特征数量: {n_features - np.sum(stability_mask)}")
    print(f"最终保留比例: {np.sum(stability_mask)/n_features*100:.1f}%")
    
    # 统计CV分布
    finite_cvs = mean_cv_per_feature[np.isfinite(mean_cv_per_feature)]
    if len(finite_cvs) > 0:
        print(f"\nCV统计 (有限值):")
        print(f"  最小CV: {np.min(finite_cvs)*100:.1f}%")
        print(f"  最大CV: {np.max(finite_cvs)*100:.1f}%")
        print(f"  平均CV: {np.mean(finite_cvs)*100:.1f}%")
        print(f"  中位数CV: {np.median(finite_cvs)*100:.1f}%")
        print(f"  CV < 30%的特征比例: {np.sum(finite_cvs <= 0.3)/len(finite_cvs)*100:.1f}%")
    
    return stability_mask, mean_cv_per_feature, cv_matrix

def calculate_icc_improvement(X_original, X_filtered, y_labels):
    """计算过滤前后的ICC改善"""
    from scipy.stats import pearsonr
    
    def calculate_average_icc(X, y):
        """计算平均类内相关系数"""
        unique_labels = np.unique(y)
        all_correlations = []
        
        for label in unique_labels:
            label_mask = y == label
            label_data = X[label_mask]
            
            if label_data.shape[0] > 1:
                # 计算该类别内所有样本对的相关系数
                correlations = []
                for i in range(label_data.shape[0]):
                    for j in range(i+1, label_data.shape[0]):
                        # 只使用非零特征计算相关性
                        mask_i = label_data[i] > 0
                        mask_j = label_data[j] > 0
                        common_mask = mask_i & mask_j
                        
                        if np.sum(common_mask) > 10:  # 至少10个共同特征
                            corr, _ = pearsonr(label_data[i][common_mask], 
                                             label_data[j][common_mask])
                            if not np.isnan(corr):
                                correlations.append(corr)
                
                if correlations:
                    all_correlations.extend(correlations)
        
        return np.mean(all_correlations) if all_correlations else 0
    
    icc_original = calculate_average_icc(X_original, y_labels)
    icc_filtered = calculate_average_icc(X_filtered, y_labels)
    
    print(f"\n=== ICC改善分析 ===")
    print(f"原始数据ICC: {icc_original:.3f}")
    print(f"过滤后ICC: {icc_filtered:.3f}")
    print(f"ICC改善: {icc_filtered - icc_original:.3f}")
    if abs(icc_original) > 0.001:
        print(f"相对改善: {(icc_filtered - icc_original)/abs(icc_original)*100:.1f}%")
    
    # 验证是否达到预期目标
    if icc_filtered >= 0.8:
        print(f"✅ 成功达到预期目标 (ICC ≥ 0.8)!")
    elif icc_filtered >= 0.7:
        print(f"⚠️  接近预期目标 (ICC = {icc_filtered:.3f})")
    else:
        print(f"❌ 未达到预期目标，需要调整过滤参数")
    
    return icc_original, icc_filtered

def calculate_cv_improvement(X_original, X_filtered, y_labels):
    """计算过滤前后的CV改善"""
    def calculate_average_cv(X, y):
        """计算平均类内CV"""
        unique_labels = np.unique(y)
        all_cvs = []
        
        for label in unique_labels:
            label_mask = y == label
            label_data = X[label_mask]
            
            for j in range(X.shape[1]):
                feature_values = label_data[:, j]
                non_zero_values = feature_values[feature_values > 0]
                
                if len(non_zero_values) > 1:
                    mean_val = np.mean(non_zero_values)
                    std_val = np.std(non_zero_values)
                    cv = std_val / mean_val if mean_val > 0 else 0
                    if cv < 10:  # 排除极端值
                        all_cvs.append(cv)
        
        return np.mean(all_cvs) if all_cvs else 0
    
    cv_original = calculate_average_cv(X_original, y_labels)
    cv_filtered = calculate_average_cv(X_filtered, y_labels)
    
    print(f"\n=== CV改善分析 ===")
    print(f"原始数据平均CV: {cv_original*100:.1f}%")
    print(f"过滤后平均CV: {cv_filtered*100:.1f}%")
    print(f"CV改善: {(cv_original - cv_filtered)*100:.1f}%")
    
    # 验证是否达到预期目标
    if cv_filtered <= 0.25:
        print(f"✅ 成功达到预期目标 (CV ≤ 25%)!")
    elif cv_filtered <= 0.35:
        print(f"⚠️  接近预期目标 (CV = {cv_filtered*100:.1f}%)")
    else:
        print(f"❌ 未达到预期目标，需要调整过滤参数")
    
    return cv_original, cv_filtered

def visualize_filtering_results(non_zero_ratios, mean_cv_per_feature, presence_mask, stability_mask):
    """可视化过滤结果"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. 存在性分布
    axes[0, 0].hist(non_zero_ratios, bins=50, alpha=0.7, color='blue', edgecolor='black')
    axes[0, 0].axvline(0.8, color='red', linestyle='--', linewidth=2, label='Threshold (80%)')
    axes[0, 0].set_xlabel('Feature Presence Ratio')
    axes[0, 0].set_ylabel('Number of Features')
    axes[0, 0].set_title('Feature Presence Distribution')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. CV分布
    finite_cvs = mean_cv_per_feature[np.isfinite(mean_cv_per_feature)]
    if len(finite_cvs) > 0:
        # 限制CV显示范围以便更好观察
        display_cvs = finite_cvs[finite_cvs <= 2.0]  # 只显示CV <= 200%
        axes[0, 1].hist(display_cvs, bins=50, alpha=0.7, color='green', edgecolor='black')
        axes[0, 1].axvline(0.3, color='red', linestyle='--', linewidth=2, label='Threshold (30%)')
        axes[0, 1].set_xlabel('Average Coefficient of Variation (CV)')
        axes[0, 1].set_ylabel('Number of Features')
        axes[0, 1].set_title(f'Feature Stability Distribution (CV≤200%, Total: {len(finite_cvs)})')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 过滤步骤统计
    filter_stats = [
        len(non_zero_ratios),  # 原始特征
        np.sum(presence_mask),  # 通过存在性过滤
        np.sum(stability_mask)   # 通过稳定性过滤
    ]
    filter_labels = ['Original Features', 'After Presence Filter', 'After Stability Filter']
    colors = ['gray', 'blue', 'green']
    
    bars = axes[1, 0].bar(filter_labels, filter_stats, color=colors, edgecolor='black')
    axes[1, 0].set_ylabel('Number of Features')
    axes[1, 0].set_title('Feature Filtering Pipeline')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 添加数值标签
    for i, (bar, v) in enumerate(zip(bars, filter_stats)):
        height = bar.get_height()
        axes[1, 0].text(bar.get_x() + bar.get_width()/2., height + max(filter_stats)*0.01,
                       f'{v}\n({v/filter_stats[0]*100:.1f}%)', 
                       ha='center', va='bottom', fontweight='bold')
    
    # 4. 存在性vs稳定性散点图
    if len(finite_cvs) > 0:
        # 获取通过存在性过滤的特征的CV值
        presence_indices = np.where(presence_mask)[0]
        filtered_cv_for_scatter = []
        filtered_presence_for_scatter = []
        colors_for_scatter = []
        
        for i, idx in enumerate(presence_indices):
            if i < len(mean_cv_per_feature) and np.isfinite(mean_cv_per_feature[i]):
                cv_val = mean_cv_per_feature[i]
                if cv_val <= 2.0:  # 只显示合理范围的CV
                    filtered_cv_for_scatter.append(cv_val)
                    filtered_presence_for_scatter.append(non_zero_ratios[idx])
                    colors_for_scatter.append('green' if cv_val <= 0.3 else 'red')
        
        if filtered_cv_for_scatter:
            axes[1, 1].scatter(filtered_presence_for_scatter, filtered_cv_for_scatter, 
                             c=colors_for_scatter, alpha=0.6, s=30, edgecolors='black', linewidth=0.5)
            axes[1, 1].axhline(0.3, color='red', linestyle='--', linewidth=2, label='CV Threshold (30%)')
            axes[1, 1].axvline(0.8, color='blue', linestyle='--', linewidth=2, label='Presence Threshold (80%)')
            axes[1, 1].set_xlabel('Presence Ratio')
            axes[1, 1].set_ylabel('Average CV')
            axes[1, 1].set_title('Presence vs Stability')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('analytical_chemistry_filtering_results.png', dpi=300, bbox_inches='tight')
    plt.show()

def identify_top_discriminative_features(X_filtered, y_labels, feature_names, top_n=20):
    """识别最具区分度的特征用于化学归属"""
    print(f"\n=== 识别最具区分度的特征 (Top {top_n}) ===")
    
    # 计算F统计量
    f_scores, p_values = f_classif(X_filtered, y_labels)
    
    # 排序并选择top特征
    top_indices = np.argsort(f_scores)[::-1][:top_n]
    
    print("最具区分度的特征 (按F-score排序):")
    print("排名\t特征名\t\tF-score\t\tp-value")
    print("-" * 60)
    
    top_features_info = []
    for i, idx in enumerate(top_indices):
        feature_name = feature_names[idx]
        f_score = f_scores[idx]
        p_value = p_values[idx]
        
        print(f"{i+1:2d}\t{feature_name:15s}\t{f_score:8.2f}\t{p_value:.2e}")
        
        # 尝试解析m/z值进行化学归属
        try:
            mz_value = float(feature_name.replace('X', '').replace('_', '.'))
            chemical_hypothesis = suggest_chemical_identity(mz_value)
            top_features_info.append({
                'rank': i+1,
                'feature': feature_name,
                'mz': mz_value,
                'f_score': f_score,
                'p_value': p_value,
                'chemical_hypothesis': chemical_hypothesis
            })
        except:
            top_features_info.append({
                'rank': i+1,
                'feature': feature_name,
                'mz': None,
                'f_score': f_score,
                'p_value': p_value,
                'chemical_hypothesis': "无法解析m/z值"
            })
    
    return top_features_info

def suggest_chemical_identity(mz_value):
    """基于m/z值提出化学归属假说"""
    # 常见的碳粉化学成分m/z范围
    chemical_ranges = {
        "聚合物单体": [(50, 150), "可能的聚合物单体或其片段"],
        "电荷控制剂": [(200, 400), "可能的电荷控制剂化合物"],
        "蜡类添加剂": [(250, 500), "可能的蜡类或脂肪酸添加剂"],
        "颜料/染料": [(300, 800), "可能的有机颜料或染料分子"],
        "聚合物片段": [(100, 300), "可能的聚合物降解片段"],
        "添加剂": [(150, 600), "可能的功能性添加剂"]
    }
    
    suggestions = []
    for category, (min_mz, max_mz), description in [(k, v[0], v[1]) for k, v in chemical_ranges.items()]:
        if min_mz <= mz_value <= max_mz:
            suggestions.append(f"{category}: {description}")
    
    if not suggestions:
        if mz_value < 50:
            return "可能的小分子片段或背景离子"
        elif mz_value > 800:
            return "可能的大分子聚合物或聚集体"
        else:
            return "未知化学成分，需要MS/MS确认"
    
    return "; ".join(suggestions)

def main():
    """主函数"""
    print("=== 分析化学特征过滤系统 ===")
    print("目标：通过化学先验知识驱动的过滤，将ICC从0.534提升到0.8-0.9+")
    
    # 1. 加载数据
    X, y_brand, y_type, feature_cols, data = load_and_prepare_data()
    
    # 2. 第一步：存在性过滤 (80%阈值)
    presence_mask, non_zero_ratios = presence_filtering(X, presence_threshold=0.8)
    X_after_presence = X[:, presence_mask]
    features_after_presence = [feature_cols[i] for i in range(len(feature_cols)) if presence_mask[i]]
    
    # 3. 第二步：稳定性过滤 (CV<30%阈值，使用品牌作为类别)
    stability_mask, mean_cv_per_feature, cv_matrix = stability_filtering(
        X_after_presence, y_brand, stability_threshold=0.3
    )
    X_final = X_after_presence[:, stability_mask]
    final_feature_names = [features_after_presence[i] for i in range(len(features_after_presence)) if stability_mask[i]]
    
    # 4. 计算ICC改善
    icc_original, icc_filtered = calculate_icc_improvement(X, X_final, y_brand)
    
    # 5. 计算CV改善
    cv_original, cv_filtered = calculate_cv_improvement(X, X_final, y_brand)
    
    # 6. 可视化结果
    visualize_filtering_results(non_zero_ratios, mean_cv_per_feature, presence_mask, stability_mask)
    
    # 7. 识别最具区分度的特征
    top_features = identify_top_discriminative_features(X_final, y_brand, final_feature_names, top_n=20)
    
    # 8. 保存结果
    # 创建过滤后的数据集
    filtered_data = pd.DataFrame(X_final, columns=final_feature_names)
    filtered_data['Brand'] = y_brand
    filtered_data['Type'] = y_type
    filtered_data.to_csv('filtered_high_quality_features.csv', index=False)
    
    # 保存详细的过滤报告
    with open('analytical_chemistry_filtering_report.txt', 'w', encoding='utf-8') as f:
        f.write("=== 分析化学特征过滤报告 ===\n\n")
        f.write("## 过滤策略\n")
        f.write("基于分析化学先验知识的两步过滤策略：\n")
        f.write("1. 存在性过滤：保留在80%以上样本中出现的特征\n")
        f.write("2. 稳定性过滤：保留类内平均CV<30%的特征\n\n")
        
        f.write("## 过滤结果统计\n")
        f.write(f"原始特征数量: {X.shape[1]}\n")
        f.write(f"存在性过滤后: {np.sum(presence_mask)} ({np.sum(presence_mask)/X.shape[1]*100:.1f}%)\n")
        f.write(f"稳定性过滤后: {np.sum(stability_mask)} ({np.sum(stability_mask)/np.sum(presence_mask)*100:.1f}%)\n")
        f.write(f"最终保留特征: {X_final.shape[1]}\n")
        f.write(f"总体保留比例: {X_final.shape[1]/X.shape[1]*100:.1f}%\n\n")
        
        f.write("## 质量改善指标\n")
        f.write(f"ICC改善:\n")
        f.write(f"  原始ICC: {icc_original:.3f}\n")
        f.write(f"  过滤后ICC: {icc_filtered:.3f}\n")
        f.write(f"  改善幅度: {icc_filtered - icc_original:.3f}\n")
        f.write(f"  目标达成: {'✅ 是' if icc_filtered >= 0.8 else '❌ 否'}\n\n")
        
        f.write(f"CV改善:\n")
        f.write(f"  原始平均CV: {cv_original*100:.1f}%\n")
        f.write(f"  过滤后平均CV: {cv_filtered*100:.1f}%\n")
        f.write(f"  改善幅度: {(cv_original - cv_filtered)*100:.1f}%\n")
        f.write(f"  目标达成: {'✅ 是' if cv_filtered <= 0.25 else '❌ 否'}\n\n")
        
        f.write("## 最具区分度的特征及化学归属假说\n")
        for feature_info in top_features:
            f.write(f"{feature_info['rank']:2d}. {feature_info['feature']} ")
            if feature_info['mz']:
                f.write(f"(m/z: {feature_info['mz']:.1f}) ")
            f.write(f"F-score: {feature_info['f_score']:.2f}\n")
            f.write(f"    化学归属假说: {feature_info['chemical_hypothesis']}\n\n")
        
        f.write("## 最终保留的所有特征列表\n")
        for i, name in enumerate(final_feature_names):
            f.write(f"{i+1:3d}. {name}\n")
    
    print(f"\n=== 过滤完成 ===")
    print(f"最终数据形状: {X_final.shape}")
    print(f"ICC改善: {icc_original:.3f} → {icc_filtered:.3f}")
    print(f"CV改善: {cv_original*100:.1f}% → {cv_filtered*100:.1f}%")
    print(f"结果已保存到: filtered_high_quality_features.csv")
    print(f"详细报告已保存到: analytical_chemistry_filtering_report.txt")
    
    return X_final, y_brand, y_type, final_feature_names

if __name__ == "__main__":
    X_final, y_brand, y_type, feature_names = main()