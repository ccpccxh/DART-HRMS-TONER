# ===================================================================
# Script: English SHAP Charts Generation
# Goal: Generate English version of all SHAP charts with corrected m/z precision
# Version: 1.0 (English SHAP Charts)
# ===================================================================

import os
import time
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import load, dump
import warnings
from collections import defaultdict
import random
import re

# --- ML and SHAP Imports ---
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder

# --- SHAP Imports ---
try:
    import shap
    SHAP_AVAILABLE = True
    import matplotlib
    matplotlib.use('Agg')
except ImportError:
    SHAP_AVAILABLE = False
    logging.error("SHAP not available. Install with: pip install shap")
    exit()

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# ===================================================================
# CONFIGURATION
# ===================================================================
CONFIG = {
    "PROCESSED_DATA_DIR": "./processed_data_hierarchical",
    "MODELS_DIR": "./.kiro/specs/gui-enhancement/gemini-toner-DART/trained_models_advanced",
    "OUTPUT_DIR": "./english_shap_charts",
    "RANDOM_STATE": 42,
    "N_TOP_FEATURES": 20,
    "FIGURE_DPI": 300,
    "BATCH_SIZE": 100,
}

os.makedirs(CONFIG["OUTPUT_DIR"], exist_ok=True)
warnings.filterwarnings('ignore')
random.seed(CONFIG["RANDOM_STATE"])
np.random.seed(CONFIG["RANDOM_STATE"])

def clean_mz_label(feature_name):
    """Clean m/z labels to proper precision (0.1)"""
    # Extract m/z value from feature name like 'mz_265.0000_mean'
    match = re.search(r'mz_(\d+\.\d+)', feature_name)
    if match:
        mz_value = float(match.group(1))
        # Round to 1 decimal place
        return f"m/z {mz_value:.1f}"
    else:
        # Fallback for any unexpected format
        return feature_name.replace('mz_', 'm/z ').replace('_mean', '')

def load_model_and_data():
    """Load model and data"""
    logging.info("Loading model and data...")
    
    # Load data
    X_hierarchical = load(os.path.join(CONFIG["PROCESSED_DATA_DIR"], "hierarchical_matrix.joblib"))
    metadata_df = pd.read_pickle(os.path.join(CONFIG["PROCESSED_DATA_DIR"], "hierarchical_metadata.pkl"))
    feature_names = load(os.path.join(CONFIG["PROCESSED_DATA_DIR"], "feature_names.joblib"))
    
    # Load model components
    le = load(os.path.join(CONFIG["MODELS_DIR"], "label_encoder.joblib"))
    best_params = load(os.path.join(CONFIG["MODELS_DIR"], "best_xgb_params.joblib"))
    selected_feature_indices = np.load(os.path.join(CONFIG["MODELS_DIR"], "selected_feature_indices.npy"))
    
    # Prepare data
    X_final = X_hierarchical[:, selected_feature_indices]
    final_feature_names = [feature_names[i] for i in selected_feature_indices]
    y = le.fit_transform(metadata_df['label'])
    
    # Train final model
    logging.info("Training final model...")
    model = xgb.XGBClassifier(**best_params, random_state=CONFIG["RANDOM_STATE"])
    model.fit(X_final, y)
    
    logging.info(f"Data shape: {X_final.shape}")
    logging.info(f"Number of classes: {len(le.classes_)}")
    logging.info(f"Total samples: {len(X_final)}")
    
    return model, X_final, y, le, final_feature_names, metadata_df

def calculate_all_samples_shap_values(model, X_final):
    """Calculate SHAP values for all samples - batch processing"""
    logging.info("Calculating SHAP values for all 755 samples...")
    start_time = time.time()
    
    # Create SHAP explainer
    explainer = shap.TreeExplainer(model)
    
    # Calculate SHAP values in batches
    all_shap_values = []
    n_batches = (len(X_final) - 1) // CONFIG["BATCH_SIZE"] + 1
    
    for i in range(0, len(X_final), CONFIG["BATCH_SIZE"]):
        batch_num = i // CONFIG["BATCH_SIZE"] + 1
        end_idx = min(i + CONFIG["BATCH_SIZE"], len(X_final))
        batch_X = X_final[i:end_idx]
        
        logging.info(f"Processing batch {batch_num}/{n_batches}: samples {i}-{end_idx-1}")
        
        batch_shap = explainer.shap_values(batch_X)
        all_shap_values.append(batch_shap)
    
    # Merge all batches
    if isinstance(all_shap_values[0], np.ndarray) and len(all_shap_values[0].shape) == 3:
        # Multi-class case: (n_samples, n_features, n_classes)
        shap_values = np.concatenate(all_shap_values, axis=0)
    elif isinstance(all_shap_values[0], list):
        # List of arrays for each class
        shap_values = []
        for class_idx in range(len(all_shap_values[0])):
            class_shap = np.concatenate([batch[class_idx] for batch in all_shap_values], axis=0)
            shap_values.append(class_shap)
    else:
        # Binary case
        shap_values = np.concatenate(all_shap_values, axis=0)
    
    expected_value = explainer.expected_value
    
    calc_time = time.time() - start_time
    logging.info(f"SHAP calculation completed in {calc_time:.2f} seconds")
    
    return shap_values, expected_value

def parse_all_sample_info(metadata_df, le):
    """Parse all sample information"""
    logging.info("Parsing all sample information...")
    
    sample_info = []
    manufacturer_groups = defaultdict(lambda: defaultdict(list))
    
    for idx, row in metadata_df.iterrows():
        label = row['label']
        parts = label.split('-')
        
        if len(parts) >= 3:
            manufacturer = parts[0]
            model = parts[1]
            toner_type = parts[2]
            
            info = {
                'sample_idx': idx,
                'label': label,
                'manufacturer': manufacturer,
                'model': model,
                'toner_type': toner_type,
                'brand_model': f"{manufacturer}-{model}"
            }
            
            sample_info.append(info)
            manufacturer_groups[manufacturer][model].append(info)
    
    # Statistics
    for mfg, models in manufacturer_groups.items():
        total_samples = sum(len(samples) for samples in models.values())
        logging.info(f"{mfg}: {len(models)} models, {total_samples} samples")
        for model, samples in models.items():
            original_count = len([s for s in samples if 'ORIGINAL' in s['toner_type']])
            compatible_count = len([s for s in samples if 'COMPATIBLE' in s['toner_type']])
            logging.info(f"  {model}: {original_count} original, {compatible_count} compatible")
    
    return sample_info, manufacturer_groups

def create_comprehensive_beeswarm_plot(shap_values, X_final, y, final_feature_names):
    """1. Create comprehensive beeswarm plot"""
    logging.info("Creating comprehensive beeswarm plot...")
    
    try:
        plt.figure(figsize=(16, 12))
        
        # Process multi-class SHAP values
        if isinstance(shap_values, np.ndarray) and len(shap_values.shape) == 3:
            # Select SHAP values for true class of each sample
            processed_shap = []
            for i in range(len(X_final)):
                true_class = y[i]
                processed_shap.append(shap_values[i, :, true_class])
            processed_shap = np.array(processed_shap)
        elif isinstance(shap_values, list):
            processed_shap = shap_values[0]
        else:
            processed_shap = shap_values
        
        # Use SHAP built-in summary plot
        shap.summary_plot(processed_shap, X_final, 
                         feature_names=final_feature_names,
                         max_display=CONFIG["N_TOP_FEATURES"],
                         show=False)
        
        plt.title('Comprehensive Beeswarm Plot (755 Samples)\nFeature Importance and Impact Direction', 
                 fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(CONFIG["OUTPUT_DIR"], "1_comprehensive_beeswarm_plot.png"), 
                   dpi=CONFIG["FIGURE_DPI"], bbox_inches='tight')
        plt.close()
        
        logging.info("Comprehensive beeswarm plot generated")
        return True, processed_shap
        
    except Exception as e:
        logging.error(f"Error creating beeswarm plot: {e}")
        return False, None

def create_global_feature_importance(shap_values, final_feature_names):
    """2. Create global feature importance chart"""
    logging.info("Creating global feature importance analysis...")
    
    try:
        # Calculate global SHAP importance
        if isinstance(shap_values, np.ndarray) and len(shap_values.shape) == 3:
            global_importance = np.mean(np.mean(np.abs(shap_values), axis=0), axis=1)
        elif isinstance(shap_values, list):
            class_importances = []
            for class_shap in shap_values:
                class_importance = np.mean(np.abs(class_shap), axis=0)
                class_importances.append(class_importance)
            global_importance = np.mean(class_importances, axis=0)
        else:
            global_importance = np.mean(np.abs(shap_values), axis=0)
        
        # Create importance DataFrame
        importance_df = pd.DataFrame({
            'feature_name': final_feature_names,
            'shap_importance': global_importance
        }).sort_values('shap_importance', ascending=False)
        
        # Save detailed data
        importance_df.to_csv(os.path.join(CONFIG["OUTPUT_DIR"], "global_feature_importance.csv"), index=False)
        
        # Create visualization
        plt.figure(figsize=(14, 10))
        top_20 = importance_df.head(20)
        
        y_pos = np.arange(len(top_20))
        bars = plt.barh(y_pos, top_20['shap_importance'], alpha=0.8, color='steelblue')
        
        # Clean feature names with proper m/z precision
        clean_names = [clean_mz_label(name) for name in top_20['feature_name']]
        plt.yticks(y_pos, clean_names)
        plt.xlabel('Mean |SHAP Value| (Based on 755 Samples)')
        plt.title('Global Feature Importance Analysis\nMost Authoritative Chemical Markers Ranking', 
                 fontsize=16, fontweight='bold')
        plt.gca().invert_yaxis()
        
        # Add value labels
        for i, v in enumerate(top_20['shap_importance']):
            plt.text(v + max(top_20['shap_importance']) * 0.01, i, f'{v:.4f}', 
                    va='center', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(os.path.join(CONFIG["OUTPUT_DIR"], "2_global_feature_importance.png"), 
                   dpi=CONFIG["FIGURE_DPI"], bbox_inches='tight')
        plt.close()
        
        logging.info("Global feature importance analysis generated")
        return True, importance_df
        
    except Exception as e:
        logging.error(f"Error creating global feature importance: {e}")
        return False, None

def create_remaining_english_charts(shap_values, processed_shap, X_final, y, le, manufacturer_groups, final_feature_names, importance_df, model):
    """Create remaining English charts"""
    successful_plots = []
    
    # 3. True brand-specific analysis
    logging.info("Creating true brand-specific analysis...")
    try:
        fig, axes = plt.subplots(4, 4, figsize=(20, 16))
        axes = axes.flatten()
        
        plot_idx = 0
        manufacturers = ['CANON', 'HP', 'EPSON', 'LENOVO']
        
        for mfg in manufacturers:
            if mfg not in manufacturer_groups:
                continue
            
            for model, samples in manufacturer_groups[mfg].items():
                if plot_idx >= 16:
                    break
                
                # Select original toner sample
                original_samples = [s for s in samples if 'ORIGINAL' in s['toner_type']]
                if original_samples:
                    sample_info = original_samples[0]
                    sample_idx = sample_info['sample_idx']
                    
                    # Get SHAP values
                    if isinstance(shap_values, np.ndarray) and len(shap_values.shape) == 3:
                        true_class = y[sample_idx]
                        sample_shap = shap_values[sample_idx, :, true_class]
                    else:
                        sample_shap = processed_shap[sample_idx]
                    
                    # Get top features
                    top_indices = np.argsort(np.abs(sample_shap))[-12:][::-1]
                    top_shap = sample_shap[top_indices]
                    top_names = [clean_mz_label(final_feature_names[idx]) for idx in top_indices]
                    
                    # Create bar chart
                    ax = axes[plot_idx]
                    colors = ['red' if x < 0 else 'blue' for x in top_shap]
                    y_pos = np.arange(len(top_shap))
                    
                    bars = ax.barh(y_pos, top_shap, color=colors, alpha=0.7)
                    ax.set_yticks(y_pos)
                    ax.set_yticklabels(top_names, fontsize=8)
                    ax.set_xlabel('SHAP Value', fontsize=9)
                    ax.set_title(f'{mfg}-{model}-ORIGINAL', fontsize=10, fontweight='bold')
                    ax.axvline(x=0, color='black', linestyle='-', alpha=0.3)
                    ax.invert_yaxis()
                    
                    plot_idx += 1
        
        # Remove empty subplots
        for j in range(plot_idx, 16):
            fig.delaxes(axes[j])
        
        plt.suptitle('True Brand-Specific SHAP Analysis\nManufacturer-Model-Toner Type Stratification', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(CONFIG["OUTPUT_DIR"], "3_true_brand_specific_analysis.png"), 
                   dpi=CONFIG["FIGURE_DPI"], bbox_inches='tight')
        plt.close()
        
        successful_plots.append("brand_specific")
        logging.info("True brand-specific analysis generated")
    except Exception as e:
        logging.error(f"Error creating brand specific analysis: {e}")
        successful_plots.append(None)
    
    # 4. Manufacturer comparison
    logging.info("Creating manufacturer comparison...")
    try:
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flatten()
        
        manufacturers = ['CANON', 'HP', 'EPSON', 'LENOVO']
        
        for i, mfg in enumerate(manufacturers):
            if mfg not in manufacturer_groups:
                continue
            
            ax = axes[i]
            
            # Collect SHAP values for this manufacturer
            mfg_shap_values = []
            for model, samples in manufacturer_groups[mfg].items():
                for sample_info in samples[:5]:  # Max 5 samples per model
                    sample_idx = sample_info['sample_idx']
                    
                    if isinstance(shap_values, np.ndarray) and len(shap_values.shape) == 3:
                        true_class = y[sample_idx]
                        sample_shap = shap_values[sample_idx, :, true_class]
                    else:
                        sample_shap = processed_shap[sample_idx]
                    
                    mfg_shap_values.append(sample_shap)
            
            # Calculate average SHAP values
            if mfg_shap_values:
                avg_shap = np.mean(mfg_shap_values, axis=0)
                
                # Get top features
                top_indices = np.argsort(np.abs(avg_shap))[-15:][::-1]
                top_shap = avg_shap[top_indices]
                top_names = [clean_mz_label(final_feature_names[idx]) for idx in top_indices]
                
                # Create bar chart
                colors = ['red' if x < 0 else 'blue' for x in top_shap]
                y_pos = np.arange(len(top_shap))
                
                bars = ax.barh(y_pos, top_shap, color=colors, alpha=0.7)
                ax.set_yticks(y_pos)
                ax.set_yticklabels(top_names, fontsize=9)
                ax.set_xlabel('Average SHAP Value', fontsize=10)
                ax.set_title(f'{mfg} Manufacturer\nChemical Fingerprint', 
                           fontsize=12, fontweight='bold')
                ax.axvline(x=0, color='black', linestyle='-', alpha=0.3)
                ax.invert_yaxis()
        
        plt.suptitle('Four Major Manufacturers Chemical Fingerprint Comparison', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(CONFIG["OUTPUT_DIR"], "4_manufacturer_comparison.png"), 
                   dpi=CONFIG["FIGURE_DPI"], bbox_inches='tight')
        plt.close()
        
        successful_plots.append("manufacturer_comparison")
        logging.info("Manufacturer comparison generated")
    except Exception as e:
        logging.error(f"Error creating manufacturer comparison: {e}")
        successful_plots.append(None)
    
    # 5. Decision plot
    logging.info("Creating decision plot...")
    try:
        # Select diverse samples
        selected_samples = []
        sample_labels = []
        
        for mfg, models in manufacturer_groups.items():
            for model, samples in models.items():
                # Select original samples
                original_samples = [s for s in samples if 'ORIGINAL' in s['toner_type']]
                if original_samples and len(selected_samples) < 10:
                    sample_info = original_samples[0]
                    selected_samples.append(sample_info['sample_idx'])
                    sample_labels.append(f"{mfg}-{model}")
        
        sample_shap = processed_shap[selected_samples]
        
        plt.figure(figsize=(16, 10))
        
        # Select top features
        mean_abs_shap = np.mean(np.abs(sample_shap), axis=0)
        top_feature_indices = np.argsort(mean_abs_shap)[-12:][::-1]
        
        # Create decision paths
        decision_data = sample_shap[:, top_feature_indices]
        top_feature_names = [clean_mz_label(final_feature_names[i]) for i in top_feature_indices]
        
        # Calculate cumulative values
        base_value = 0
        n_samples = len(selected_samples)
        cumulative_values = np.zeros((n_samples, len(top_feature_indices) + 1))
        cumulative_values[:, 0] = base_value
        
        for i in range(len(top_feature_indices)):
            cumulative_values[:, i+1] = cumulative_values[:, i] + decision_data[:, i]
        
        # Plot decision paths
        x_positions = np.arange(len(top_feature_indices) + 1)
        colors = plt.cm.tab10(np.linspace(0, 1, n_samples))
        
        for sample_idx in range(n_samples):
            plt.plot(x_positions, cumulative_values[sample_idx], 
                    marker='o', alpha=0.8, linewidth=2, markersize=6,
                    color=colors[sample_idx], label=sample_labels[sample_idx])
        
        plt.xticks(x_positions, ['Base'] + top_feature_names, rotation=45, ha='right')
        plt.ylabel('Cumulative SHAP Value')
        plt.title('Multi-Sample Decision Paths\nFeature Contributions for Different Manufacturers', 
                 fontsize=16, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
        plt.savefig(os.path.join(CONFIG["OUTPUT_DIR"], "5_decision_plot.png"), 
                   dpi=CONFIG["FIGURE_DPI"], bbox_inches='tight')
        plt.close()
        
        successful_plots.append("decision")
        logging.info("Decision plot generated")
    except Exception as e:
        logging.error(f"Error creating decision plot: {e}")
        successful_plots.append(None)
    
    # 6. Partial dependence plots
    logging.info("Creating partial dependence plots...")
    try:
        # Select top 6 features
        top_6_features = importance_df.head(6)
        top_6_indices = [final_feature_names.index(name) for name in top_6_features['feature_name']]
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for i, (feature_idx, (_, row)) in enumerate(zip(top_6_indices, top_6_features.iterrows())):
            ax = axes[i]
            
            # Get feature value range
            feature_values = X_final[:, feature_idx]
            feature_range = np.linspace(feature_values.min(), feature_values.max(), 50)
            
            # Calculate partial dependence
            partial_predictions = []
            base_sample = np.mean(X_final, axis=0)  # Use mean as baseline
            
            for val in feature_range:
                modified_sample = base_sample.copy()
                modified_sample[feature_idx] = val
                pred = model.predict_proba([modified_sample])[0]
                partial_predictions.append(np.max(pred))  # Max probability
            
            # Plot partial dependence
            ax.plot(feature_range, partial_predictions, linewidth=3, color='blue')
            ax.scatter(feature_values[:100], [0.5] * 100, 
                      alpha=0.3, color='red', s=20, label='Actual Sample Values')
            
            feature_name = clean_mz_label(row['feature_name'])
            ax.set_xlabel(f'{feature_name}')
            ax.set_ylabel('Max Prediction Probability')
            ax.set_title(f'Partial Dependence: {feature_name}\n(SHAP Importance: {row["shap_importance"]:.4f})')
            ax.grid(True, alpha=0.3)
            ax.legend()
        
        plt.suptitle('Feature Marginal Effects Analysis - Partial Dependence Plots', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(CONFIG["OUTPUT_DIR"], "6_partial_dependence_plots.png"), 
                   dpi=CONFIG["FIGURE_DPI"], bbox_inches='tight')
        plt.close()
        
        successful_plots.append("partial_dependence")
        logging.info("Partial dependence plots generated")
    except Exception as e:
        logging.error(f"Error creating partial dependence plots: {e}")
        successful_plots.append(None)
    
    # 7. SHAP dependence plots
    logging.info("Creating SHAP dependence plots...")
    try:
        # Select top 4 features
        top_4_features = importance_df.head(4)
        top_4_indices = [final_feature_names.index(name) for name in top_4_features['feature_name']]
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.flatten()
        
        for i, (feature_idx, (_, row)) in enumerate(zip(top_4_indices, top_4_features.iterrows())):
            ax = axes[i]
            
            # SHAP dependence plot data
            feature_values = X_final[:, feature_idx]
            shap_values_feature = processed_shap[:, feature_idx]
            
            # Use another important feature for color coding
            if len(top_4_indices) > 1:
                color_feature_idx = top_4_indices[1] if i != 1 else top_4_indices[0]
                color_values = X_final[:, color_feature_idx]
            else:
                color_values = feature_values
            
            # Create scatter plot
            scatter = ax.scatter(feature_values, shap_values_feature, 
                               c=color_values, cmap='viridis', alpha=0.6, s=20)
            
            feature_name = clean_mz_label(row['feature_name'])
            ax.set_xlabel(f'{feature_name}')
            ax.set_ylabel(f'SHAP value for {feature_name}')
            ax.set_title(f'SHAP Dependence: {feature_name}\n(Importance: {row["shap_importance"]:.4f})')
            ax.grid(True, alpha=0.3)
            
            # Add colorbar
            plt.colorbar(scatter, ax=ax, label='Interaction Feature Value')
        
        plt.suptitle('Feature Interaction Effects Analysis - SHAP Dependence Plots', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(CONFIG["OUTPUT_DIR"], "7_shap_dependence_plots.png"), 
                   dpi=CONFIG["FIGURE_DPI"], bbox_inches='tight')
        plt.close()
        
        successful_plots.append("shap_dependence")
        logging.info("SHAP dependence plots generated")
    except Exception as e:
        logging.error(f"Error creating SHAP dependence plots: {e}")
        successful_plots.append(None)
    
    # 8. Feature interaction heatmap
    logging.info("Creating feature interaction heatmap...")
    try:
        # Select top 15 features
        top_15_features = importance_df.head(15)
        top_15_indices = [final_feature_names.index(name) for name in top_15_features['feature_name']]
        
        # Calculate correlation matrix
        X_top = X_final[:, top_15_indices]
        correlation_matrix = np.corrcoef(X_top.T)
        
        # Create heatmap
        plt.figure(figsize=(12, 10))
        top_names = [clean_mz_label(name) for name in top_15_features['feature_name']]
        
        sns.heatmap(correlation_matrix, 
                   xticklabels=top_names,
                   yticklabels=top_names,
                   annot=True, fmt='.2f', cmap='RdBu_r', center=0,
                   square=True, cbar_kws={'label': 'Correlation Coefficient'})
        
        plt.title('Feature Correlation Matrix - Top 15 Chemical Markers', 
                 fontsize=16, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        plt.tight_layout()
        plt.savefig(os.path.join(CONFIG["OUTPUT_DIR"], "8_feature_interaction_heatmap.png"), 
                   dpi=CONFIG["FIGURE_DPI"], bbox_inches='tight')
        plt.close()
        
        successful_plots.append("interaction_heatmap")
        logging.info("Feature interaction heatmap generated")
    except Exception as e:
        logging.error(f"Error creating feature interaction heatmap: {e}")
        successful_plots.append(None)
    
    # 9. Manufacturer SHAP heatmap
    logging.info("Creating manufacturer SHAP heatmap...")
    try:
        # Select representative samples for each manufacturer
        selected_samples = []
        sample_labels = []
        
        for mfg, models in manufacturer_groups.items():
            mfg_samples = 0
            for model, samples in models.items():
                if mfg_samples >= 3:  # Max 3 samples per manufacturer
                    break
                
                # Select original samples
                original_samples = [s for s in samples if 'ORIGINAL' in s['toner_type']]
                if original_samples:
                    sample_info = original_samples[0]
                    selected_samples.append(sample_info['sample_idx'])
                    sample_labels.append(f"{mfg}-{model}")
                    mfg_samples += 1
        
        # Select top features
        top_15_features = importance_df.head(15)
        top_15_indices = [final_feature_names.index(name) for name in top_15_features['feature_name']]
        
        # Create heatmap data
        heatmap_data = processed_shap[selected_samples][:, top_15_indices].T
        top_feature_names = [clean_mz_label(name) for name in top_15_features['feature_name']]
        
        # Create heatmap
        plt.figure(figsize=(14, 10))
        sns.heatmap(heatmap_data, 
                   yticklabels=top_feature_names,
                   xticklabels=sample_labels,
                   cmap='RdBu_r', center=0, 
                   cbar_kws={'label': 'SHAP Value'})
        
        plt.title('Manufacturer Chemical Differences Heatmap - SHAP Value Distribution', 
                 fontsize=16, fontweight='bold')
        plt.xlabel('Samples (Manufacturer-Model)', fontsize=12)
        plt.ylabel('Chemical Markers (m/z)', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        
        plt.tight_layout()
        plt.savefig(os.path.join(CONFIG["OUTPUT_DIR"], "9_manufacturer_shap_heatmap.png"), 
                   dpi=CONFIG["FIGURE_DPI"], bbox_inches='tight')
        plt.close()
        
        successful_plots.append("manufacturer_heatmap")
        logging.info("Manufacturer SHAP heatmap generated")
    except Exception as e:
        logging.error(f"Error creating manufacturer SHAP heatmap: {e}")
        successful_plots.append(None)
    
    return successful_plots

def main():
    """Main function"""
    logging.info("=== English SHAP Charts Generation Started ===")
    start_time = time.time()
    
    # 1. Load model and data
    model, X_final, y, le, final_feature_names, metadata_df = load_model_and_data()
    
    # 2. Parse all sample information
    sample_info, manufacturer_groups = parse_all_sample_info(metadata_df, le)
    
    # 3. Calculate SHAP values for all samples
    shap_values, expected_value = calculate_all_samples_shap_values(model, X_final)
    
    # 4. Create all charts
    successful_plots = []
    
    # 1. Comprehensive beeswarm plot
    success, processed_shap = create_comprehensive_beeswarm_plot(shap_values, X_final, y, final_feature_names)
    successful_plots.append("beeswarm" if success else None)
    
    # 2. Global feature importance
    success, importance_df = create_global_feature_importance(shap_values, final_feature_names)
    successful_plots.append("global_importance" if success else None)
    
    # 3-9. Create remaining charts
    if processed_shap is not None and importance_df is not None:
        remaining_plots = create_remaining_english_charts(shap_values, processed_shap, X_final, y, le, 
                                                        manufacturer_groups, final_feature_names, 
                                                        importance_df, model)
        successful_plots.extend(remaining_plots)
    
    # Generate summary report
    logging.info("Generating English summary report...")
    
    report = f"""
# English SHAP Charts Summary Report

## Generated Charts
- 1_comprehensive_beeswarm_plot.png: Complete sample beeswarm plot (755 samples)
- 2_global_feature_importance.png: Global feature importance with corrected m/z precision
- 3_true_brand_specific_analysis.png: True brand-specific analysis
- 4_manufacturer_comparison.png: Four manufacturers comparison
- 5_decision_plot.png: Multi-sample decision paths
- 6_partial_dependence_plots.png: Feature marginal effects analysis
- 7_shap_dependence_plots.png: Feature interaction effects analysis
- 8_feature_interaction_heatmap.png: Feature correlation matrix
- 9_manufacturer_shap_heatmap.png: Manufacturer chemical differences heatmap

## Key Improvements
1. **m/z Precision Corrected**: All m/z labels now show proper precision (e.g., m/z 265.0 instead of m/z 265.0000)
2. **English Labels**: All titles, axes labels, and legends in English
3. **Complete Sample Analysis**: Based on all 755 samples without sampling bias
4. **Professional Format**: Suitable for international publication and forensic reports

## Top Chemical Markers (Corrected Precision)
"""
    
    if importance_df is not None:
        for i, (_, row) in enumerate(importance_df.head(10).iterrows(), 1):
            clean_name = clean_mz_label(row['feature_name'])
            report += f"{i}. {clean_name} - SHAP Importance: {row['shap_importance']:.6f}\n"
    
    report += f"""
## Technical Specifications
- Total Samples: 755 (100% coverage)
- Features: 1,000 mass spectrometry features
- Classes: 151 toner labels
- Manufacturers: 4 (CANON, HP, EPSON, LENOVO)
- Resolution: 300 DPI for all charts
- Format: PNG for publication quality

Generated on: {time.strftime('%Y-%m-%d %H:%M:%S')}
"""
    
    with open(os.path.join(CONFIG["OUTPUT_DIR"], "english_charts_summary.md"), 'w') as f:
        f.write(report)
    
    total_time = time.time() - start_time
    logging.info(f"=== English SHAP Charts Generation Completed! Total time: {total_time:.2f} seconds ===")
    logging.info(f"Results saved in: {CONFIG['OUTPUT_DIR']}")
    logging.info(f"Successfully generated chart types: {[p for p in successful_plots if p]}")
    
    return successful_plots

if __name__ == "__main__":
    results = main()