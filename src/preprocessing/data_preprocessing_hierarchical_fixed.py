# ===================================================================
# Script 1: Hierarchical Feature Engineering
# Goal: Process raw mzML files to generate a feature matrix containing
#       both MEAN and STANDARD DEVIATION of technical replicates.
# Version: 5.0 (Hierarchical Features with Multi-level Aggregation)
# ===================================================================

import os
import re
import glob
import logging
import argparse
from tqdm import tqdm
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, dump

# --- MS Library Imports ---
try:
    import pymzml
    from pybaselines.whittaker import asls
    from scipy.signal import savgol_filter
    PYMZML_AVAILABLE = True
except ImportError:
    PYMZML_AVAILABLE = False
    logging.error("pymzml or pybaselines not found. This script requires them.")
    exit()

# --- Setup Logging ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# ===================================================================
# --- CONFIGURATION BLOCK ---
# ===================================================================
CONFIG = {
    "INTERNAL_MS_PATH": "/Volumes/samsung_T5/zyw/MS",
    "EXTERNAL_MS_PATH": "/Volumes/Elements/LASER PRINTER(NEW)/MS",
    "OUTPUT_DIR": "./processed_data_hierarchical", # <--- NEW DIR FOR NEW DATA
    "N_JOBS": -1,
    "MZ_GRID_START": 50.0,
    "MZ_GRID_END": 1001.0,
    "MZ_GRID_STEP": 0.1,
    "APPLY_LOG_TRANSFORM": True,
    "APPLY_PARETO_SCALING": True,
    "PROCESS_INTERNAL": True,
    "PROCESS_EXTERNAL": False,
    "AGGREGATION_LEVEL": "test"  # Options: "test", "sweep"
}
# ===================================================================

MS1_INTERNAL_OVERRIDE = os.environ.get("MS1_PATH_OVERRIDE") or os.environ.get("ANALYTICAL_MS1")
MS1_EXTERNAL_OVERRIDE = os.environ.get("EXTERNAL_MS_PATH_OVERRIDE")
OUTPUT_OVERRIDE = os.environ.get("OUTPUT_DIR_OVERRIDE") or os.environ.get("OUTPUT_DIR")
if MS1_INTERNAL_OVERRIDE:
    CONFIG["INTERNAL_MS_PATH"] = MS1_INTERNAL_OVERRIDE
if MS1_EXTERNAL_OVERRIDE:
    CONFIG["EXTERNAL_MS_PATH"] = MS1_EXTERNAL_OVERRIDE
if OUTPUT_OVERRIDE:
    CONFIG["OUTPUT_DIR"] = OUTPUT_OVERRIDE

os.makedirs(CONFIG["OUTPUT_DIR"], exist_ok=True)

def parse_filename_robust(filepath, is_external=False):
    """Parses metadata from a given mzML filename."""
    filename = os.path.basename(filepath)
    
    if is_external:
        # External file format: BG_BRAND-MODEL-COMPATIBLE1-TEST1-1.mzML
        match = re.match(r'BG_([A-Za-z0-9]+)-(.+?)-(ORIGINAL|COMPATIBLE\d+)-(TEST\d+)-(\d+)\.mzML', filename, re.IGNORECASE)
        if not match:
            logging.warning(f"Could not parse external filename: {filename}")
            return None
        brand, model, comp_type, test_id, scan_id = match.groups()
        label = f"{brand}-{model}-{comp_type}"
        return {
            'filepath': filepath, 'filename': filename, 'brand': brand,
            'model': model, 'label': label, 'test_id': test_id.upper(), 'scan_id': int(scan_id)
        }
    else:
        # Internal file format: BG_BRAND-MODEL-COMPATIBLE1-TEST1-1.mzML
        match = re.match(r'BG_([A-Za-z0-9]+)-(.+?)-(ORIGINAL|COMPATIBLE\d+)-(TEST\d+)-(\d+)\.mzML', filename, re.IGNORECASE)
        if not match:
            logging.warning(f"Could not parse internal filename: {filename}")
            return None
        brand, model, comp_type, test_id, row_id = match.groups()
        label = f"{brand}-{model}-{comp_type}"
        return {
            'filepath': filepath, 'filename': filename, 'brand': brand,
            'model': model, 'label': label, 'test_id': test_id.upper(), 'row_id': int(row_id)
        }

def process_single_mzml_for_matrix(filepath, common_mz_grid):
    """
    Processes a single mzML file and returns a single aligned vector.
    """
    try:
        run = pymzml.run.Reader(filepath, MS1_Precision=5e-6)
        
        all_scans_data = []
        for spec in run:
            if spec.ms_level == 1 and len(spec.i) > 0 and sum(spec.i) > 0:
                all_scans_data.append({'mz': spec.mz, 'i': spec.i, 'tic': sum(spec.i)})
        
        if not all_scans_data: 
            return None

        tics = [s['tic'] for s in all_scans_data]
        tic_q1, tic_q3 = np.percentile(tics, [25, 75])
        tic_iqr = tic_q3 - tic_q1
        lower_bound = tic_q1 - 1.5 * tic_iqr
        upper_bound = tic_q3 + 1.5 * tic_iqr
        
        valid_scans = [s for s in all_scans_data if lower_bound <= s['tic'] <= upper_bound]
        if not valid_scans: 
            return None

        all_mzs, all_intensities = [], []
        for scan in valid_scans:
            baseline, _ = asls(scan['i'], lam=1e6, p=0.01)
            corrected_i = scan['i'] - baseline
            corrected_i[corrected_i < 0] = 0
            
            if len(corrected_i) > 10:
                smoothed_i = savgol_filter(corrected_i, 
                                           window_length=min(11, len(corrected_i)//2*2+1), 
                                           polyorder=3)
            else:
                smoothed_i = corrected_i
            
            all_mzs.extend(scan['mz'])
            all_intensities.extend(smoothed_i)
            
        if not all_mzs: 
            return None

        aligned_vector = np.zeros(len(common_mz_grid))
        bin_indices = np.digitize(all_mzs, common_mz_grid) - 1
        valid_mask = (bin_indices >= 0) & (bin_indices < len(common_mz_grid))

        np.add.at(aligned_vector, bin_indices[valid_mask], np.array(all_intensities)[valid_mask])

        return aligned_vector

    except Exception as e:
        logging.error(f"Error processing {os.path.basename(filepath)}: {e}")
        return None

def aggregate_to_test_level(raw_metadata_df, raw_data_matrix, common_mz_grid):
    """Aggregate data to test level (label + test_id)"""
    logging.info("Applying Hierarchical Feature Engineering (Test Level - Mean and Std)...")
    
    raw_metadata_df['agg_key'] = raw_metadata_df['label'] + '_' + raw_metadata_df['test_id']
    
    # Create feature column names
    feature_columns = [f"mz_{mz:.4f}" for mz in common_mz_grid]
    
    # We use a temporary DataFrame for this complex aggregation
    data_df = pd.DataFrame(raw_data_matrix, columns=feature_columns)
    metadata_df = raw_metadata_df[['agg_key', 'label', 'test_id', 'brand', 'model']].copy()
    temp_df = pd.concat([metadata_df.reset_index(drop=True), data_df], axis=1)
    
    # Group by the experiment key and calculate BOTH mean and std
    grouped = temp_df.groupby('agg_key')
    
    mean_df = grouped[feature_columns].mean().reset_index(drop=True)
    std_data = grouped[feature_columns].std()
    std_df = std_data.fillna(0).reset_index(drop=True)  # Fill NaN for single-row groups
    
    # Rename columns to distinguish mean and std features
    mean_columns = [f"{col}_mean" for col in feature_columns]
    std_columns = [f"{col}_std" for col in feature_columns]
    mean_df.columns = mean_columns
    std_df.columns = std_columns
    
    # Get the metadata for the new samples
    final_metadata_df = grouped[['label', 'test_id', 'brand', 'model']].first().reset_index(drop=True)
    
    # Concatenate mean and std features to create the final matrix
    hierarchical_matrix = np.hstack([mean_df.values, std_df.values])
    
    # Create the final feature names list
    feature_names = mean_columns + std_columns
    
    logging.info(f"Test-level feature engineering complete.")
    logging.info(f"New data matrix shape: {hierarchical_matrix.shape}")
    logging.info(f"New metadata shape: {final_metadata_df.shape}")
    
    return hierarchical_matrix, final_metadata_df, feature_names

def aggregate_to_sweep_level(raw_metadata_df, raw_data_matrix, common_mz_grid):
    """Aggregate data to sweep level (label + test_id + scan_id/row_id)"""
    logging.info("Applying Hierarchical Feature Engineering (Sweep Level - Mean and Std)...")
    
    # For internal data, we use row_id as scan_id
    if 'row_id' in raw_metadata_df.columns:
        raw_metadata_df['scan_id'] = raw_metadata_df['row_id']
    
    raw_metadata_df['agg_key'] = raw_metadata_df['label'] + '_' + raw_metadata_df['test_id'] + '_' + str(raw_metadata_df['scan_id'])
    
    # Create feature column names
    feature_columns = [f"mz_{mz:.4f}" for mz in common_mz_grid]
    
    # We use a temporary DataFrame for this complex aggregation
    data_df = pd.DataFrame(raw_data_matrix, columns=feature_columns)
    metadata_df = raw_metadata_df[['agg_key', 'label', 'test_id', 'scan_id', 'brand', 'model']].copy()
    temp_df = pd.concat([metadata_df.reset_index(drop=True), data_df], axis=1)
    
    # Group by the experiment key and calculate BOTH mean and std
    grouped = temp_df.groupby('agg_key')
    
    mean_df = grouped[feature_columns].mean().reset_index(drop=True)
    std_data = grouped[feature_columns].std()
    std_df = std_data.fillna(0).reset_index(drop=True)  # Fill NaN for single-row groups
    
    # Rename columns to distinguish mean and std features
    mean_columns = [f"{col}_mean" for col in feature_columns]
    std_columns = [f"{col}_std" for col in feature_columns]
    mean_df.columns = mean_columns
    std_df.columns = std_columns
    
    # Get the metadata for the new samples
    final_metadata_df = grouped[['label', 'test_id', 'scan_id', 'brand', 'model']].first().reset_index(drop=True)
    
    # Concatenate mean and std features to create the final matrix
    hierarchical_matrix = np.hstack([mean_df.values, std_df.values])
    
    # Create the final feature names list
    feature_names = mean_columns + std_columns
    
    logging.info(f"Sweep-level feature engineering complete.")
    logging.info(f"New data matrix shape: {hierarchical_matrix.shape}")
    logging.info(f"New metadata shape: {final_metadata_df.shape}")
    
    return hierarchical_matrix, final_metadata_df, feature_names

def post_process_matrix(hierarchical_matrix, mean_feature_count, config):
    """Apply post-processing to the hierarchical matrix"""
    logging.info("Applying post-processing to the hierarchical matrix...")
    
    # TIC Normalization (applied to the mean part of the matrix for stability)
    mean_matrix_part = hierarchical_matrix[:, :mean_feature_count]
    tic = np.sum(mean_matrix_part, axis=1)
    tic[tic == 0] = 1.0
    
    # Normalize BOTH mean and std parts by the same TIC factor
    # This preserves the relationship (CV = std/mean)
    normalized_matrix = hierarchical_matrix / tic[:, np.newaxis]
    
    if config["APPLY_LOG_TRANSFORM"]:
        normalized_matrix = np.log1p(normalized_matrix)

    if config["APPLY_PARETO_SCALING"]:
        mean_vals = np.mean(normalized_matrix, axis=0)
        std_vals = np.std(normalized_matrix, axis=0)
        std_vals[std_vals == 0] = 1.0
        normalized_matrix = (normalized_matrix - mean_vals) / np.sqrt(std_vals)
        
    return normalized_matrix

def save_processed_data(final_matrix, final_metadata_df, feature_names, common_mz_grid, output_dir, prefix=""):
    """Save the processed data"""
    # Create output directory
    output_dir = os.path.join(output_dir, prefix) if prefix else output_dir
    os.makedirs(output_dir, exist_ok=True)
    
    logging.info(f"Saving hierarchical data to disk at '{output_dir}'...")
    dump(final_matrix, os.path.join(output_dir, "hierarchical_matrix.joblib"))
    final_metadata_df.to_pickle(os.path.join(output_dir, "hierarchical_metadata.pkl"))
    np.save(os.path.join(output_dir, "mz_grid.npy"), common_mz_grid)
    dump(feature_names, os.path.join(output_dir, "feature_names.joblib")) # Save the new feature names
    
    logging.info(f"--- Data saved to {output_dir} ---")

def process_internal_data(config):
    """Process internal data"""
    logging.info("--- Processing INTERNAL DATA ---")
    
    # 1. Parse metadata for all files
    all_files = glob.glob(os.path.join(config["INTERNAL_MS_PATH"], "*.mzML"))
    if not all_files: 
        logging.error(f"No .mzML files found in {config['INTERNAL_MS_PATH']}")
        return
    
    logging.info(f"Found {len(all_files)} internal mzML files")
    
    metadata_list = [parse_filename_robust(f, is_external=False) for f in all_files]
    valid_metadata_list = [m for m in metadata_list if m is not None]
    raw_metadata_df = pd.DataFrame(valid_metadata_list)

    # 2. Process all files in parallel
    common_mz_grid = np.arange(config["MZ_GRID_START"], config["MZ_GRID_END"], config["MZ_GRID_STEP"])
    
    logging.info(f"Processing {len(raw_metadata_df)} internal files...")
    file_paths = raw_metadata_df['filepath'].tolist()
    results = Parallel(n_jobs=config["N_JOBS"])(
        delayed(process_single_mzml_for_matrix)(fp, common_mz_grid) 
        for fp in tqdm(file_paths)
    )

    valid_indices = [i for i, res in enumerate(results) if res is not None]
    raw_data_matrix = np.array([results[i] for i in valid_indices])
    raw_metadata_df = raw_metadata_df.iloc[valid_indices].reset_index(drop=True)
    logging.info(f"Successfully preprocessed into a raw matrix of shape {raw_data_matrix.shape}")

    # 3. Apply hierarchical feature engineering based on aggregation level
    if config["AGGREGATION_LEVEL"] == "test":
        hierarchical_matrix, final_metadata_df, feature_names = aggregate_to_test_level(
            raw_metadata_df, raw_data_matrix, common_mz_grid)
    else:  # sweep level
        hierarchical_matrix, final_metadata_df, feature_names = aggregate_to_sweep_level(
            raw_metadata_df, raw_data_matrix, common_mz_grid)
    
    # Get mean feature count for post-processing
    mean_feature_count = len([f for f in feature_names if f.endswith('_mean')])

    # 4. Post-processing
    final_matrix = post_process_matrix(hierarchical_matrix, mean_feature_count, config)
    
    # 5. Save data
    save_processed_data(final_matrix, final_metadata_df, feature_names, common_mz_grid, 
                       config["OUTPUT_DIR"], "internal_" + config["AGGREGATION_LEVEL"])

def process_external_data(config):
    """Process external data"""
    logging.info("--- Processing EXTERNAL DATA ---")
    
    # 1. Parse metadata for all files
    all_files = glob.glob(os.path.join(config["EXTERNAL_MS_PATH"], "*.mzML"))
    if not all_files: 
        logging.error(f"No .mzML files found in {config['EXTERNAL_MS_PATH']}")
        return
    
    logging.info(f"Found {len(all_files)} external mzML files")
    
    metadata_list = [parse_filename_robust(f, is_external=True) for f in all_files]
    valid_metadata_list = [m for m in metadata_list if m is not None]
    raw_metadata_df = pd.DataFrame(valid_metadata_list)

    # 2. Process all files in parallel
    common_mz_grid = np.arange(config["MZ_GRID_START"], config["MZ_GRID_END"], config["MZ_GRID_STEP"])
    
    logging.info(f"Processing {len(raw_metadata_df)} external files...")
    file_paths = raw_metadata_df['filepath'].tolist()
    results = Parallel(n_jobs=config["N_JOBS"])(
        delayed(process_single_mzml_for_matrix)(fp, common_mz_grid) 
        for fp in tqdm(file_paths)
    )

    valid_indices = [i for i, res in enumerate(results) if res is not None]
    raw_data_matrix = np.array([results[i] for i in valid_indices])
    raw_metadata_df = raw_metadata_df.iloc[valid_indices].reset_index(drop=True)
    logging.info(f"Successfully preprocessed into a raw matrix of shape {raw_data_matrix.shape}")

    # 3. Apply hierarchical feature engineering based on aggregation level
    if config["AGGREGATION_LEVEL"] == "test":
        hierarchical_matrix, final_metadata_df, feature_names = aggregate_to_test_level(
            raw_metadata_df, raw_data_matrix, common_mz_grid)
    else:  # sweep level
        hierarchical_matrix, final_metadata_df, feature_names = aggregate_to_sweep_level(
            raw_metadata_df, raw_data_matrix, common_mz_grid)
    
    # Get mean feature count for post-processing
    mean_feature_count = len([f for f in feature_names if f.endswith('_mean')])

    # 4. Post-processing (simpler for external data)
    logging.info("Applying post-processing to the external hierarchical matrix...")
    
    # TIC Normalization
    mean_matrix_part = hierarchical_matrix[:, :mean_feature_count]
    tic = np.sum(mean_matrix_part, axis=1)
    tic[tic == 0] = 1.0
    normalized_matrix = hierarchical_matrix / tic[:, np.newaxis]
    
    # Log transformation
    if config["APPLY_LOG_TRANSFORM"]:
        normalized_matrix = np.log1p(normalized_matrix)
    
    final_matrix = normalized_matrix
    
    # 5. Save data
    save_processed_data(final_matrix, final_metadata_df, feature_names, common_mz_grid, 
                       config["OUTPUT_DIR"], "external_" + config["AGGREGATION_LEVEL"])

# --- Main Execution Block ---
if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Hierarchical Feature Engineering for Toner Identification')
    parser.add_argument('--internal', action='store_true', help='Process internal data')
    parser.add_argument('--external', action='store_true', help='Process external data')
    parser.add_argument('--level', choices=['test', 'sweep'], default='test', help='Aggregation level')
    parser.add_argument('--internal-path', default=CONFIG["INTERNAL_MS_PATH"], help='Internal data path')
    parser.add_argument('--external-path', default=CONFIG["EXTERNAL_MS_PATH"], help='External data path')
    parser.add_argument('--output-dir', default=CONFIG["OUTPUT_DIR"], help='Output directory')
    
    args = parser.parse_args()
    
    # Update config with command line arguments
    CONFIG["PROCESS_INTERNAL"] = args.internal or CONFIG["PROCESS_INTERNAL"]
    CONFIG["PROCESS_EXTERNAL"] = args.external or CONFIG["PROCESS_EXTERNAL"]
    CONFIG["AGGREGATION_LEVEL"] = args.level
    CONFIG["INTERNAL_MS_PATH"] = args.internal_path
    CONFIG["EXTERNAL_MS_PATH"] = args.external_path
    CONFIG["OUTPUT_DIR"] = args.output_dir
    
    logging.info(f"--- Running HIERARCHICAL FEATURE ENGINEERING (Level: {CONFIG['AGGREGATION_LEVEL']}) ---")
    
    # Process internal data if requested
    if CONFIG["PROCESS_INTERNAL"]:
        try:
            process_internal_data(CONFIG)
        except Exception as e:
            logging.error(f"Error processing internal data: {e}")
    
    # Process external data if requested
    if CONFIG["PROCESS_EXTERNAL"]:
        try:
            process_external_data(CONFIG)
        except Exception as e:
            logging.error(f"Error processing external data: {e}")
    
    logging.info("--- Hierarchical preprocessing complete. ---")