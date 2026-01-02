"""
QC Features vs Statistical Features Final Comparison
使用论文中的Prototypical-Siamese混合架构进行最终对比

基于final_hybrid_prototypical_siamese_5fold.py的成功实现
分别测试QC特征和统计特征的性能
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_selection import SelectKBest, f_classif
from joblib import load, dump
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import warnings
warnings.filterwarnings('ignore')

def load_real_data():
    """加载真实墨粉数据"""
    print("=== 加载真实墨粉数据 ===")
    
    # 使用绝对路径确保数据加载正确
    data_path = "/Users/chenxh/kiro/analytical_chemistry_buddy/processed_data_hierarchical"
    
    try:
        X = load(f"{data_path}/hierarchical_matrix.joblib")
        metadata_df = pd.read_pickle(f"{data_path}/hierarchical_metadata.pkl")
        feature_names = load(f"{data_path}/feature_names.joblib")
        labels = metadata_df['label'].values
        
        print(f"数据路径: {data_path}")
        print(f"数据加载完成: {X.shape[0]} 样本, {X.shape[1]} 特征, {len(np.unique(labels))} 类别")
        return X, labels, metadata_df, feature_names
        
    except Exception as e:
        print(f"数据加载失败: {e}")
        return None, None, None, None

def extract_qc_features(X, labels, presence_threshold=0.8, cv_threshold=0.3):
    """提取QC特征"""
    print("=== 提取QC特征 ===")
    
    # Presence filtering
    non_zero_ratios = np.mean(X != 0, axis=0)
    presence_mask = non_zero_ratios >= presence_threshold
    X_after_presence = X[:, presence_mask]
    
    # Stability filtering
    unique_labels = np.unique(labels)
    n_features = X_after_presence.shape[1]
    mean_cv_per_feature = np.zeros(n_features)
    
    for j in range(n_features):
        cvs = []
        for label in unique_labels:
            label_mask = labels == label
            feature_values = X_after_presence[label_mask, j]
            non_zero_values = feature_values[feature_values > 0]
            
            if len(non_zero_values) > 1:
                cv = np.std(non_zero_values) / np.mean(non_zero_values)
                cvs.append(cv)
        
        mean_cv_per_feature[j] = np.mean(cvs) if cvs else np.inf
    
    stability_mask = mean_cv_per_feature <= cv_threshold
    X_qc = X_after_presence[:, stability_mask]
    qc_indices = np.where(presence_mask)[0][stability_mask]
    
    print(f"QC特征提取完成: {X_qc.shape[1]} 特征")
    return X_qc, qc_indices

def extract_champion_core_features(X, labels):
    """提取Champion Core统计特征"""
    print("=== 提取Champion Core统计特征 ===")
    
    # 分离Mean和Std通道
    n_single_channel_features = X.shape[1] // 2
    X_mean = X[:, :n_single_channel_features]
    X_std = X[:, n_single_channel_features:]
    
    # Champion Core: 选择Top 1000 Mean特征
    N_CHAMPION_FEATURES = 1000
    mean_selector = SelectKBest(score_func=f_classif, k=N_CHAMPION_FEATURES)
    mean_selector.fit(X_mean, labels)
    best_indices_mean = mean_selector.get_support(indices=True)
    
    # Elite Support: 选择200个Std特征
    std_selector = SelectKBest(score_func=f_classif, k=200)
    std_selector.fit(X_std, labels)
    best_indices_std = std_selector.get_support(indices=True)
    
    # 构建最终的Champion Core特征集
    X_mean_final = X_mean[:, best_indices_mean]
    X_std_final = X_std[:, best_indices_std]
    X_statistical = np.concatenate([X_mean_final, X_std_final], axis=1)
    
    print(f"Champion Core特征提取完成: {len(best_indices_mean)} Mean + {len(best_indices_std)} Std = {X_statistical.shape[1]} 特征")
    return X_statistical

def extract_shap_features(X, feature_names):
    """提取SHAP特征（基于历史SHAP重要性数据）"""
    print("=== 提取SHAP特征 ===")
    
    # 加载历史SHAP重要性数据
    shap_importance_path = '/Users/chenxh/kiro/analytical_chemistry_buddy/github/shap_analysis_results_fixed/shap_feature_importance.csv'
    shap_df = pd.read_csv(shap_importance_path)
    
    print(f"加载历史SHAP数据: {len(shap_df)} 个特征")
    
    # 将SHAP特征名映射到索引
    feature_name_to_idx = {name: idx for idx, name in enumerate(feature_names)}
    shap_indices = []
    
    for feat_name in shap_df['feature_name'].values[:1000]:  # Top 1000
        if feat_name in feature_name_to_idx:
            shap_indices.append(feature_name_to_idx[feat_name])
    
    shap_indices = np.array(shap_indices)
    X_shap = X[:, shap_indices]
    
    print(f"SHAP特征提取完成: {X_shap.shape[1]} 特征")
    return X_shap, shap_indices

def extract_hybrid_features(X, qc_indices, shap_indices):
    """提取Hybrid特征（QC ∩ SHAP + Top 50 SHAP独有）"""
    print("=== 提取Hybrid特征 ===")
    
    # 计算QC和SHAP的重叠
    qc_set = set(qc_indices)
    shap_set = set(shap_indices)
    overlap_set = qc_set & shap_set
    overlap_indices = np.array(sorted(list(overlap_set)))
    
    print(f"QC-SHAP重叠: {len(overlap_indices)} 个特征")
    
    # Top 50 SHAP中不在重叠的
    top_50_shap = shap_indices[:50]
    top_50_shap_set = set(top_50_shap)
    shap_unique_in_top50 = top_50_shap_set - overlap_set
    shap_unique_indices = np.array(sorted(list(shap_unique_in_top50)))
    
    print(f"Top 50 SHAP独有: {len(shap_unique_indices)} 个特征")
    
    # 组合Hybrid特征
    hybrid_indices = np.concatenate([overlap_indices, shap_unique_indices])
    X_hybrid = X[:, hybrid_indices]
    
    print(f"Hybrid特征提取完成: {X_hybrid.shape[1]} 特征")
    return X_hybrid

def extract_brand_model(label):
    """从标签中提取品牌+型号"""
    parts = label.split('-')
    if len(parts) >= 2:
        return f"{parts[0]}-{parts[1]}"
    return label

def create_brand_based_splits(X, labels):
    """基于品牌+型号创建5-fold分割"""
    print("=== 创建基于品牌+型号的5-fold分割 ===")
    
    # 创建品牌到样本索引的映射
    brand_to_indices = {}
    for i, label in enumerate(labels):
        brand_model = extract_brand_model(label)
        if brand_model not in brand_to_indices:
            brand_to_indices[brand_model] = []
        brand_to_indices[brand_model].append(i)
    
    # 获取品牌列表
    brands = list(brand_to_indices.keys())
    print(f"品牌+型号列表: {brands}")
    
    if len(brands) < 5:
        print("品牌数量不足，无法进行5-fold验证")
        return None
    
    # 创建5个fold
    splits = []
    for test_brand in brands:
        test_indices = brand_to_indices[test_brand]
        train_indices = []
        
        for train_brand in brands:
            if train_brand != test_brand:
                train_indices.extend(brand_to_indices[train_brand])
        
        splits.append((np.array(train_indices), np.array(test_indices), test_brand))
    
    return splits

class SuccessfulPrototypicalNetwork:
    """成功的85.47%原型网络 - 保持原有实现"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.prototypes = {}
        self.prototype_uncertainties = {}
        self.class_priors = {}
        self.feature_weights = None
        
    def _preprocess_features(self, X):
        """特征预处理"""
        return self.scaler.transform(X)
    
    def _compute_feature_weights(self, X, labels, train_indices):
        """计算特征权重"""
        print("    计算原型网络特征权重...")
        
        # 按类别分组
        label_to_indices = {}
        for idx in train_indices:
            label = labels[idx]
            if label not in label_to_indices:
                label_to_indices[label] = []
            label_to_indices[label].append(idx)
        
        n_features = X.shape[1]
        feature_weights = np.ones(n_features)
        
        # 计算每个特征的区分能力
        for feature_idx in range(n_features):
            feature_values = X[:, feature_idx]
            
            # 计算类间和类内方差比
            class_means = []
            within_class_vars = []
            
            for label, indices in label_to_indices.items():
                if len(indices) > 1:
                    class_values = feature_values[indices]
                    class_means.append(np.mean(class_values))
                    within_class_vars.append(np.var(class_values))
            
            if len(class_means) > 1 and len(within_class_vars) > 0:
                between_class_var = np.var(class_means)
                avg_within_class_var = np.mean(within_class_vars)
                
                if avg_within_class_var > 0:
                    feature_weights[feature_idx] = between_class_var / avg_within_class_var
        
        # 归一化权重
        feature_weights = feature_weights / np.sum(feature_weights) * len(feature_weights)
        self.feature_weights = feature_weights
        
        print(f"      原型网络特征权重范围: [{np.min(feature_weights):.4f}, {np.max(feature_weights):.4f}]")
    
    def fit(self, X, labels, train_indices):
        """训练原型网络"""
        print("  训练成功的85.47%原型网络...")
        
        # 标准化
        X_train = X[train_indices]
        self.scaler.fit(X_train)
        X_scaled = self.scaler.transform(X)
        
        # 计算特征权重
        self._compute_feature_weights(X_scaled, labels, train_indices)
        
        # 按类别分组
        label_to_indices = {}
        for idx in train_indices:
            label = labels[idx]
            if label not in label_to_indices:
                label_to_indices[label] = []
            label_to_indices[label].append(idx)
        
        # 计算每个类别的原型和不确定性
        for label, indices in label_to_indices.items():
            if len(indices) == 0:
                continue
                
            class_samples = X_scaled[indices]
            
            # 加权原型计算
            if self.feature_weights is not None:
                weighted_samples = class_samples * self.feature_weights
                prototype = np.mean(weighted_samples, axis=0)
            else:
                prototype = np.mean(class_samples, axis=0)
            
            # 不确定性估计
            if len(indices) > 1:
                uncertainty = np.std(class_samples, axis=0) + 1e-6
            else:
                uncertainty = np.ones(prototype.shape[0]) * 0.1
            
            self.prototypes[label] = prototype
            self.prototype_uncertainties[label] = uncertainty
            
            # 计算类别先验
            self.class_priors[label] = len(indices) / len(train_indices)
        
        print(f"    原型网络训练完成，共 {len(self.prototypes)} 个原型")
        
        return self
    
    def _compute_bayesian_distance(self, query, prototype, uncertainty):
        """贝叶斯距离计算"""
        diff = query - prototype
        weighted_diff = diff / (uncertainty + 1e-8)
        distance = np.sqrt(np.sum(weighted_diff ** 2))
        return distance
    
    def _compute_direct_similarity(self, sample1, sample2):
        """直接相似度计算"""
        if self.feature_weights is not None:
            weighted_sample1 = sample1 * np.sqrt(self.feature_weights)
            weighted_sample2 = sample2 * np.sqrt(self.feature_weights)
        else:
            weighted_sample1 = sample1
            weighted_sample2 = sample2
        
        dot_product = np.dot(weighted_sample1, weighted_sample2)
        norm1 = np.linalg.norm(weighted_sample1)
        norm2 = np.linalg.norm(weighted_sample2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        cosine_sim = dot_product / (norm1 * norm2)
        return (cosine_sim + 1) / 2
    
    def _compute_prototype_based_similarity(self, sample1, sample2):
        """基于原型的相似度"""
        best_similarity = 0.0
        
        for label, prototype in self.prototypes.items():
            uncertainty = self.prototype_uncertainties[label]
            
            dist1 = self._compute_bayesian_distance(sample1, prototype, uncertainty)
            dist2 = self._compute_bayesian_distance(sample2, prototype, uncertainty)
            
            similarity = np.exp(-(dist1 + dist2) / 4)
            best_similarity = max(best_similarity, similarity)
        
        return best_similarity
    
    def predict_pair(self, sample1, sample2):
        """预测样本对的同源性"""
        # 预处理
        sample1_processed = self._preprocess_features(sample1.reshape(1, -1)).flatten()
        sample2_processed = self._preprocess_features(sample2.reshape(1, -1)).flatten()
        
        # 方法1: 直接相似度
        direct_similarity = self._compute_direct_similarity(sample1_processed, sample2_processed)
        
        # 方法2: 基于原型的相似度
        prototype_similarity = self._compute_prototype_based_similarity(sample1_processed, sample2_processed)
        
        # 组合两种方法 (85.47%成功配方)
        final_similarity = 0.7 * direct_similarity + 0.3 * prototype_similarity
        
        return np.clip(final_similarity, 0, 1)

class LightweightSiameseNetwork:
    """轻量级孪生网络 - 专门为混合系统设计"""
    
    def __init__(self, input_dim):
        self.input_dim = input_dim
        self.scaler = StandardScaler()
        self.siamese_model = None
        self.feature_extractor = None
        
    def create_lightweight_siamese(self):
        """创建轻量级孪生网络"""
        
        def create_base_network():
            return keras.Sequential([
                layers.Dense(256, input_shape=(self.input_dim,), activation='relu'),
                layers.BatchNormalization(),
                layers.Dropout(0.2),
                
                layers.Dense(128, activation='relu'),
                layers.BatchNormalization(),
                layers.Dropout(0.1),
                
                layers.Dense(64, activation=None)  # 特征表示
            ])
        
        input_a = layers.Input(shape=(self.input_dim,))
        input_b = layers.Input(shape=(self.input_dim,))
        
        base_network = create_base_network()
        
        # 提取特征
        feature_a = base_network(input_a)
        feature_b = base_network(input_b)
        
        # L2归一化
        feature_a_norm = layers.Lambda(lambda x: tf.nn.l2_normalize(x, axis=1))(feature_a)
        feature_b_norm = layers.Lambda(lambda x: tf.nn.l2_normalize(x, axis=1))(feature_b)
        
        # 计算余弦相似度
        similarity = layers.Lambda(lambda x: tf.reduce_sum(x[0] * x[1], axis=1, keepdims=True))([feature_a_norm, feature_b_norm])
        
        model = keras.Model([input_a, input_b], similarity)
        
        # 保存特征提取器
        self.feature_extractor = keras.Model(input_a, feature_a_norm)
        
        return model
    
    def contrastive_loss(self, y_true, y_pred, margin=1.0):
        """对比损失函数"""
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        
        distance = 1 - y_pred
        loss_same = y_true * tf.square(distance)
        loss_diff = (1 - y_true) * tf.square(tf.maximum(margin - distance, 0))
        
        return tf.reduce_mean(loss_same + loss_diff)
    
    def generate_training_pairs(self, X, labels, indices, n_pairs=1500):
        """生成训练样本对"""
        # 创建标签到索引的映射
        label_to_indices = {}
        for idx in indices:
            label = labels[idx]
            if label not in label_to_indices:
                label_to_indices[label] = []
            label_to_indices[label].append(idx)
        
        same_pairs = []
        diff_pairs = []
        
        # 生成同源样本对
        target_same = n_pairs // 2
        for label, label_indices in label_to_indices.items():
            if len(label_indices) < 2:
                continue
            
            for i in range(len(label_indices)):
                for j in range(i + 1, len(label_indices)):
                    if len(same_pairs) >= target_same:
                        break
                    same_pairs.append((label_indices[i], label_indices[j], 1))
                
                if len(same_pairs) >= target_same:
                    break
            
            if len(same_pairs) >= target_same:
                break
        
        # 生成异源样本对
        target_diff = n_pairs // 2
        labels_list = list(label_to_indices.keys())
        
        for i in range(len(labels_list)):
            for j in range(i + 1, len(labels_list)):
                if len(diff_pairs) >= target_diff:
                    break
                
                label1, label2 = labels_list[i], labels_list[j]
                indices1 = label_to_indices[label1]
                indices2 = label_to_indices[label2]
                
                max_pairs_per_class_pair = min(5, len(indices1) * len(indices2))
                pairs_count = 0
                
                for idx1 in indices1:
                    for idx2 in indices2:
                        if len(diff_pairs) >= target_diff or pairs_count >= max_pairs_per_class_pair:
                            break
                        
                        diff_pairs.append((idx1, idx2, 0))
                        pairs_count += 1
                    
                    if len(diff_pairs) >= target_diff:
                        break
                
                if len(diff_pairs) >= target_diff:
                    break
            
            if len(diff_pairs) >= target_diff:
                break
        
        all_pairs = same_pairs + diff_pairs
        np.random.shuffle(all_pairs)
        
        return all_pairs
    
    def fit(self, X, labels, train_indices, epochs=20, batch_size=32):
        """训练孪生网络"""
        print("  训练轻量级孪生网络...")
        
        # 标准化
        X_train = X[train_indices]
        self.scaler.fit(X_train)
        X_scaled = self.scaler.transform(X)
        
        # 生成训练样本对
        train_pairs = self.generate_training_pairs(X, labels, train_indices, n_pairs=1500)
        
        if len(train_pairs) < 10:
            print("    训练样本对不足，跳过孪生网络训练")
            return self
        
        # 准备训练数据
        X1_train = np.array([X_scaled[pair[0]] for pair in train_pairs])
        X2_train = np.array([X_scaled[pair[1]] for pair in train_pairs])
        y_train = np.array([pair[2] for pair in train_pairs])
        
        # 创建模型
        self.siamese_model = self.create_lightweight_siamese()
        
        # 编译模型
        self.siamese_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss=self.contrastive_loss,
            metrics=['accuracy']
        )
        
        # 训练模型
        history = self.siamese_model.fit(
            [X1_train, X2_train], y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.2,
            verbose=0
        )
        
        final_loss = history.history['loss'][-1]
        print(f"    孪生网络训练完成，最终损失: {final_loss:.4f}")
        
        return self
    
    def predict_pair(self, sample1, sample2):
        """预测样本对的相似度"""
        if self.siamese_model is None:
            return 0.5
        
        sample1_scaled = self.scaler.transform(sample1.reshape(1, -1))
        sample2_scaled = self.scaler.transform(sample2.reshape(1, -1))
        
        similarity = self.siamese_model.predict([sample1_scaled, sample2_scaled], verbose=0)[0][0]
        return np.clip(similarity, 0, 1)

class HybridPrototypicalSiameseSystem:
    """混合原型-孪生网络系统"""
    
    def __init__(self, input_dim):
        self.input_dim = input_dim
        self.prototypical_network = SuccessfulPrototypicalNetwork()
        self.siamese_network = LightweightSiameseNetwork(input_dim)
        
        # 混合权重 (基于85.47%成功配方)
        self.proto_weight = 0.75
        self.siamese_weight = 0.25
    
    def fit(self, X, labels, train_indices):
        """训练混合系统"""
        print("训练混合原型-孪生网络系统...")
        
        # 训练原型网络
        self.prototypical_network.fit(X, labels, train_indices)
        
        # 训练孪生网络
        self.siamese_network.fit(X, labels, train_indices, epochs=20)
        
        print("  混合系统训练完成")
        return self
    
    def predict_pair(self, sample1, sample2):
        """预测样本对的相似度"""
        # 原型网络预测
        proto_similarity = self.prototypical_network.predict_pair(sample1, sample2)
        
        # 孪生网络预测
        siamese_similarity = self.siamese_network.predict_pair(sample1, sample2)
        
        # 混合预测
        final_similarity = (self.proto_weight * proto_similarity + 
                          self.siamese_weight * siamese_similarity)
        
        return np.clip(final_similarity, 0, 1)

def generate_test_pairs(X, labels, test_indices, n_pairs=1000):
    """生成测试样本对"""
    # 按类别分组
    label_to_indices = {}
    for idx in test_indices:
        label = labels[idx]
        if label not in label_to_indices:
            label_to_indices[label] = []
        label_to_indices[label].append(idx)
    
    same_pairs = []
    diff_pairs = []
    
    # 生成同源对
    for label, indices in label_to_indices.items():
        if len(indices) > 1:
            for i in range(len(indices)):
                for j in range(i + 1, len(indices)):
                    same_pairs.append((indices[i], indices[j], 1))
    
    # 生成异源对
    labels_list = list(label_to_indices.keys())
    target_diff = min(n_pairs - len(same_pairs), len(same_pairs) * 2)
    
    for _ in range(target_diff):
        if len(labels_list) < 2:
            break
        
        label1, label2 = np.random.choice(labels_list, 2, replace=False)
        idx1 = np.random.choice(label_to_indices[label1])
        idx2 = np.random.choice(label_to_indices[label2])
        diff_pairs.append((idx1, idx2, 0))
    
    all_pairs = same_pairs + diff_pairs
    np.random.shuffle(all_pairs)
    
    print(f"测试对分布: 同源={len(same_pairs)}, 异源={len(diff_pairs)}")
    return all_pairs

def evaluate_system(system, X, test_pairs):
    """评估系统性能"""
    similarities = []
    true_labels = []
    
    for idx1, idx2, label in test_pairs:
        similarity = system.predict_pair(X[idx1], X[idx2])
        similarities.append(similarity)
        true_labels.append(label)
    
    similarities = np.array(similarities)
    true_labels = np.array(true_labels)
    
    # 寻找最佳阈值
    thresholds = np.linspace(0.1, 0.9, 81)
    best_f1 = 0
    best_threshold = 0.5
    best_metrics = {}
    
    for threshold in thresholds:
        predictions = (similarities >= threshold).astype(int)
        
        accuracy = accuracy_score(true_labels, predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            true_labels, predictions, average='binary', zero_division=0
        )
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
            best_metrics = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1
            }
    
    # 计算AUC
    try:
        auc = roc_auc_score(true_labels, similarities)
    except:
        auc = 0.5
    
    best_metrics['auc'] = auc
    best_metrics['threshold'] = best_threshold
    
    return best_metrics

def run_feature_comparison():
    """运行特征对比实验"""
    print("🔬 四特征集性能对比: QC vs Statistical vs SHAP vs Hybrid")
    print("使用Prototypical-Siamese混合架构")
    print("=" * 80)
    
    # 加载数据
    X_original, labels, metadata_df, feature_names = load_real_data()
    if X_original is None:
        return
    
    # 提取四种特征集
    X_qc, qc_indices = extract_qc_features(X_original, labels)
    X_statistical = extract_champion_core_features(X_original, labels)
    X_shap, shap_indices = extract_shap_features(X_original, feature_names)
    X_hybrid = extract_hybrid_features(X_original, qc_indices, shap_indices)
    
    print(f"\n特征集对比:")
    print(f"  QC特征: {X_qc.shape[1]} 个")
    print(f"  统计特征: {X_statistical.shape[1]} 个")
    print(f"  SHAP特征: {X_shap.shape[1]} 个")
    print(f"  Hybrid特征: {X_hybrid.shape[1]} 个")
    
    # 创建分割
    splits = create_brand_based_splits(X_original, labels)
    if splits is None:
        return
    
    # 存储结果
    qc_results = []
    stat_results = []
    shap_results = []
    hybrid_results = []
    
    print(f"\n=== 开始5-Fold交叉验证对比 ===")
    
    feature_sets = [
        (X_qc, 'QC', qc_results),
        (X_statistical, 'Statistical', stat_results),
        (X_shap, 'SHAP', shap_results),
        (X_hybrid, 'Hybrid', hybrid_results)
    ]
    
    for fold, (train_indices, test_indices, test_brand) in enumerate(splits):
        print(f"\n--- Fold {fold+1}/5 (测试品牌: {test_brand}) ---")
        print(f"训练集: {len(train_indices)} 样本, 测试集: {len(test_indices)} 样本")
        
        # 生成测试对
        test_pairs = generate_test_pairs(X_original, labels, test_indices)
        
        if len(test_pairs) < 10:
            print("测试对不足，跳过此fold")
            continue
        
        # 测试每个特征集
        for X_features, feature_name, results_list in feature_sets:
            print(f"\n测试{feature_name}特征...")
            system = HybridPrototypicalSiameseSystem(X_features.shape[1])
            system.fit(X_features, labels, train_indices)
            metrics = evaluate_system(system, X_features, test_pairs)
            results_list.append(metrics)
            
            print(f"  {feature_name} - 准确率: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}, AUC: {metrics['auc']:.4f}")
    
    # 计算平均结果
    if len(qc_results) == 0:
        print("没有有效的结果")
        return
    
    print(f"\n=== 最终对比结果 ({len(qc_results)} 个fold) ===")
    
    metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    all_means = {}
    all_stds = {}
    
    for X_features, feature_name, results_list in feature_sets:
        print(f"\n{feature_name}特征结果:")
        means = {}
        stds = {}
        for metric in metrics:
            values = [r[metric] for r in results_list]
            mean_val = np.mean(values)
            std_val = np.std(values)
            means[metric] = mean_val
            stds[metric] = std_val
            print(f"  {metric.capitalize()}: {mean_val:.4f} ± {std_val:.4f}")
        all_means[feature_name] = means
        all_stds[feature_name] = stds
    
    # 保存结果
    results = {
        'qc_results': qc_results,
        'statistical_results': stat_results,
        'shap_results': shap_results,
        'hybrid_results': hybrid_results,
        'all_means': all_means,
        'all_stds': all_stds,
        'feature_counts': {
            'qc': X_qc.shape[1],
            'statistical': X_statistical.shape[1],
            'shap': X_shap.shape[1],
            'hybrid': X_hybrid.shape[1],
            'original': X_original.shape[1]
        }
    }
    
    dump(results, 'four_feature_comparison_results.joblib')
    print(f"\n✅ 结果已保存到 'four_feature_comparison_results.joblib'")
    
    return results

def generate_comparison_plots(qc_means, qc_stds, stat_means, stat_stds, improvements, p_values):
    """生成对比图表"""
    print("\n=== 生成对比图表 ===")
    
    metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('QC Features vs Statistical Features Performance Comparison\nUsing Prototypical-Siamese Architecture', fontsize=16, fontweight='bold')
    
    # 1. 性能对比柱状图
    ax1 = axes[0, 0]
    x = np.arange(len(metrics))
    width = 0.35
    
    qc_vals = [qc_means[m] for m in metrics]
    qc_errs = [qc_stds[m] for m in metrics]
    stat_vals = [stat_means[m] for m in metrics]
    stat_errs = [stat_stds[m] for m in metrics]
    
    bars1 = ax1.bar(x - width/2, qc_vals, width, yerr=qc_errs, 
                   label='QC Features (1,474)', alpha=0.8, color='skyblue', capsize=5)
    bars2 = ax1.bar(x + width/2, stat_vals, width, yerr=stat_errs,
                   label='Statistical Features (1,200)', alpha=0.8, color='lightcoral', capsize=5)
    
    ax1.set_xlabel('Metrics')
    ax1.set_ylabel('Score')
    ax1.set_title('Performance Metrics Comparison')
    ax1.set_xticks(x)
    ax1.set_xticklabels([m.capitalize() for m in metrics])
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 添加数值标签
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax1.annotate(f'{height:.3f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=8)
    
    # 2. 改进幅度图
    ax2 = axes[0, 1]
    imp_vals = [improvements[m] for m in metrics]
    colors = ['green' if imp > 0 else 'red' for imp in imp_vals]
    
    bars = ax2.bar(range(len(metrics)), imp_vals, color=colors, alpha=0.7)
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax2.set_xlabel('Metrics')
    ax2.set_ylabel('Improvement (%)')
    ax2.set_title('QC Features vs Statistical Features\nPerformance Improvement')
    ax2.set_xticks(range(len(metrics)))
    ax2.set_xticklabels([m.capitalize() for m in metrics])
    ax2.grid(True, alpha=0.3)
    
    for bar, imp in zip(bars, imp_vals):
        ax2.annotate(f'{imp:+.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3 if imp > 0 else -15),
                    textcoords="offset points",
                    ha='center', va='bottom' if imp > 0 else 'top', fontsize=8)
    
    # 3. 统计显著性图
    ax3 = axes[1, 0]
    p_vals = [p_values[m] for m in metrics]
    colors_sig = ['green' if p < 0.05 else 'red' for p in p_vals]
    
    bars = ax3.bar(range(len(metrics)), p_vals, color=colors_sig, alpha=0.7)
    ax3.axhline(y=0.05, color='black', linestyle='--', label='p=0.05')
    ax3.set_xlabel('Metrics')
    ax3.set_ylabel('p-value')
    ax3.set_title('Statistical Significance Test\n(Paired t-test)')
    ax3.set_xticks(range(len(metrics)))
    ax3.set_xticklabels([m.capitalize() for m in metrics])
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    for bar, p_val in zip(bars, p_vals):
        ax3.annotate(f'{p_val:.4f}',
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=8)
    
    # 4. 雷达图
    ax4 = axes[1, 1]
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]
    
    qc_vals_radar = qc_vals + [qc_vals[0]]
    stat_vals_radar = stat_vals + [stat_vals[0]]
    
    ax4.plot(angles, qc_vals_radar, 'o-', linewidth=2, label='QC Features', color='skyblue')
    ax4.fill(angles, qc_vals_radar, alpha=0.25, color='skyblue')
    ax4.plot(angles, stat_vals_radar, 'o-', linewidth=2, label='Statistical Features', color='lightcoral')
    ax4.fill(angles, stat_vals_radar, alpha=0.25, color='lightcoral')
    
    ax4.set_xticks(angles[:-1])
    ax4.set_xticklabels([m.capitalize() for m in metrics])
    ax4.set_ylim(0, 1)
    ax4.set_title('Performance Radar Chart')
    ax4.legend()
    ax4.grid(True)
    
    plt.tight_layout()
    plt.savefig('qc_vs_statistical_final_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("图表已保存为 'qc_vs_statistical_final_comparison.png'")

if __name__ == "__main__":
    # 设置随机种子
    np.random.seed(42)
    tf.random.set_seed(42)
    
    # 运行对比实验
    results = run_feature_comparison()