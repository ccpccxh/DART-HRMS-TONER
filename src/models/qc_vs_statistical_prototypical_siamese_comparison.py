"""
QC Features vs Statistical Features Model Performance Comparison
使用论文中的Prototypical-Siamese Architecture进行对比

目标：
1. 使用论文中的实际Prototypical-Siamese模型架构进行对比
2. 在墨粉相似性判断任务上评估两种特征集的性能
3. 提供客观的性能对比分析
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from joblib import load, dump
import warnings
warnings.filterwarnings('ignore')

# Set English for plots
plt.rcParams['font.family'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class PrototypicalNetwork:
    """论文中的原型网络实现"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.prototypes = {}
        self.prototype_uncertainties = {}
        self.class_priors = {}
        self.feature_weights = None
        
    def _compute_feature_weights(self, X, labels, train_indices):
        """计算特征权重"""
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
        
    def fit(self, X, labels, train_indices):
        """训练原型网络"""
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
            self.class_priors[label] = len(indices) / len(train_indices)
        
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
        sample1_processed = self.scaler.transform(sample1.reshape(1, -1)).flatten()
        sample2_processed = self.scaler.transform(sample2.reshape(1, -1)).flatten()
        
        best_similarity = 0.0
        
        for label, prototype in self.prototypes.items():
            uncertainty = self.prototype_uncertainties[label]
            
            dist1 = self._compute_bayesian_distance(sample1_processed, prototype, uncertainty)
            dist2 = self._compute_bayesian_distance(sample2_processed, prototype, uncertainty)
            
            similarity = np.exp(-(dist1 + dist2) / 4)
            best_similarity = max(best_similarity, similarity)
        
        return best_similarity
    
    def predict_pair(self, sample1, sample2):
        """预测样本对的同源性"""
        # 预处理
        sample1_processed = self.scaler.transform(sample1.reshape(1, -1)).flatten()
        sample2_processed = self.scaler.transform(sample2.reshape(1, -1)).flatten()
        
        # 方法1: 直接相似度
        direct_similarity = self._compute_direct_similarity(sample1_processed, sample2_processed)
        
        # 方法2: 基于原型的相似度
        prototype_similarity = self._compute_prototype_based_similarity(sample1, sample2)
        
        # 组合两种方法 (论文中的85.47%成功配方)
        final_similarity = 0.7 * direct_similarity + 0.3 * prototype_similarity
        
        return np.clip(final_similarity, 0, 1)

class SiameseNetwork:
    """论文中的孪生网络实现"""
    
    def __init__(self, input_dim):
        self.input_dim = input_dim
        self.scaler = StandardScaler()
        self.siamese_model = None
        self.feature_extractor = None
        
    def create_siamese_network(self):
        """创建孪生网络"""
        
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
        """生成训练对"""
        pairs_a = []
        pairs_b = []
        pair_labels = []
        
        # 按类别分组
        label_to_indices = {}
        for idx in indices:
            label = labels[idx]
            if label not in label_to_indices:
                label_to_indices[label] = []
            label_to_indices[label].append(idx)
        
        # 生成正样本对
        positive_pairs = 0
        for label, class_indices in label_to_indices.items():
            if len(class_indices) > 1:
                for i in range(len(class_indices)):
                    for j in range(i+1, len(class_indices)):
                        if positive_pairs < n_pairs // 2:
                            pairs_a.append(X[class_indices[i]])
                            pairs_b.append(X[class_indices[j]])
                            pair_labels.append(1)
                            positive_pairs += 1
        
        # 生成负样本对
        negative_pairs = 0
        all_indices = list(indices)
        while negative_pairs < n_pairs // 2:
            idx1 = np.random.choice(all_indices)
            idx2 = np.random.choice(all_indices)
            
            if labels[idx1] != labels[idx2]:
                pairs_a.append(X[idx1])
                pairs_b.append(X[idx2])
                pair_labels.append(0)
                negative_pairs += 1
        
        return np.array(pairs_a), np.array(pairs_b), np.array(pair_labels)
    
    def fit(self, X, labels, train_indices, epochs=50):
        """训练孪生网络"""
        # 标准化
        X_train = X[train_indices]
        self.scaler.fit(X_train)
        X_scaled = self.scaler.transform(X)
        
        # 创建模型
        self.siamese_model = self.create_siamese_network()
        self.siamese_model.compile(
            optimizer='adam',
            loss=self.contrastive_loss,
            metrics=['accuracy']
        )
        
        # 生成训练对
        pairs_a, pairs_b, pair_labels = self.generate_training_pairs(X_scaled, labels, train_indices)
        
        # 训练
        history = self.siamese_model.fit(
            [pairs_a, pairs_b], pair_labels,
            epochs=epochs,
            batch_size=32,
            validation_split=0.2,
            verbose=0
        )
        
        return self
    
    def predict_pair(self, sample1, sample2):
        """预测样本对的相似度"""
        sample1_scaled = self.scaler.transform(sample1.reshape(1, -1))
        sample2_scaled = self.scaler.transform(sample2.reshape(1, -1))
        
        similarity = self.siamese_model.predict([sample1_scaled, sample2_scaled], verbose=0)[0][0]
        return np.clip(similarity, 0, 1)

class HybridPrototypicalSiamese:
    """混合Prototypical-Siamese架构"""
    
    def __init__(self, input_dim):
        self.prototypical_net = PrototypicalNetwork()
        self.siamese_net = SiameseNetwork(input_dim)
        
    def fit(self, X, labels, train_indices):
        """训练混合模型"""
        print("    训练Prototypical Network...")
        self.prototypical_net.fit(X, labels, train_indices)
        
        print("    训练Siamese Network...")
        self.siamese_net.fit(X, labels, train_indices, epochs=30)
        
        return self
    
    def predict_pair(self, sample1, sample2):
        """预测样本对的相似度"""
        # 原型网络预测
        proto_similarity = self.prototypical_net.predict_pair(sample1, sample2)
        
        # 孪生网络预测
        siamese_similarity = self.siamese_net.predict_pair(sample1, sample2)
        
        # 混合预测 (论文中的权重)
        final_similarity = 0.6 * proto_similarity + 0.4 * siamese_similarity
        
        return np.clip(final_similarity, 0, 1)

class QCvsStatisticalPrototypicalSiameseComparison:
    """QC特征 vs 统计特征的Prototypical-Siamese模型对比"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        np.random.seed(random_state)
        tf.random.set_seed(random_state)
        
    def load_data(self):
        """加载数据"""
        print("=== Loading Data ===")
        
        self.X_original = load('../../github_final/internal_test/hierarchical_matrix.joblib')
        self.metadata_df = pd.read_pickle('../../github_final/internal_test/hierarchical_metadata.pkl')
        
        self.labels = self.metadata_df['label'].values
        self.le = LabelEncoder()
        self.y = self.le.fit_transform(self.labels)
        
        print(f"Dataset: {self.X_original.shape[0]} samples, {self.X_original.shape[1]} features")
        print(f"Task: Toner similarity judgment among {len(np.unique(self.y))} formulations")
        
    def extract_feature_sets(self):
        """提取两种特征集"""
        print(f"\n=== Extracting Feature Sets ===")
        
        # 1. Extract QC features (1,474 features)
        print("Extracting QC features...")
        self.X_qc, self.qc_indices = self._extract_qc_features()
        
        # 2. Extract statistical features (Champion Core方法)
        print("Extracting statistical features (Champion Core method)...")
        self.X_statistical, self.stat_indices = self._extract_champion_core_features()
        
        print(f"QC features: {self.X_qc.shape[1]}")
        print(f"Statistical features (Champion Core): {self.X_statistical.shape[1]}")
        
        return self.X_qc, self.X_statistical
  
    def _extract_qc_features(self, presence_threshold=0.8, cv_threshold=0.3):
        """提取QC特征"""
        # Presence filtering
        non_zero_ratios = np.mean(self.X_original != 0, axis=0)
        presence_mask = non_zero_ratios >= presence_threshold
        X_after_presence = self.X_original[:, presence_mask]
        
        # Stability filtering
        unique_labels = np.unique(self.labels)
        n_features = X_after_presence.shape[1]
        mean_cv_per_feature = np.zeros(n_features)
        
        for j in range(n_features):
            cvs = []
            for label in unique_labels:
                label_mask = self.labels == label
                feature_values = X_after_presence[label_mask, j]
                non_zero_values = feature_values[feature_values > 0]
                
                if len(non_zero_values) > 1:
                    cv = np.std(non_zero_values) / np.mean(non_zero_values)
                    cvs.append(cv)
            
            mean_cv_per_feature[j] = np.mean(cvs) if cvs else np.inf
        
        stability_mask = mean_cv_per_feature <= cv_threshold
        X_qc = X_after_presence[:, stability_mask]
        qc_indices = np.where(presence_mask)[0][stability_mask]
        
        return X_qc, qc_indices
    
    def _extract_champion_core_features(self):
        """提取论文中的Champion Core特征（统计学方法）"""
        # 分离Mean和Std通道
        n_single_channel_features = self.X_original.shape[1] // 2
        X_mean = self.X_original[:, :n_single_channel_features]
        X_std = self.X_original[:, n_single_channel_features:]
        
        # Champion Core: 选择Top 1000 Mean特征
        N_CHAMPION_FEATURES = 1000
        mean_selector = SelectKBest(score_func=f_classif, k=N_CHAMPION_FEATURES)
        mean_selector.fit(X_mean, self.y)
        best_indices_mean = mean_selector.get_support(indices=True)
        
        # Elite Support: 选择200个Std特征（基于之前的实验结果）
        std_selector = SelectKBest(score_func=f_classif, k=200)
        std_selector.fit(X_std, self.y)
        best_indices_std = std_selector.get_support(indices=True)
        
        # 构建最终的Champion Core特征集
        X_mean_final = X_mean[:, best_indices_mean]
        X_std_final = X_std[:, best_indices_std]
        X_statistical = np.concatenate([X_mean_final, X_std_final], axis=1)
        
        # 构建特征索引
        final_mean_indices = best_indices_mean
        final_std_indices = best_indices_std + n_single_channel_features
        stat_indices = np.concatenate([final_mean_indices, final_std_indices])
        
        print(f"  Champion Core: {len(best_indices_mean)} Mean features + {len(best_indices_std)} Std features")
        
        return X_statistical, stat_indices
    
    def evaluate_similarity_performance(self, X_features, method_name):
        """使用Prototypical-Siamese模型评估相似性判断性能"""
        print(f"\n--- Similarity Performance: {method_name} ---")
        
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        
        accuracies = []
        precisions = []
        recalls = []
        f1_scores = []
        aucs = []
        
        for fold, (train_idx, test_idx) in enumerate(cv.split(X_features, self.y)):
            print(f"  Fold {fold+1}/5...")
            
            # 训练混合模型
            model = HybridPrototypicalSiamese(X_features.shape[1])
            model.fit(X_features, self.labels, train_idx)
            
            # 生成测试对
            test_pairs_a, test_pairs_b, test_labels = self._generate_test_pairs(
                X_features, self.labels, test_idx, n_pairs=500
            )
            
            # 预测
            predictions = []
            for i in range(len(test_pairs_a)):
                similarity = model.predict_pair(test_pairs_a[i], test_pairs_b[i])
                predictions.append(similarity)
            
            predictions = np.array(predictions)
            
            # 计算指标
            threshold = 0.5
            binary_predictions = (predictions >= threshold).astype(int)
            
            accuracy = accuracy_score(test_labels, binary_predictions)
            precision, recall, f1, _ = precision_recall_fscore_support(test_labels, binary_predictions, average='binary')
            
            try:
                auc = roc_auc_score(test_labels, predictions)
            except:
                auc = 0.5
            
            accuracies.append(accuracy)
            precisions.append(precision)
            recalls.append(recall)
            f1_scores.append(f1)
            aucs.append(auc)
            
            print(f"    Accuracy={accuracy:.4f}, Precision={precision:.4f}, Recall={recall:.4f}, F1={f1:.4f}, AUC={auc:.4f}")
        
        # 计算平均值和标准差
        results = {
            'accuracy': accuracies,
            'precision': precisions,
            'recall': recalls,
            'f1': f1_scores,
            'auc': aucs,
            'mean_accuracy': np.mean(accuracies),
            'std_accuracy': np.std(accuracies),
            'mean_precision': np.mean(precisions),
            'std_precision': np.std(precisions),
            'mean_recall': np.mean(recalls),
            'std_recall': np.std(recalls),
            'mean_f1': np.mean(f1_scores),
            'std_f1': np.std(f1_scores),
            'mean_auc': np.mean(aucs),
            'std_auc': np.std(aucs)
        }
        
        print(f"\n  Average Performance:")
        print(f"  Accuracy: {results['mean_accuracy']:.4f} ± {results['std_accuracy']:.4f}")
        print(f"  Precision: {results['mean_precision']:.4f} ± {results['std_precision']:.4f}")
        print(f"  Recall: {results['mean_recall']:.4f} ± {results['std_recall']:.4f}")
        print(f"  F1-score: {results['mean_f1']:.4f} ± {results['std_f1']:.4f}")
        print(f"  AUC: {results['mean_auc']:.4f} ± {results['std_auc']:.4f}")
        
        return results
    
    def _generate_test_pairs(self, X, labels, test_indices, n_pairs=500):
        """生成测试对"""
        pairs_a = []
        pairs_b = []
        pair_labels = []
        
        # 按类别分组测试样本
        label_to_indices = {}
        for idx in test_indices:
            label = labels[idx]
            if label not in label_to_indices:
                label_to_indices[label] = []
            label_to_indices[label].append(idx)
        
        # 生成正样本对
        positive_pairs = 0
        for label, class_indices in label_to_indices.items():
            if len(class_indices) > 1:
                for i in range(len(class_indices)):
                    for j in range(i+1, len(class_indices)):
                        if positive_pairs < n_pairs // 2:
                            pairs_a.append(X[class_indices[i]])
                            pairs_b.append(X[class_indices[j]])
                            pair_labels.append(1)
                            positive_pairs += 1
        
        # 生成负样本对
        negative_pairs = 0
        while negative_pairs < n_pairs // 2:
            idx1 = np.random.choice(test_indices)
            idx2 = np.random.choice(test_indices)
            
            if labels[idx1] != labels[idx2]:
                pairs_a.append(X[idx1])
                pairs_b.append(X[idx2])
                pair_labels.append(0)
                negative_pairs += 1
        
        return np.array(pairs_a), np.array(pairs_b), np.array(pair_labels)
    
    def run_comparison(self):
        """运行完整的对比分析"""
        print(f"\n=== Running Prototypical-Siamese Model Performance Comparison ===")
        
        # 评估QC特征
        print("\n1. Evaluating QC Features with Prototypical-Siamese...")
        qc_results = self.evaluate_similarity_performance(self.X_qc, "QC Features (1,474)")
        
        # 评估统计特征
        print("\n2. Evaluating Statistical Features with Prototypical-Siamese...")
        stat_results = self.evaluate_similarity_performance(self.X_statistical, "Statistical Features (Champion Core)")
        
        return qc_results, stat_results
    
    def analyze_feature_overlap(self):
        """分析两种特征集的重叠情况"""
        print(f"\n=== Feature Overlap Analysis ===")
        
        # 计算重叠特征
        qc_set = set(self.qc_indices)
        stat_set = set(self.stat_indices)
        
        overlap = qc_set.intersection(stat_set)
        qc_only = qc_set - stat_set
        stat_only = stat_set - qc_set
        
        print(f"QC features: {len(qc_set)}")
        print(f"Statistical features: {len(stat_set)}")
        print(f"Overlapping features: {len(overlap)} ({len(overlap)/len(qc_set)*100:.1f}% of QC, {len(overlap)/len(stat_set)*100:.1f}% of Statistical)")
        print(f"QC-only features: {len(qc_only)}")
        print(f"Statistical-only features: {len(stat_only)}")
        
        return {
            'qc_count': len(qc_set),
            'stat_count': len(stat_set),
            'overlap_count': len(overlap),
            'qc_only_count': len(qc_only),
            'stat_only_count': len(stat_only),
            'overlap_indices': list(overlap)
        }
    
    def visualize_comparison(self, qc_results, stat_results, overlap_analysis):
        """可视化对比结果"""
        print("\n=== Generating Comparison Visualizations ===")
        
        # Prepare data for plotting
        metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc']
        qc_means = [qc_results[f'mean_{m}'] for m in metrics]
        qc_stds = [qc_results[f'std_{m}'] for m in metrics]
        stat_means = [stat_results[f'mean_{m}'] for m in metrics]
        stat_stds = [stat_results[f'std_{m}'] for m in metrics]
        
        # Create comparison plots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('QC Features vs Statistical Features Performance Comparison\nUsing Prototypical-Siamese Architecture from Paper', fontsize=16, fontweight='bold')
        
        # 1. Bar plot comparison
        ax1 = axes[0, 0]
        x = np.arange(len(metrics))
        width = 0.35
        
        bars1 = ax1.bar(x - width/2, qc_means, width, yerr=qc_stds, 
                       label=f'QC Features ({overlap_analysis["qc_count"]})', alpha=0.8, color='skyblue', capsize=5)
        bars2 = ax1.bar(x + width/2, stat_means, width, yerr=stat_stds,
                       label=f'Statistical Features ({overlap_analysis["stat_count"]})', alpha=0.8, color='lightcoral', capsize=5)
        
        ax1.set_xlabel('Metrics')
        ax1.set_ylabel('Score')
        ax1.set_title('Performance Metrics Comparison')
        ax1.set_xticks(x)
        ax1.set_xticklabels([m.capitalize() for m in metrics])
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax1.annotate(f'{height:.3f}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3),
                           textcoords="offset points",
                           ha='center', va='bottom', fontsize=8)
        
        # 2. Box plot comparison
        ax2 = axes[0, 1]
        qc_data = [qc_results[m] for m in metrics]
        stat_data = [stat_results[m] for m in metrics]
        
        positions1 = np.arange(1, len(metrics)*2, 2)
        positions2 = np.arange(2, len(metrics)*2+1, 2)
        
        bp1 = ax2.boxplot(qc_data, positions=positions1, widths=0.6, patch_artist=True,
                         boxprops=dict(facecolor='skyblue', alpha=0.8))
        bp2 = ax2.boxplot(stat_data, positions=positions2, widths=0.6, patch_artist=True,
                         boxprops=dict(facecolor='lightcoral', alpha=0.8))
        
        ax2.set_xlabel('Metrics')
        ax2.set_ylabel('Score')
        ax2.set_title('Performance Distribution Comparison')
        ax2.set_xticks(np.arange(1.5, len(metrics)*2, 2))
        ax2.set_xticklabels([m.capitalize() for m in metrics])
        ax2.legend([bp1["boxes"][0], bp2["boxes"][0]], ['QC Features', 'Statistical Features'])
        ax2.grid(True, alpha=0.3)
        
        # 3. Radar chart
        ax3 = axes[0, 2]
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle
        
        qc_means_radar = qc_means + [qc_means[0]]
        stat_means_radar = stat_means + [stat_means[0]]
        
        ax3.plot(angles, qc_means_radar, 'o-', linewidth=2, label='QC Features', color='skyblue')
        ax3.fill(angles, qc_means_radar, alpha=0.25, color='skyblue')
        ax3.plot(angles, stat_means_radar, 'o-', linewidth=2, label='Statistical Features', color='lightcoral')
        ax3.fill(angles, stat_means_radar, alpha=0.25, color='lightcoral')
        
        ax3.set_xticks(angles[:-1])
        ax3.set_xticklabels([m.capitalize() for m in metrics])
        ax3.set_ylim(0, 1)
        ax3.set_title('Performance Radar Chart')
        ax3.legend()
        ax3.grid(True)
        
        # 4. Feature overlap analysis
        ax4 = axes[1, 0]
        categories = ['QC Only', 'Overlap', 'Statistical Only']
        counts = [overlap_analysis['qc_only_count'], overlap_analysis['overlap_count'], overlap_analysis['stat_only_count']]
        colors = ['skyblue', 'purple', 'lightcoral']
        
        bars = ax4.bar(categories, counts, color=colors, alpha=0.8)
        ax4.set_ylabel('Number of Features')
        ax4.set_title('Feature Set Overlap Analysis')
        ax4.grid(True, alpha=0.3)
        
        for bar, count in zip(bars, counts):
            ax4.annotate(f'{count}',
                        xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontweight='bold')
        
        # 5. Statistical significance test
        ax5 = axes[1, 1]
        from scipy import stats
        
        p_values = []
        for metric in metrics:
            qc_vals = qc_results[metric]
            stat_vals = stat_results[metric]
            _, p_val = stats.ttest_rel(qc_vals, stat_vals)
            p_values.append(p_val)
        
        colors_sig = ['green' if p < 0.05 else 'red' for p in p_values]
        bars = ax5.bar(range(len(metrics)), p_values, color=colors_sig, alpha=0.7)
        ax5.axhline(y=0.05, color='black', linestyle='--', label='p=0.05')
        ax5.set_xlabel('Metrics')
        ax5.set_ylabel('p-value')
        ax5.set_title('Statistical Significance Test\n(Paired t-test)')
        ax5.set_xticks(range(len(metrics)))
        ax5.set_xticklabels([m.capitalize() for m in metrics])
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        for bar, p_val in zip(bars, p_values):
            ax5.annotate(f'{p_val:.4f}',
                        xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=8)
        
        # 6. Performance improvement analysis
        ax6 = axes[1, 2]
        improvements = []
        for i, metric in enumerate(metrics):
            improvement = ((qc_means[i] - stat_means[i]) / stat_means[i]) * 100
            improvements.append(improvement)
        
        colors_imp = ['green' if imp > 0 else 'red' for imp in improvements]
        bars = ax6.bar(range(len(metrics)), improvements, color=colors_imp, alpha=0.7)
        ax6.axhline(y=0, color='black', linestyle='-', alpha=0.5)
        ax6.set_xlabel('Metrics')
        ax6.set_ylabel('Improvement (%)')
        ax6.set_title('QC Features vs Statistical Features\nPerformance Improvement')
        ax6.set_xticks(range(len(metrics)))
        ax6.set_xticklabels([m.capitalize() for m in metrics])
        ax6.grid(True, alpha=0.3)
        
        for bar, imp in zip(bars, improvements):
            ax6.annotate(f'{imp:+.1f}%',
                        xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 3 if imp > 0 else -15),
                        textcoords="offset points",
                        ha='center', va='bottom' if imp > 0 else 'top', fontsize=8)
        
        plt.tight_layout()
        plt.savefig('qc_vs_statistical_prototypical_siamese_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return qc_means, qc_stds, stat_means, stat_stds, p_values, improvements
    
    def generate_summary_report(self, qc_results, stat_results, overlap_analysis, qc_means, qc_stds, stat_means, stat_stds, p_values, improvements):
        """生成总结报告"""
        print("\n" + "="*80)
        print("QC FEATURES vs STATISTICAL FEATURES COMPARISON SUMMARY")
        print("Using Prototypical-Siamese Architecture from Paper")
        print("="*80)
        
        print(f"\n📊 DATASET INFORMATION:")
        print(f"   • Total samples: {self.X_original.shape[0]}")
        print(f"   • Original features: {self.X_original.shape[1]:,}")
        print(f"   • QC features: {overlap_analysis['qc_count']:,}")
        print(f"   • Statistical features (Champion Core): {overlap_analysis['stat_count']:,}")
        print(f"   • Toner formulations: {len(np.unique(self.y))}")
        print(f"   • Model: Hybrid Prototypical-Siamese Network")
        
        print(f"\n🔍 FEATURE OVERLAP ANALYSIS:")
        print(f"   • Overlapping features: {overlap_analysis['overlap_count']} ({overlap_analysis['overlap_count']/overlap_analysis['qc_count']*100:.1f}% of QC)")
        print(f"   • QC-only features: {overlap_analysis['qc_only_count']}")
        print(f"   • Statistical-only features: {overlap_analysis['stat_only_count']}")
        
        print(f"\n🎯 PERFORMANCE COMPARISON (5-Fold CV):")
        metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc']
        
        for i, metric in enumerate(metrics):
            qc_score = qc_means[i]
            stat_score = stat_means[i]
            improvement = improvements[i]
            p_val = p_values[i]
            significance = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
            
            print(f"   • {metric.upper():<10}: QC={qc_score:.4f}±{qc_stds[i]:.4f}, "
                  f"Stat={stat_score:.4f}±{stat_stds[i]:.4f}, "
                  f"Δ={improvement:+.1f}% ({significance})")
        
        print(f"\n🔍 KEY FINDINGS:")
        
        # Find best performing method for each metric
        better_qc = sum(1 for imp in improvements if imp > 0)
        better_stat = len(improvements) - better_qc
        
        if better_qc > better_stat:
            print(f"   • QC features outperform statistical features in {better_qc}/{len(metrics)} metrics")
        elif better_stat > better_qc:
            print(f"   • Statistical features outperform QC features in {better_stat}/{len(metrics)} metrics")
        else:
            print(f"   • Both methods show comparable performance")
        
        # Significant improvements
        sig_improvements = [i for i, p in enumerate(p_values) if p < 0.05]
        if sig_improvements:
            print(f"   • Statistically significant differences found in: {[metrics[i] for i in sig_improvements]}")
        else:
            print(f"   • No statistically significant differences found")
        
        print(f"\n💡 RECOMMENDATIONS:")
        
        if np.mean(qc_means) > np.mean(stat_means):
            print(f"   • QC features provide better overall performance for toner similarity judgment")
            print(f"   • The analytical chemistry approach offers superior chemical interpretability")
            print(f"   • QC features ensure measurement reliability and reproducibility")
            print(f"   • Recommended for quality assurance applications")
        else:
            print(f"   • Statistical features (Champion Core) provide better discriminative power")
            print(f"   • Champion Core method optimizes for similarity judgment performance")
            print(f"   • Consider hybrid approach combining both feature types")
        
        print(f"   • Both approaches are valid for different analytical objectives:")
        print(f"     - QC features: Quality assurance and chemical interpretation")
        print(f"     - Statistical features: Maximum discriminative performance")
        print(f"   • Feature overlap of {overlap_analysis['overlap_count']/overlap_analysis['qc_count']*100:.1f}% suggests complementary information")
        print(f"   • Prototypical-Siamese architecture effectively handles both feature types")
        
        print("\n" + "="*80)
        
        return {
            'qc_performance': dict(zip(metrics, qc_means)),
            'statistical_performance': dict(zip(metrics, stat_means)),
            'improvements': dict(zip(metrics, improvements)),
            'p_values': dict(zip(metrics, p_values)),
            'better_method': 'QC' if better_qc > better_stat else 'Statistical' if better_stat > better_qc else 'Comparable',
            'overlap_analysis': overlap_analysis
        }

def main():
    """主函数"""
    print("🔬 QC Features vs Statistical Features (Champion Core) Model Performance Comparison")
    print("Using Prototypical-Siamese Architecture from Paper")
    print("=" * 80)
    
    # Initialize comparison
    comparator = QCvsStatisticalPrototypicalSiameseComparison(random_state=42)
    
    # Load data and extract features
    comparator.load_data()
    comparator.extract_feature_sets()
    
    # Analyze feature overlap
    overlap_analysis = comparator.analyze_feature_overlap()
    
    # Run comparison
    qc_results, stat_results = comparator.run_comparison()
    
    # Visualize results
    qc_means, qc_stds, stat_means, stat_stds, p_values, improvements = comparator.visualize_comparison(qc_results, stat_results, overlap_analysis)
    
    # Generate summary report
    summary = comparator.generate_summary_report(qc_results, stat_results, overlap_analysis, qc_means, qc_stds, stat_means, stat_stds, p_values, improvements)
    
    # Save results
    results = {
        'qc_results': qc_results,
        'statistical_results': stat_results,
        'overlap_analysis': overlap_analysis,
        'summary': summary,
        'feature_counts': {
            'qc': comparator.X_qc.shape[1],
            'statistical': comparator.X_statistical.shape[1],
            'original': comparator.X_original.shape[1]
        }
    }
    
    dump(results, 'qc_vs_statistical_prototypical_siamese_results.joblib')
    print(f"\n✅ Results saved to 'qc_vs_statistical_prototypical_siamese_results.joblib'")
    
    return results

if __name__ == "__main__":
    results = main()