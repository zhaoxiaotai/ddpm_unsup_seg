import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

def cluster_features(feat_map, n_clusters=5, pca_dim=20):
    """
    feat_map: (H, W, C) 密集特征
    n_clusters: 分割类别数
    pca_dim: PCA 降维后的维度
    返回: (H, W) 分割标签图
    """
    H, W, C = feat_map.shape
    feats_flat = feat_map.reshape(-1, C).numpy()

    if pca_dim > 0:
        pca = PCA(n_components=min(pca_dim, feats_flat.shape[1]))
        feats_flat = pca.fit_transform(feats_flat)

    kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init=10)
    labels = kmeans.fit_predict(feats_flat)
    return labels.reshape(H, W)

def show_segmentation(img_tensor, seg_map, title="Unsupervised Segmentation"):
    """img_tensor: (1, 3, H, W) 归一化图像"""
    img_show = (img_tensor[0].permute(1,2,0).cpu() * 0.5 + 0.5).clamp(0,1)
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.imshow(img_show)
    plt.title("Original Image")
    plt.axis('off')

    plt.subplot(1,2,2)
    plt.imshow(seg_map, cmap='tab10')
    plt.title(title)
    plt.axis('off')
    plt.show()