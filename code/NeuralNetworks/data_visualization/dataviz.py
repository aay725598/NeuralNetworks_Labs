import sys

sys.path.append("../")
import json
import os
import random
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial.distance import squareform
from sklearn import manifold
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import pairwise_distances
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from t_sne.tsne import TSNE as torchTSNE

from data_visualization.t_sne.wrapper import Wrapper
from pytorch.common.datasets_parsers.av_parser import AVDBParser

CLASS_NAMES = {7: "disgust", 8: "surprised"}
CLASS_COLORS = {7: "tab:red", 8: "tab:blue"}


def get_data(dataset_root, file_list, max_num_clips=0):
    dataset_parser = AVDBParser(
        dataset_root,
        os.path.join(dataset_root, file_list),
        max_num_clips=max_num_clips,
        ungroup=False,
        load_image=False,
    )
    data = dataset_parser.get_data()
    print("clips count:", len(data))
    print("frames count:", dataset_parser.get_dataset_size())
    return data


def normalize_landmarks(landmarks):
    """Align landmarks by the eye line, center them and normalize the scale."""
    lm = np.asarray(landmarks, dtype=np.float32)
    left_eye = lm[36:42].mean(axis=0)
    right_eye = lm[42:48].mean(axis=0)
    center = (left_eye + right_eye) / 2.0
    eye_vec = right_eye - left_eye
    scale = float(np.linalg.norm(eye_vec))
    if scale < 1e-6:
        scale = 1.0
    angle = float(np.arctan2(eye_vec[1], eye_vec[0]))
    c, s = np.cos(-angle), np.sin(-angle)
    xy = lm - center
    x = c * xy[:, 0] - s * xy[:, 1]
    y = s * xy[:, 0] + c * xy[:, 1]
    return np.stack([x, y], axis=1) / scale


def frame_features(landmarks):
    """Expression-geometry descriptor of one frame (20 interpretable features).

    All distances are computed on eye-aligned, scale-normalized landmarks,
    so they are invariant to translation, rotation and face size.
    """
    c = normalize_landmarks(landmarks)

    def d(a, b):
        return float(np.linalg.norm(c[a] - c[b]))

    feats = [
        # eyebrow height (eye centre minus brow centre)
        c[36:42, 1].mean() - c[17:22, 1].mean(),   # right brow
        c[42:48, 1].mean() - c[22:27, 1].mean(),   # left brow
        # eye aspect ratios
        (d(37, 41) + d(38, 40)) / (2.0 * d(36, 39) + 1e-6),
        (d(43, 47) + d(44, 46)) / (2.0 * d(42, 45) + 1e-6),
        # nose geometry
        d(31, 35),                                  # nose width
        d(27, 30),                                  # nose length
        d(30, 31),
        d(30, 35),
        d(33, 51),                                  # philtrum / upper lip raise
        # mouth geometry
        d(48, 54),                                  # mouth width
        d(60, 64),                                  # inner mouth width
        d(51, 57),                                  # outer mouth height
        d(62, 66),                                  # inner mouth height
        d(62, 66) / (d(48, 54) + 1e-6),             # mouth aspect ratio
        d(48, 60),
        d(54, 64),
        d(48, 5),                                   # mouth corner to cheek
        d(54, 11),
        # jaw / chin
        d(8, 30),
        d(0, 16),                                   # face width
    ]
    return np.asarray(feats, dtype=np.float32)


def calc_features(data, draw: bool = False):
    """Compute clip-level features: mean of frame descriptors over the clip."""
    feat, targets = [], []
    for clip in data:
        label = int(clip.data_samples[0].labels)
        if label not in CLASS_NAMES:
            continue

        clip_feats = []
        for sample in clip.data_samples:
            clip_feats.append(frame_features(sample.landmarks))

            if draw:
                img = cv2.imread(sample.img_rel_path)
                for lm in sample.landmarks:
                    cv2.circle(img, (int(lm[0]), int(lm[1])), 3, (0, 0, 255), -1)
                cv2.imshow(sample.text_labels, img)
                cv2.waitKey(100)

        if not clip_feats:
            continue
        clip_feats = np.asarray(clip_feats, dtype=np.float32)
        # temporal aggregation: mean over all frames of the clip
        feat.append(clip_feats.mean(axis=0))
        targets.append(label)

    print("feat count:", len(feat))
    return np.asarray(feat, dtype=np.float32), np.asarray(targets, dtype=np.float32)


def draw(points2D, targets, sawe=False, save_path="scatter.png", title="t-SNE"):
    fig = plt.figure(figsize=(6, 5))
    for cls in sorted(CLASS_NAMES):
        mask = targets == cls
        if not mask.any():
            continue
        plt.scatter(
            points2D[mask, 0],
            points2D[mask, 1],
            s=12,
            alpha=0.75,
            c=CLASS_COLORS[cls],
            label=CLASS_NAMES[cls],
        )
    plt.title(title)
    plt.legend()
    plt.axis("off")
    if sawe:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close(fig)
    else:
        fig.show()
        plt.pause(5)
        plt.close(fig)


def run_tsne(
    feat,
    targets,
    pca_dim=0,
    tsne_dim=2,
    lr=0.2,
    epochs=5,
    iters=15,
    save_path="tsne.png",
):
    if pca_dim > 0:
        pca_dim = min(pca_dim, feat.shape[0] - 1, feat.shape[1])
        feat = PCA(n_components=pca_dim).fit_transform(feat)

    distances2 = pairwise_distances(feat, metric="euclidean", squared=True)
    # This return a n x (n-1) prob array
    pij = manifold._t_sne._joint_probabilities(distances2, 30, False)
    # Convert to n x n prob array
    pij = squareform(pij)

    i, j = np.indices(pij.shape)
    i, j = i.ravel(), j.ravel()
    pij = pij.ravel().astype("float32")
    # Remove self-indices
    idx = i != j
    i, j, pij = i[idx], j[idx], pij[idx]

    model = torchTSNE(n_points=feat.shape[0], n_dim=tsne_dim)
    w = Wrapper(model, cuda=True, batchsize=feat.shape[0], epochs=epochs, lr=lr)
    for itr in range(iters):
        w.fit(pij, i, j)

    embed = model.logits.weight.cpu().data.numpy()
    draw(embed, targets, sawe=True, save_path=save_path, title="t-SNE")

    # training curve (total KL divergence per epoch)
    loss_path = os.path.join(os.path.dirname(save_path), "tsne_loss.png")
    plt.figure(figsize=(6, 4))
    plt.plot(w.loss_history)
    plt.xlabel("epoch")
    plt.ylabel("KL divergence")
    plt.title("t-SNE training")
    plt.grid(True, alpha=0.3)
    plt.savefig(loss_path, bbox_inches="tight", dpi=150)
    plt.close()

    loss_json = os.path.join(os.path.dirname(save_path), "tsne_loss.json")
    with open(loss_json, "w") as f:
        json.dump([float(v) for v in w.loss_history], f)

    return embed


def run_pca(feat, targets, n_components=2, save_path="pca.png"):
    pca = PCA(n_components=n_components)
    embed = pca.fit_transform(feat)
    draw(embed, targets, sawe=True, save_path=save_path, title="PCA")
    return embed, pca


if __name__ == "__main__":
    # dataset dir
    base_dir = Path(r"D:\YUNJISUAN\神经网络\data")
    train_dataset_root = base_dir / "Ryerson/Video"
    train_file_list = base_dir / "Ryerson/train_data_with_landmarks.txt"

    # reproducibility
    random.seed(1)
    torch.manual_seed(1)
    np.random.seed(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # load dataset
    data = get_data(train_dataset_root, train_file_list, max_num_clips=0)

    # get features
    feat, targets = calc_features(data, draw=False)
    feat = StandardScaler().fit_transform(feat)

    # t-SNE (our PyTorch implementation)
    tsne_embed = run_tsne(feat, targets, pca_dim=0, save_path="tsne.png")

    # PCA baseline in 2D
    pca_embed, pca = run_pca(feat, targets, save_path="pca.png")

    knn_tsne = cross_val_score(
        KNeighborsClassifier(n_neighbors=5), tsne_embed, targets, cv=5
    ).mean()
    knn_pca = cross_val_score(
        KNeighborsClassifier(n_neighbors=5), pca_embed, targets, cv=5
    ).mean()

    metrics = {
        "n_points": int(feat.shape[0]),
        "n_features": int(feat.shape[1]),
        "silhouette_tsne": float(silhouette_score(tsne_embed, targets)),
        "silhouette_pca": float(silhouette_score(pca_embed, targets)),
        "knn5_accuracy_tsne": float(knn_tsne),
        "knn5_accuracy_pca": float(knn_pca),
        "pca_explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
    }
    print(json.dumps(metrics, indent=2))
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
