import json
import os
import sys

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

repo = r"D:\YUNJISUAN\神经网络\code\NeuralNetworks"
sys.path.insert(0, repo)
sys.path.insert(0, os.path.join(repo, "data_visualization"))

from dataviz import get_data, calc_features  # noqa: E402

base = r"D:\YUNJISUAN\神经网络\data"
data = get_data(
    os.path.join(base, "Ryerson", "Video"),
    os.path.join(base, "Ryerson", "train_data_with_landmarks.txt"),
)

# baseline features from the skeleton: distances from nose tip to all landmarks
Xb, yb = [], []
for clip in data:
    label = int(clip.data_samples[0].labels)
    if label not in (7, 8):
        continue
    fr = []
    for s in clip.data_samples:
        lm = np.asarray(s.landmarks, dtype=np.float32)
        ref = lm[30]
        fr.append(np.sqrt(((lm - ref) ** 2).sum(axis=1)))
    fr = np.asarray(fr, dtype=np.float32)
    Xb.append(fr.mean(axis=0))
    yb.append(label)
Xb = np.asarray(Xb, dtype=np.float32)
yb = np.asarray(yb, dtype=np.float32)

# engineered compact features
Xc, yc = calc_features(data)

metrics = {}
for name, X, y in [("baseline", Xb, yb), ("compact", Xc, yc)]:
    Xs = StandardScaler().fit_transform(X)
    p2 = PCA(n_components=2).fit_transform(Xs)
    metrics[name] = {
        "n_points": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "silhouette_features": float(silhouette_score(Xs, y)),
        "silhouette_pca2d": float(silhouette_score(p2, y)),
        "knn5_cv_accuracy": float(
            cross_val_score(KNeighborsClassifier(n_neighbors=5), Xs, y, cv=5).mean()
        ),
    }

print(json.dumps(metrics, indent=2))
with open("metrics_features.json", "w") as f:
    json.dump(metrics, f, indent=2)
