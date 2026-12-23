import sys

sys.path.append("../")

import argparse
import json
import os

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler

from accuracy import AccuracyRegression
from main import frame_features, get_data


def clip_features(data):
    X, Y, ids = [], [], []
    for clip in data:
        frames = np.asarray(
            [frame_features(sample.landmarks) for sample in clip.data_samples],
            dtype=np.float32,
        )
        X.append(np.concatenate([frames.mean(axis=0), frames.std(axis=0)]))
        Y.append([float(clip.valence), float(clip.arousal)])
        ids.append(getattr(clip, "folder_rel_path", str(len(ids))))
    return np.asarray(X, dtype=np.float32), np.asarray(Y, dtype=np.float32), ids


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-num-clips", type=int, default=0)
    parser.add_argument("--n-estimators", type=int, default=300)
    args = parser.parse_args()

    base_dir = Path(r"D:\YUNJISUAN\神经网络\data")
    train_root = base_dir / "OMGEmotionChallenge/omg_TrainVideos/frames"
    train_list = (
        base_dir / "OMGEmotionChallenge/omg_TrainVideos/train_data_with_landmarks.txt"
    )
    valid_root = base_dir / "OMGEmotionChallenge/omg_ValidVideos/frames"
    valid_list = (
        base_dir / "OMGEmotionChallenge/omg_ValidVideos/valid_data_with_landmarks.txt"
    )

    train_data = get_data(train_root, train_list, max_num_clips=args.max_num_clips)
    valid_data = get_data(valid_root, valid_list, max_num_clips=args.max_num_clips)

    X_train, Y_train, _ = clip_features(train_data)
    X_valid, Y_valid, ids = clip_features(valid_data)
    print("features:", X_train.shape, X_valid.shape)

    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train)
    X_valid = scaler.transform(X_valid)

    model = RandomForestRegressor(
        n_estimators=args.n_estimators, random_state=1, n_jobs=-1
    )
    model.fit(X_train, Y_train)
    predict = model.predict(X_valid)

    # evaluation with the provided class
    accuracy_fn = AccuracyRegression(valid_data, threshold=0.1)
    accuracy_fn.by_clips(Y_valid, predict)

    metrics = {"threshold": 0.1, "n_train_clips": len(train_data),
               "n_valid_clips": len(valid_data), "targets": {}}
    for k, name in enumerate(["valence", "arousal"]):
        abs_err = np.abs(Y_valid[:, k] - predict[:, k])
        metrics["targets"][name] = {
            "accuracy_per_clips_pct": float((abs_err <= 0.1).mean() * 100),
            "mae": float(mean_absolute_error(Y_valid[:, k], predict[:, k])),
        }
    print(json.dumps(metrics, indent=2))
    with open("task2_regression_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # prediction table and scatter plots
    with open("task2_regression_predictions.csv", "w", encoding="utf8") as f:
        f.write("clip,true_valence,pred_valence,true_arousal,pred_arousal\n")
        for i, clip_id in enumerate(ids):
            f.write(
                f"{clip_id},{Y_valid[i, 0]:.4f},{predict[i, 0]:.4f},"
                f"{Y_valid[i, 1]:.4f},{predict[i, 1]:.4f}\n"
            )

    for k, name in enumerate(["valence", "arousal"]):
        plt.figure(figsize=(5, 5))
        plt.scatter(Y_valid[:, k], predict[:, k], s=12, alpha=0.6)
        lo = min(Y_valid[:, k].min(), predict[:, k].min())
        hi = max(Y_valid[:, k].max(), predict[:, k].max())
        plt.plot([lo, hi], [lo, hi], "k--", linewidth=1)
        plt.xlabel("true " + name)
        plt.ylabel("predicted " + name)
        plt.title("OMG-Emotion " + name)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("task2_regression_" + name + ".png", dpi=150)
        plt.close()
