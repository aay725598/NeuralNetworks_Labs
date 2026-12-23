import sys

sys.path.append("../")

import argparse
import json
import os

from pathlib import Path

import numpy as np

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from accuracy import Accuracy
from pytorch.common.datasets_parsers.av_parser import AVDBParser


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
    """Expression-geometry descriptor of one frame (20 interpretable features)."""
    c = normalize_landmarks(landmarks)

    def d(a, b):
        return float(np.linalg.norm(c[a] - c[b]))

    feats = [
        c[36:42, 1].mean() - c[17:22, 1].mean(),   # right brow height
        c[42:48, 1].mean() - c[22:27, 1].mean(),   # left brow height
        (d(37, 41) + d(38, 40)) / (2.0 * d(36, 39) + 1e-6),  # right eye AR
        (d(43, 47) + d(44, 46)) / (2.0 * d(42, 45) + 1e-6),  # left eye AR
        d(31, 35),                                  # nose width
        d(27, 30),                                  # nose length
        d(30, 31),
        d(30, 35),
        d(33, 51),                                  # philtrum
        d(48, 54),                                  # mouth width
        d(60, 64),                                  # inner mouth width
        d(51, 57),                                  # outer mouth height
        d(62, 66),                                  # inner mouth height
        d(62, 66) / (d(48, 54) + 1e-6),             # mouth aspect ratio
        d(48, 60),
        d(54, 64),
        d(48, 5),                                   # mouth corner to cheek
        d(54, 11),
        d(8, 30),                                   # chin to nose tip
        d(0, 16),                                   # face width
    ]
    return np.asarray(feats, dtype=np.float32)


def get_data(dataset_root, file_list, max_num_clips=0, max_num_samples=50):
    dataset_parser = AVDBParser(
        dataset_root,
        os.path.join(dataset_root, file_list),
        max_num_clips=max_num_clips,
        max_num_samples=max_num_samples,
        ungroup=False,
        load_image=False,
    )
    data = dataset_parser.get_data()
    print("clips count:", len(data))
    print("frames count:", dataset_parser.get_dataset_size())
    return data


def calc_features(data):
    """Compute per-frame features with clip-level context (mean and std)."""
    progresser = tqdm(
        iterable=range(0, len(data)),
        desc="calc video features",
        total=len(data),
        unit="files",
    )

    feat, targets = [], []
    for i in progresser:
        clip = data[i]
        if not clip.data_samples:
            continue

        frame_feats = np.asarray(
            [frame_features(sample.landmarks) for sample in clip.data_samples],
            dtype=np.float32,
        )
        clip_mean = frame_feats.mean(axis=0)
        clip_std = frame_feats.std(axis=0)

        for j, sample in enumerate(clip.data_samples):
            # per-frame descriptor + temporal summary of the whole clip
            feat.append(np.concatenate([frame_feats[j], clip_mean, clip_std]))
            targets.append(int(sample.labels))

    print("feat count:", len(feat))
    return np.asarray(feat, dtype=np.float32), np.asarray(targets, dtype=np.float32)


def classification(
    X_train, X_test, y_train, y_test, accuracy_fn, pca_dim: int = 0, class_weight=None
):
    if pca_dim > 0:
        n_components = min(pca_dim, X_train.shape[0] - 1, X_train.shape[1])
        pca = PCA(n_components=n_components)
        X_train = pca.fit_transform(X_train)
        X_test = pca.transform(X_test)

    # shuffle training data
    rng = np.random.RandomState(1234)
    order = rng.permutation(X_train.shape[0])
    X_train = X_train[order]
    y_train = y_train[order]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    classifier = LogisticRegression(C=0.1, max_iter=3000, class_weight=class_weight)
    classifier.fit(X_train, y_train)

    y_pred = classifier.predict(X_test)

    # keep frame-level and clip-level confusion matrices in different files
    base_name = accuracy_fn.experiment_name
    accuracy_fn.experiment_name = base_name + "_frames"
    accuracy_fn.by_frames(y_pred)
    accuracy_fn.experiment_name = base_name + "_clips"
    accuracy_fn.by_clips(y_pred)
    accuracy_fn.experiment_name = base_name

    predict_clips = []
    idx = 0
    for lengths_per_clip in accuracy_fn.data:
        pred = y_pred[idx:idx + len(lengths_per_clip)]
        idx += len(lengths_per_clip)
        predict_clips.append(int(np.median(pred)))

    metrics = {
        "experiment": base_name,
        "frame_accuracy": float(accuracy_score(y_test, y_pred)),
        "frame_macro_f1": float(f1_score(y_test, y_pred, average="macro")),
        "frame_weighted_f1": float(f1_score(y_test, y_pred, average="weighted")),
        "clip_accuracy": float(accuracy_score(accuracy_fn.target_clips, predict_clips)),
        "clip_macro_f1": float(
            f1_score(accuracy_fn.target_clips, predict_clips, average="macro")
        ),
        "clip_weighted_f1": float(
            f1_score(accuracy_fn.target_clips, predict_clips, average="weighted")
        ),
    }
    print("Metrics:", json.dumps(metrics, indent=2))
    with open(base_name + "_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return classifier, y_pred


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["ryerson", "omg"], default="ryerson")
    parser.add_argument("--max-num-clips", type=int, default=0)
    parser.add_argument("--pca-dim", type=int, default=0)
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="none")
    parser.add_argument("--experiment-name", type=str, default=None)
    args = parser.parse_args()

    base_dir = Path(r"D:\YUNJISUAN\神经网络\data")

    if args.dataset == "ryerson":
        train_dataset_root = base_dir / "Ryerson/Video"
        train_file_list = base_dir / "Ryerson/train_data_with_landmarks.txt"
        test_dataset_root = base_dir / "Ryerson/Video"
        test_file_list = base_dir / "Ryerson/test_data_with_landmarks.txt"
        experiment_name = args.experiment_name or "task2_ryerson"
    else:
        train_dataset_root = base_dir / "OMGEmotionChallenge/omg_TrainVideos/frames"
        train_file_list = (
            base_dir / "OMGEmotionChallenge/omg_TrainVideos/train_data_with_landmarks.txt"
        )
        test_dataset_root = base_dir / "OMGEmotionChallenge/omg_ValidVideos/frames"
        test_file_list = (
            base_dir / "OMGEmotionChallenge/omg_ValidVideos/valid_data_with_landmarks.txt"
        )
        experiment_name = args.experiment_name or "task2_omg"

    train_data = get_data(
        train_dataset_root, train_file_list, max_num_clips=args.max_num_clips
    )
    test_data = get_data(
        test_dataset_root, test_file_list, max_num_clips=args.max_num_clips
    )

    train_feat, train_targets = calc_features(train_data)
    test_feat, test_targets = calc_features(test_data)

    accuracy_fn = Accuracy(test_data, experiment_name=experiment_name)

    classification(
        train_feat,
        test_feat,
        train_targets,
        test_targets,
        accuracy_fn=accuracy_fn,
        pca_dim=args.pca_dim,
        class_weight=None if args.class_weight == "none" else "balanced",
    )
