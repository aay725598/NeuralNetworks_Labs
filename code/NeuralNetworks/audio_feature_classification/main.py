import argparse
import json
import multiprocessing
import os
import random
import sys
import time

sys.path.append("../")

from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
)
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC, SVR
from tqdm import tqdm

from accuracy import Accuracy, AccuracyRegression
from pytorch.common.datasets_parsers.av_parser import AVDBParser
from voice_feature_extraction import OpenSMILE


BASE_DIR = Path(r"D:\YUNJISUAN\神经网络\data")
OPENSMILE_ROOT = Path(r"D:\YUNJISUAN\神经网络\opensmile-2.3.0")
_WORKER_VFE = None


def get_data(dataset_root, file_list, max_num_clips=0):
    """Load clip metadata. Landmarks are not needed for audio features, so only
    one frame is kept per clip to reduce memory usage."""
    parser = AVDBParser(
        dataset_root,
        file_list,
        max_num_clips=max_num_clips,
        max_num_samples=1,
        ungroup=False,
        load_image=False,
    )
    data = parser.get_data()
    print("clips count:", len(data))
    return data


def _init_worker(opensmile_root, opensmile_conf):
    global _WORKER_VFE
    _WORKER_VFE = OpenSMILE(opensmile_root, opensmile_conf, verbose=False)


def _extract_worker(task):
    idx, wav_path = task
    try:
        feature = _WORKER_VFE.process(wav_path)
        return idx, feature, None
    except Exception as exc:
        return idx, None, repr(exc)


def calc_features(data, opensmile_root_dir, opensmile_config_path, workers=8):
    """Extract one OpenSMILE feature vector per clip in parallel."""
    tasks = []
    errors = []
    for i, clip in enumerate(data):
        wav = clip.wav_rel_path
        if wav is None or not os.path.exists(wav):
            errors.append((i, f"missing file: {wav}"))
        else:
            tasks.append((i, wav))

    results = [None] * len(data)
    if workers <= 1:
        vfe = OpenSMILE(opensmile_root_dir, opensmile_config_path, verbose=True)
        for idx, wav in tqdm(tasks, desc="calc audio features", unit="files"):
            try:
                results[idx] = vfe.process(wav)
            except Exception as exc:
                errors.append((idx, repr(exc)))
    else:
        chunksize = max(1, len(tasks) // (workers * 20))
        with multiprocessing.Pool(
            processes=workers,
            initializer=_init_worker,
            initargs=(str(opensmile_root_dir), str(opensmile_config_path)),
        ) as pool:
            iterator = pool.imap_unordered(
                _extract_worker, tasks, chunksize=chunksize
            )
            for idx, feature, error in tqdm(
                iterator, total=len(tasks), desc="calc audio features", unit="files"
            ):
                if feature is None:
                    errors.append((idx, error))
                else:
                    results[idx] = feature

    valid_indices = [i for i in range(len(data)) if results[i] is not None]
    if not valid_indices:
        raise RuntimeError("No audio features were extracted")
    features = np.stack([results[i] for i in valid_indices]).astype(np.float32)
    features[~np.isfinite(features)] = np.nan

    if errors:
        print("extraction errors:", len(errors))
        for idx, error in errors[:5]:
            print("  ", idx, error)

    kept_data = [data[i] for i in valid_indices]
    print("feat count:", features.shape[0], "feature dim:", features.shape[1])
    return features, kept_data


def cache_path(dataset, config_path, max_num_clips):
    cache_dir = Path("cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_n{max_num_clips}" if max_num_clips else ""
    return cache_dir / f"{dataset}_{Path(config_path).stem}{suffix}.npz"


def save_cache(
    path,
    X_train,
    X_test,
    y_train,
    y_test,
    val_train,
    aro_train,
    val_test,
    aro_test,
    dataset,
    config_path,
):
    np.savez(
        path,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        val_train=val_train,
        aro_train=aro_train,
        val_test=val_test,
        aro_test=aro_test,
        dataset=np.array(dataset),
        config=np.array(str(config_path)),
    )
    print("saved feature cache:", path)


def load_cache(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def make_clip_refs(labels, valence, arousal):
    return [
        SimpleNamespace(
            labels=int(labels[i]),
            valence=float(valence[i]),
            arousal=float(arousal[i]),
        )
        for i in range(len(labels))
    ]


def build_classifier(name, C=1.0, class_weight=None, pca_dim=0):
    steps = [
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler()),
    ]
    if pca_dim > 0:
        steps.append(("pca", PCA(n_components=pca_dim, random_state=1)))

    if name == "logreg":
        clf = LogisticRegression(
            C=C, max_iter=5000, class_weight=class_weight, random_state=1
        )
    elif name == "svc":
        clf = SVC(C=C, gamma="scale", class_weight=class_weight)
    elif name == "linearsvc":
        clf = LinearSVC(
            C=C, class_weight=class_weight, max_iter=20000, random_state=1
        )
    elif name == "rf":
        clf = RandomForestClassifier(
            n_estimators=400,
            class_weight=class_weight,
            random_state=1,
            n_jobs=-1,
        )
    elif name == "et":
        clf = ExtraTreesClassifier(
            n_estimators=400,
            class_weight=class_weight,
            random_state=1,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unknown classifier: {name}")

    steps.append(("clf", clf))
    return Pipeline(steps)


def classification(
    X_train,
    X_test,
    y_train,
    y_test,
    accuracy_fn,
    pca_dim=0,
    classifier_name="svc",
    C=1.0,
    class_weight=None,
    experiment_name="exp",
):
    y_train = np.asarray(y_train, dtype=np.int64)
    y_test = np.asarray(y_test, dtype=np.int64)
    if pca_dim > 0:
        pca_dim = min(pca_dim, X_train.shape[1], X_train.shape[0] - 1)

    models = {
        "svc": "SVC (RBF)",
        "logreg": "LogisticRegression",
        "linearsvc": "LinearSVC",
        "rf": "RandomForest",
        "et": "ExtraTrees",
    }
    model = build_classifier(
        classifier_name, C=C, class_weight=class_weight, pca_dim=pca_dim
    )
    t0 = time.time()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    train_time = time.time() - t0

    accuracy_fn.experiment_name = experiment_name
    accuracy_fn.by_clips(y_pred)

    report = classification_report(
        y_test, y_pred, target_names=accuracy_fn.target_names, digits=4
    )
    print(report)
    with open(experiment_name + "_report.txt", "w", encoding="utf8") as f:
        f.write(report)

    metrics = {
        "experiment": experiment_name,
        "task": "classification",
        "classifier": classifier_name,
        "classifier_label": models.get(classifier_name, classifier_name),
        "C": C,
        "class_weight": class_weight if class_weight is not None else "none",
        "pca_dim": pca_dim,
        "n_train_clips": int(X_train.shape[0]),
        "n_test_clips": int(X_test.shape[0]),
        "n_features": int(X_train.shape[1]),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_test, y_pred, average="weighted")),
        "train_time_s": float(train_time),
    }
    print("Metrics:", json.dumps(metrics, indent=2))
    with open(experiment_name + "_metrics.json", "w", encoding="utf8") as f:
        json.dump(metrics, f, indent=2)

    with open(experiment_name + "_predictions.csv", "w", encoding="utf8") as f:
        f.write("index,true_label,predicted_label\n")
        for i, (true, pred) in enumerate(zip(y_test, y_pred)):
            f.write(f"{i},{int(true)},{int(pred)}\n")
    return metrics


def build_regressor(name, alpha=1.0):
    steps = [
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler()),
    ]
    if name == "ridge":
        reg = Ridge(alpha=alpha)
    elif name == "svr":
        reg = MultiOutputRegressor(SVR(C=1.0, epsilon=0.1))
    elif name == "rf":
        reg = RandomForestRegressor(
            n_estimators=300, random_state=1, n_jobs=-1
        )
    elif name == "et":
        reg = ExtraTreesRegressor(
            n_estimators=300, random_state=1, n_jobs=-1
        )
    else:
        raise ValueError(f"Unknown regressor: {name}")
    steps.append(("reg", reg))
    return Pipeline(steps)


def concordance_correlation_coefficient(target, predict):
    target = np.asarray(target, dtype=np.float64)
    predict = np.asarray(predict, dtype=np.float64)
    mean_t, mean_p = target.mean(), predict.mean()
    var_t, var_p = target.var(), predict.var()
    if var_t == 0 or var_p == 0:
        return 0.0
    corr = np.corrcoef(target, predict)[0, 1]
    return float(
        2 * corr * np.sqrt(var_t * var_p)
        / (var_t + var_p + (mean_t - mean_p) ** 2)
    )


def regression(
    X_train,
    X_test,
    Y_train,
    Y_test,
    accuracy_fn,
    threshold=0.1,
    regressor_name="rf",
    alpha=1.0,
    experiment_name="exp",
):
    Y_train = np.asarray(Y_train, dtype=np.float32)
    Y_test = np.asarray(Y_test, dtype=np.float32)
    if Y_test.ndim == 1:
        Y_test = Y_test.reshape(-1, 1)
    if Y_train.ndim == 1:
        Y_train = Y_train.reshape(-1, 1)

    model = build_regressor(regressor_name, alpha=alpha)
    t0 = time.time()
    model.fit(X_train, Y_train)
    predict = model.predict(X_test)
    train_time = time.time() - t0

    accuracy_fn.by_clips(Y_test, predict)

    labels = ["valence", "arousal"]
    metrics = {
        "experiment": experiment_name,
        "task": "regression",
        "regressor": regressor_name,
        "alpha": alpha,
        "n_train_clips": int(X_train.shape[0]),
        "n_test_clips": int(X_test.shape[0]),
        "n_features": int(X_train.shape[1]),
        "threshold": threshold,
        "train_time_s": float(train_time),
        "targets": {},
    }
    for k, name in enumerate(labels):
        abs_err = np.abs(Y_test[:, k] - predict[:, k])
        excess = np.maximum(abs_err - threshold, 0.0)
        metrics["targets"][name] = {
            "accuracy_per_clips_pct": float((abs_err <= threshold).mean() * 100),
            "mae": float(mean_absolute_error(Y_test[:, k], predict[:, k])),
            "mse": float(mean_squared_error(Y_test[:, k], predict[:, k])),
            "ccc": concordance_correlation_coefficient(Y_test[:, k], predict[:, k]),
            "error_above_threshold_mean": (
                float(excess[excess > 0].mean())
                if np.any(excess > 0)
                else 0.0
            ),
            "error_above_threshold_std": (
                float(excess[excess > 0].std())
                if np.any(excess > 0)
                else 0.0
            ),
        }

    print("Metrics:", json.dumps(metrics, indent=2))
    with open(experiment_name + "_metrics.json", "w", encoding="utf8") as f:
        json.dump(metrics, f, indent=2)

    with open(experiment_name + "_predictions.csv", "w", encoding="utf8") as f:
        f.write("index,true_valence,pred_valence,true_arousal,pred_arousal\n")
        for i in range(len(Y_test)):
            f.write(
                f"{i},{Y_test[i, 0]:.4f},{predict[i, 0]:.4f},"
                f"{Y_test[i, 1]:.4f},{predict[i, 1]:.4f}\n"
            )

    for k, name in enumerate(labels):
        plt.figure(figsize=(5, 5))
        plt.scatter(Y_test[:, k], predict[:, k], s=12, alpha=0.6)
        lo = min(Y_test[:, k].min(), predict[:, k].min())
        hi = max(Y_test[:, k].max(), predict[:, k].max())
        plt.plot([lo, hi], [lo, hi], "k--", linewidth=1)
        plt.xlabel("true " + name)
        plt.ylabel("predicted " + name)
        plt.title("OMGEmotionChallenge " + name)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(experiment_name + "_" + name + ".png", dpi=150)
        plt.close()
    return metrics


def dataset_paths(name):
    if name == "ryerson":
        return {
            "train_root": BASE_DIR / "Ryerson/Video",
            "train_list": BASE_DIR / "Ryerson/train_data_with_landmarks.txt",
            "test_root": BASE_DIR / "Ryerson/Video",
            "test_list": BASE_DIR / "Ryerson/test_data_with_landmarks.txt",
        }
    if name == "omg":
        return {
            "train_root": BASE_DIR / "OMGEmotionChallenge/omg_TrainVideos/frames",
            "train_list": BASE_DIR
            / "OMGEmotionChallenge/omg_TrainVideos/train_data_with_landmarks.txt",
            "test_root": BASE_DIR / "OMGEmotionChallenge/omg_ValidVideos/frames",
            "test_list": BASE_DIR
            / "OMGEmotionChallenge/omg_ValidVideos/valid_data_with_landmarks.txt",
        }
    raise ValueError(f"Unknown dataset: {name}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["ryerson", "omg"], default="ryerson")
    parser.add_argument(
        "--config",
        default="config/gemaps/eGeMAPSv01a.conf",
        help="OpenSMILE config path (relative to opensmile root or absolute)",
    )
    parser.add_argument("--task", choices=["classification", "regression"], default="classification")
    parser.add_argument("--max-num-clips", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--use-dump", action="store_true")
    parser.add_argument("--experiment-name", default=None)
    parser.add_argument(
        "--classifier",
        choices=["svc", "logreg", "linearsvc", "rf", "et"],
        default="svc",
    )
    parser.add_argument("--regressor", choices=["ridge", "svr", "rf", "et"], default="rf")
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="none")
    parser.add_argument("--pca-dim", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--threshold", type=float, default=0.1)
    return parser.parse_args()


def main():
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = OPENSMILE_ROOT / config_path
    config_path = config_path.resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"OpenSMILE config not found: {config_path}")

    paths = dataset_paths(args.dataset)
    cache_file = cache_path(args.dataset, config_path, args.max_num_clips)

    if args.use_dump:
        if not cache_file.exists():
            raise FileNotFoundError(
                f"Feature cache not found: {cache_file}. Run without --use-dump first."
            )
        cached = load_cache(cache_file)
        X_train, X_test = cached["X_train"], cached["X_test"]
        y_train, y_test = cached["y_train"], cached["y_test"]
        val_train, aro_train = cached["val_train"], cached["aro_train"]
        val_test, aro_test = cached["val_test"], cached["aro_test"]
        print("loaded feature cache:", cache_file)
    else:
        train_data = get_data(
            paths["train_root"], paths["train_list"], args.max_num_clips
        )
        test_data = get_data(
            paths["test_root"], paths["test_list"], args.max_num_clips
        )
        X_train, train_data = calc_features(
            train_data, OPENSMILE_ROOT, config_path, args.workers
        )
        X_test, test_data = calc_features(
            test_data, OPENSMILE_ROOT, config_path, args.workers
        )
        y_train = np.asarray([clip.labels for clip in train_data], dtype=np.int64)
        y_test = np.asarray([clip.labels for clip in test_data], dtype=np.int64)
        val_train = np.asarray([clip.valence for clip in train_data], dtype=np.float32)
        aro_train = np.asarray([clip.arousal for clip in train_data], dtype=np.float32)
        val_test = np.asarray([clip.valence for clip in test_data], dtype=np.float32)
        aro_test = np.asarray([clip.arousal for clip in test_data], dtype=np.float32)
        save_cache(
            cache_file,
            X_train,
            X_test,
            y_train,
            y_test,
            val_train,
            aro_train,
            val_test,
            aro_test,
            args.dataset,
            config_path,
        )

    X_train = np.asarray(X_train, dtype=np.float32)
    X_test = np.asarray(X_test, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int64)
    y_test = np.asarray(y_test, dtype=np.int64)
    print("train:", X_train.shape, "test:", X_test.shape)
    print("train classes:", {int(k): int((y_train == k).sum()) for k in np.unique(y_train)})
    print("test classes:", {int(k): int((y_test == k).sum()) for k in np.unique(y_test)})

    test_refs = make_clip_refs(y_test, val_test, aro_test)
    experiment_name = args.experiment_name
    if experiment_name is None:
        if args.task == "classification":
            experiment_name = f"task3_{args.dataset}_{config_path.stem}_{args.classifier}"
        else:
            experiment_name = f"task3_{args.dataset}_{config_path.stem}_reg_{args.regressor}"

    if args.task == "classification":
        accuracy_fn = Accuracy(test_refs, experiment_name=experiment_name)
        class_weight = None if args.class_weight == "none" else args.class_weight
        metrics = classification(
            X_train,
            X_test,
            y_train,
            y_test,
            accuracy_fn,
            pca_dim=args.pca_dim,
            classifier_name=args.classifier,
            C=args.C,
            class_weight=class_weight,
            experiment_name=experiment_name,
        )
    else:
        if args.dataset != "omg":
            raise ValueError("Regression is available only for OMGEmotionChallenge")
        accuracy_fn = AccuracyRegression(test_refs, threshold=args.threshold)
        Y_train = np.stack([val_train, aro_train], axis=1)
        Y_test = np.stack([val_test, aro_test], axis=1)
        metrics = regression(
            X_train,
            X_test,
            Y_train,
            Y_test,
            accuracy_fn,
            threshold=args.threshold,
            regressor_name=args.regressor,
            alpha=args.alpha,
            experiment_name=experiment_name,
        )

    print("done:", experiment_name)
    return metrics


if __name__ == "__main__":
    random.seed(1)
    np.random.seed(1)
    main()
