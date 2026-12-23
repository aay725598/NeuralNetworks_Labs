import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

REPO = r"D:\YUNJISUAN\神经网络\code\NeuralNetworks"
sys.path.insert(0, os.path.join(REPO, "pytorch", "VEmotionNet"))
sys.path.insert(0, REPO)

from accuracy import Accuracy
from pytorch.common.batcher.batch_processor import BatchProcessor4D
from pytorch.common.datasets_parsers.av_parser import AVDBParser
from pytorch.common.group_random_sampler import GroupRandomSampler
from pytorch.common.image_processor import TorchImageProcessor
from pytorch.common.images_batcher import ImagesBatcher


def clip_average(values, data):
    result = []
    current_idx = data[0].idx
    current = []
    for sample, value in zip(data, values):
        if sample.idx != current_idx:
            result.append(current)
            current = []
            current_idx = sample.idx
        current.append(value)
    if current:
        result.append(current)
    return np.asarray([np.mean(x, axis=0) for x in result], dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--host", default="local")
    parser.add_argument(
        "--prediction-order",
        choices=["valence_arousal", "arousal_valence"],
        default="valence_arousal",
    )
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    params = {key: cfg[key] for key in cfg if key not in ("dataset", "logging", "test", "ini_net")}
    dataset = cfg["dataset"]["valid"][args.host]
    params["dataset"] = dataset

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    parser_obj = AVDBParser(
        dataset_root=dataset["data_root"],
        file_list=dataset["file_list"],
        max_num_clips=params["parser"]["max_num_clips"],
        max_num_samples=params["parser"]["max_num_samples"],
        ungroup=params["preproc"]["data_frame"]["depth"] == 1,
        normalize="AFEW-VA" in dataset["data_root"],
    )
    data = parser_obj.get_data()

    sampler = GroupRandomSampler(
        data=data,
        num_sample_per_classes=params["preproc"]["data_frame"]["depth"],
        samples_is_randomize=params["sampler"]["samples_is_randomize"],
        step_size_for_samples=params["sampler"]["step_size_for_samples"],
        is_shuffle=False,
    )
    image_processor = TorchImageProcessor(
        image_size=[
            params["preproc"]["data_frame"]["width"],
            params["preproc"]["data_frame"]["height"],
        ],
        is_color=params["preproc"]["is_color"],
        mean=params["preproc"]["mean"],
        scale=params["preproc"]["scale"],
        crop_size=params["preproc"]["crop_size"],
        pad=params["preproc"]["aug"]["pad"],
        color=params["preproc"]["aug"]["color"],
        use_cutout=False,
        use_mirroring=False,
        use_random_crop=False,
        use_center_crop=params["preproc"]["aug"]["pad"] > 0
        or params["preproc"]["crop_size"] != params["preproc"]["data_frame"]["width"]
        or params["preproc"]["crop_size"] != params["preproc"]["data_frame"]["height"],
    )
    batcher = ImagesBatcher(
        queue_size=params["valid_batcher"]["queue_size"],
        batch_size=params["valid_batcher"]["batch"],
        data_sampler=sampler,
        image_processor=image_processor,
        single_epoch=True,
        cache_data=False,
        disk_reader_process_num=params["valid_batcher"]["disk_reader_process_num"],
    )
    batch_processor = BatchProcessor4D(
        depth=params["preproc"]["data_frame"]["depth"],
        use_pin_memory=params["batch_proc"]["use_pin_memory"],
        cuda_id=params["train"]["cuda_device"],
        use_async=params["batch_proc"]["use_async"],
    )

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model = checkpoint["model"].to(device)
    model.eval()

    batcher.start()
    predictions = []
    while True:
        batch = batcher.next_batch()
        if batch is None:
            break
        inputs, _ = batch_processor.pre_processing(batch)
        with torch.no_grad():
            logits = model(inputs)
        predictions.append(logits.detach().cpu().numpy())
    batcher.finish()
    predictions = np.concatenate(predictions, axis=0)
    if args.prediction_order == "arousal_valence":
        predictions = predictions[:, [1, 0]]

    accuracy = Accuracy(data)
    target_frames = accuracy.target_all
    target_clips = accuracy.target_clips
    prediction_clips = clip_average(predictions, data)

    metrics = {
        "checkpoint": args.checkpoint,
        "n_frames": int(len(data)),
        "n_clips": int(len(target_clips)),
        "frames": {},
        "clips": {},
    }
    for name, idx in (("valence", 0), ("arousal", 1)):
        err_frames = np.abs(target_frames[:, idx] - predictions[:, idx])
        err_clips = np.abs(target_clips[:, idx] - prediction_clips[:, idx])
        metrics["frames"][name] = {
            "mae": float(np.mean(err_frames)),
            "mse": float(np.mean((target_frames[:, idx] - predictions[:, idx]) ** 2)),
            "ccc": float(accuracy.calc_ccc(target_frames[:, idx], predictions[:, idx])),
            "accuracy_0.1": float(np.mean(err_frames <= 0.1) * 100),
        }
        metrics["clips"][name] = {
            "mae": float(np.mean(err_clips)),
            "mse": float(np.mean((target_clips[:, idx] - prediction_clips[:, idx]) ** 2)),
            "ccc": float(accuracy.calc_ccc(target_clips[:, idx], prediction_clips[:, idx])),
            "accuracy_0.1": float(np.mean(err_clips <= 0.1) * 100),
        }

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "task4_validation_prediction_metrics.json"), "w", encoding="utf8") as f:
        json.dump(metrics, f, indent=2)

    fig, axes = plt.subplots(2, 2, figsize=(9, 9))
    pairs = [
        (0, "Valence", "valence", target_frames, predictions),
        (1, "Arousal", "arousal", target_frames, predictions),
        (0, "Valence", "valence", target_clips, prediction_clips),
        (1, "Arousal", "arousal", target_clips, prediction_clips),
    ]
    for ax, (idx, label, key, target, pred) in zip(axes.ravel(), pairs):
        ax.scatter(target[:, idx], pred[:, idx], s=12, alpha=0.4)
        low = min(target[:, idx].min(), pred[:, idx].min())
        high = max(target[:, idx].max(), pred[:, idx].max())
        ax.plot([low, high], [low, high], "--", color="black", linewidth=1)
        ax.set_xlabel("target " + label.lower())
        ax.set_ylabel("prediction " + label.lower())
        kind = "frames" if len(target) > 1000 else "clips"
        ax.set_title(f"{label}, {kind} (MAE={metrics[kind][key]['mae']:.3f})")
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "figures", "validation_predictions.png"), dpi=150)
    plt.close()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
