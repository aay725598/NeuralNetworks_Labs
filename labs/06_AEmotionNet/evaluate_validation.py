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
sys.path.insert(0, os.path.join(REPO, "pytorch", "AEmotionNet"))
sys.path.insert(0, REPO)

from pytorch.common.audio_processor import LibrosaAudioProcessor
from pytorch.common.batcher.batch_processor import SimpleBatchProcessor
from pytorch.common.datasets_parsers.av_parser import AVDBParser
from pytorch.common.group_random_sampler import GroupRandomSampler
from pytorch.common.images_batcher import ImagesBatcher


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

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    parser_obj = AVDBParser(
        dataset_root=dataset["data_root"],
        file_list=dataset["file_list"],
        max_num_clips=params["parser"]["max_num_clips"],
        max_num_samples=params["parser"]["max_num_samples"],
        ungroup=False,
        load_image=False,
    )
    data = parser_obj.get_data()

    sampler = GroupRandomSampler(
        data=data,
        num_sample_per_classes=1,
        samples_is_randomize=params["sampler"]["samples_is_randomize"],
        step_size_for_samples=params["sampler"]["step_size_for_samples"],
        is_shuffle=False,
    )
    audio_processor = LibrosaAudioProcessor(
        type=params["preproc"]["audio"]["type"],
        sampling_rate=params["preproc"]["audio"]["sampling_rate"],
        max_wave_value=params["preproc"]["audio"]["max_wave_value"],
        sfft=params["preproc"]["audio"]["sfft"],
        mel=params["preproc"]["audio"]["mel"],
    )
    batcher = ImagesBatcher(
        queue_size=params["valid_batcher"]["queue_size"],
        batch_size=params["valid_batcher"]["batch"],
        data_sampler=sampler,
        audio_processor=audio_processor,
        single_epoch=True,
        cache_data=False,
        disk_reader_process_num=params["valid_batcher"]["disk_reader_process_num"],
    )
    batch_processor = SimpleBatchProcessor(
        use_pin_memory=params["batch_proc"]["use_pin_memory"],
        cuda_id=params["train"]["cuda_device"],
        use_async=params["batch_proc"]["use_async"],
    )

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model = checkpoint["model"].to(device)
    model.eval()

    batcher.start()
    predictions, targets = [], []
    while True:
        batch = batcher.next_batch()
        if batch is None:
            break
        inputs, target = batch_processor.pre_processing(batch)
        with torch.no_grad():
            logits = model(inputs)
        predictions.append(logits.detach().cpu().numpy())
        targets.append(target.detach().cpu().numpy())
    batcher.finish()
    predictions = np.concatenate(predictions, axis=0)
    targets = np.concatenate(targets, axis=0)
    if args.prediction_order == "arousal_valence":
        predictions = predictions[:, [1, 0]]

    def ccc(x, y):
        return (
            2
            * np.corrcoef(x, y)[0, 1]
            * np.std(x)
            * np.std(y)
            / (np.std(x) ** 2 + np.std(y) ** 2 + (np.mean(x) - np.mean(y)) ** 2)
        )

    metrics = {"checkpoint": args.checkpoint, "n_clips": int(len(targets)), "clips": {}}
    for name, idx in (("valence", 0), ("arousal", 1)):
        err = np.abs(targets[:, idx] - predictions[:, idx])
        metrics["clips"][name] = {
            "mae": float(np.mean(err)),
            "mse": float(np.mean((targets[:, idx] - predictions[:, idx]) ** 2)),
            "ccc": float(ccc(targets[:, idx], predictions[:, idx])),
            "accuracy_0.1": float(np.mean(err <= 0.1) * 100),
        }

    os.makedirs(os.path.join(args.output_dir, "figures"), exist_ok=True)
    with open(os.path.join(args.output_dir, "task6_validation_metrics.json"), "w", encoding="utf8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, (idx, label, key) in zip(axes, [(0, "Valence", "valence"), (1, "Arousal", "arousal")]):
        ax.scatter(targets[:, idx], predictions[:, idx], s=18, alpha=0.55)
        low = min(targets[:, idx].min(), predictions[:, idx].min())
        high = max(targets[:, idx].max(), predictions[:, idx].max())
        ax.plot([low, high], [low, high], "--", color="black", linewidth=1)
        ax.set_xlabel("target " + label.lower())
        ax.set_ylabel("prediction " + label.lower())
        ax.set_title(f"{label} clips (MAE={metrics['clips'][key]['mae']:.3f})")
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "figures", "task6_validation_scatter.png"), dpi=150)
    plt.close()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
