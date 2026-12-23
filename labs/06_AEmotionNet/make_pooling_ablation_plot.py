import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

lab = r"D:\YUNJISUAN\神经网络\labs\06_AEmotionNet"
data = json.load(open(os.path.join(lab, "task6_pooling_ablation_metrics.json"), encoding="utf8"))
modes = ["stats", "mean_only"]
labels = ["mean + std", "mean only"]
acc_v = [data[m]["valence"]["accuracy_0.1"] for m in modes]
acc_a = [data[m]["arousal"]["accuracy_0.1"] for m in modes]
ccc_v = [data[m]["valence"]["ccc"] for m in modes]
ccc_a = [data[m]["arousal"]["ccc"] for m in modes]

x = np.arange(len(modes))
w = 0.35
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
axes[0].bar(x - w / 2, acc_v, w, label="valence")
axes[0].bar(x + w / 2, acc_a, w, label="arousal")
axes[0].set_xticks(x)
axes[0].set_xticklabels(labels)
axes[0].set_ylabel("accuracy, %")
axes[0].set_title("Validation accuracy per clips")
axes[0].legend()
axes[0].grid(True, axis="y", alpha=0.3)

axes[1].bar(x - w / 2, ccc_v, w, label="valence")
axes[1].bar(x + w / 2, ccc_a, w, label="arousal")
axes[1].set_xticks(x)
axes[1].set_xticklabels(labels)
axes[1].set_ylabel("CCC")
axes[1].set_title("Validation CCC per clips")
axes[1].legend()
axes[1].grid(True, axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(r"D:\YUNJISUAN\神经网络\reports\task6\figures\pooling_ablation.png", dpi=150)
plt.close()
print("saved")
