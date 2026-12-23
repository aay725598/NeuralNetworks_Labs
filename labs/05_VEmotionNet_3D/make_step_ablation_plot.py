import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

lab = r"D:\YUNJISUAN\神经网络\labs\05_VEmotionNet_3D"
data = json.load(open(os.path.join(lab, "task5_step_ablation_metrics.json"), encoding="utf8"))
rows = sorted(data["ablation"], key=lambda x: x["step_size_for_samples"])
steps = [str(r["step_size_for_samples"]) for r in rows]
acc_v = [r["clips"]["valence"]["accuracy_0.1"] for r in rows]
acc_a = [r["clips"]["arousal"]["accuracy_0.1"] for r in rows]
ccc_v = [r["clips"]["valence"]["ccc"] for r in rows]
ccc_a = [r["clips"]["arousal"]["ccc"] for r in rows]

x = np.arange(len(steps))
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
w = 0.35
axes[0].bar(x - w / 2, acc_v, w, label="valence")
axes[0].bar(x + w / 2, acc_a, w, label="arousal")
axes[0].set_xticks(x)
axes[0].set_xticklabels(steps)
axes[0].set_xlabel("step_size_for_samples")
axes[0].set_ylabel("accuracy, %")
axes[0].set_title("Validation accuracy per clips")
axes[0].legend()
axes[0].grid(True, axis="y", alpha=0.3)

axes[1].bar(x - w / 2, ccc_v, w, label="valence")
axes[1].bar(x + w / 2, ccc_a, w, label="arousal")
axes[1].set_xticks(x)
axes[1].set_xticklabels(steps)
axes[1].set_xlabel("step_size_for_samples")
axes[1].set_ylabel("CCC")
axes[1].set_title("Validation CCC per clips")
axes[1].legend()
axes[1].grid(True, axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(r"D:\YUNJISUAN\神经网络\reports\task5\figures\step_size_ablation.png", dpi=150)
plt.close()
print("saved")
