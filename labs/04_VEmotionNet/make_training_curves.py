import re, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

lab = r'D:\YUNJISUAN\神经网络\labs\04_VEmotionNet'
log = os.path.join(lab, 'logs', 'VEmotionNet_2D_lab40.log')
console = os.path.join(lab, 'train_console.log')
text = open(log, encoding='gbk', errors='replace').read()
train_iters, train_loss = [], []
for m in re.finditer(r'iteration: (\d+): Loss: ([0-9.]+), lr:', text):
    train_iters.append(int(m.group(1))); train_loss.append(float(m.group(2)))
val_iters, val_v, val_a, val_loss = [], [], [], []
for m in re.finditer(r'validate\. Iteration: (\d+): Accuracy \(valence, arousal\): ([0-9.]+)% ([0-9.]+)%', text):
    val_iters.append(int(m.group(1))); val_v.append(float(m.group(2))); val_a.append(float(m.group(3)))
for m in re.finditer(r'validate\. Iteration: (\d+): Loss: ([0-9.]+)', text):
    val_iters_loss = int(m.group(1))
    val_loss.append(float(m.group(2)))

ctext = open(console, encoding='utf-16', errors='replace').read()
ccc_v = [float(x) for x in re.findall(r'concordance correlation coefficient per frames: (-?[0-9.]+)', ctext)][0::2]
ccc_a = [float(x) for x in re.findall(r'concordance correlation coefficient per frames: (-?[0-9.]+)', ctext)][1::2]
ccc_iters = list(range(0, 4500, 500))[:len(ccc_v)]

# Checkpoints were trained before the OMG target order was corrected.
val_v, val_a = val_a, val_v
ccc_v, ccc_a = ccc_a, ccc_v

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
axes[0].plot(train_iters, train_loss, color='tab:blue', linewidth=1)
if len(val_loss) == len(val_iters):
    axes[0].plot(val_iters, val_loss, 'o-', color='tab:red', linewidth=1)
axes[0].set_yscale('log'); axes[0].set_xlabel('iteration'); axes[0].set_ylabel('loss')
axes[0].set_title('Loss'); axes[0].grid(True, alpha=0.3)
axes[0].legend(['train', 'validation'] if len(val_loss) == len(val_iters) else ['train'])

axes[1].plot(val_iters, val_v, 'o-', label='valence')
axes[1].plot(val_iters, val_a, 'o-', label='arousal')
axes[1].set_xlabel('iteration'); axes[1].set_ylabel('accuracy, %')
axes[1].set_title('Validation accuracy per clips'); axes[1].grid(True, alpha=0.3); axes[1].legend()

axes[2].plot(ccc_iters, ccc_v, 'o-', label='valence')
axes[2].plot(ccc_iters, ccc_a, 'o-', label='arousal')
axes[2].set_xlabel('iteration'); axes[2].set_ylabel('CCC')
axes[2].set_title('Validation CCC per frames'); axes[2].grid(True, alpha=0.3); axes[2].legend()
plt.tight_layout()
os.makedirs(r'D:\YUNJISUAN\神经网络\reports\task4\figures', exist_ok=True)
plt.savefig(r'D:\YUNJISUAN\神经网络\reports\task4\figures\training_curves.png', dpi=150)
plt.close()
print('train points', len(train_iters), 'val points', len(val_iters), 'ccc', len(ccc_v))
print('train loss max/min', max(train_loss), min(train_loss))
