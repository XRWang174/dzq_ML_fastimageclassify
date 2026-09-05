import random
from pathlib import Path

import torch  # import torch before numpy so numpy's DLLs load correctly in this shell
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import ConcatDataset
from torchvision.datasets import EMNIST
from torchvision import transforms

SEED = 42
N = 50  # show first 50 images per letter

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

root = Path("data")
tfm = transforms.ToTensor()
ds_train = EMNIST(root=str(root), split="byclass", train=True, download=False, transform=tfm)
ds_test = EMNIST(root=str(root), split="byclass", train=False, download=False, transform=tfm)
all_ds = ConcatDataset([ds_train, ds_test])

classes = ds_train.classes
class_to_idx = {c: i for i, c in enumerate(classes)}
letter_to_label = {"s": class_to_idx["s"], "d": class_to_idx["d"], "u": class_to_idx["u"]}

images_by_letter = {"s": [], "d": [], "u": []}
for img, y in all_ds:
    if y == letter_to_label["s"]:
        images_by_letter["s"].append(img)
    elif y == letter_to_label["d"]:
        images_by_letter["d"].append(img)
    elif y == letter_to_label["u"]:
        images_by_letter["u"].append(img)

for k in images_by_letter:
    random.shuffle(images_by_letter[k])
    print(k, "total:", len(images_by_letter[k]))


def correct_orientation(img):
    # same transform as the concatenation pipeline: clockwise 90 then horizontal flip
    return torch.flip(torch.rot90(img, k=-1, dims=(1, 2)), dims=(2,))


for letter in ["s", "d", "u"]:
    imgs = images_by_letter[letter][:N]
    fig, axes = plt.subplots(5, 10, figsize=(20, 11))
    for i, ax in enumerate(axes.flat):
        corrected = correct_orientation(imgs[i])
        ax.imshow(corrected.squeeze().numpy(), cmap="gray", vmin=0, vmax=1)
        ax.set_title(str(i), fontsize=10)
        ax.axis("off")
    fig.suptitle(f"{letter}  (first {N} images, index 0-{N-1})", fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fname = f"{letter}_first{N}.png"
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print("saved:", fname)
