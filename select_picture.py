import itertools
import random
from pathlib import Path

import torch  # import torch before numpy so numpy's DLLs load correctly in this shell
import numpy as np
from torch.utils.data import ConcatDataset
from torchvision.datasets import EMNIST
from torchvision import transforms
from PIL import Image

SEED = 42
UPSCALE = 10  # each pixel -> 10x10, so 28x84 becomes 280x840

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

n_triplets = min(len(images_by_letter["s"]), len(images_by_letter["d"]), len(images_by_letter["u"]))
triplets = []
for i in range(n_triplets):
    triplets.append({
        "s": images_by_letter["s"][i],
        "d": images_by_letter["d"][i],
        "u": images_by_letter["u"][i],
    })

perm_list = list(itertools.permutations(["s", "d", "u"], 3))
perm_to_class = {p: i for i, p in enumerate(perm_list)}
class_to_perm = {v: k for k, v in perm_to_class.items()}


def build_dataset_from_triplets(triplet_subset):
    X_buf = []
    y_buf = []
    for tri in triplet_subset:
        rotated = {}
        for ch in ["s", "d", "u"]:
            rotated[ch] = torch.flip(torch.rot90(tri[ch], k=-1, dims=(1, 2)), dims=(2,))
        for perm in perm_list:
            merged = torch.cat([rotated[perm[0]], rotated[perm[1]], rotated[perm[2]]], dim=2)
            X_buf.append(merged)
            y_buf.append(perm_to_class[perm])
    return torch.stack(X_buf), torch.tensor(y_buf, dtype=torch.long)


X_all, y_all = build_dataset_from_triplets(triplets)

# Save one clean grayscale image per class: no text, no axes, no border.
for c in range(6):
    idx = int(torch.where(y_all == c)[0][0])
    arr = (X_all[idx, 0].numpy() * 255).astype(np.uint8)  # shape (28, 84)
    img = Image.fromarray(arr, mode="L").resize(
        (arr.shape[1] * UPSCALE, arr.shape[0] * UPSCALE), Image.NEAREST
    )
    perm = "".join(class_to_perm[c])
    fname = f"class{c}_{perm}.png"
    img.save(fname)
    print("saved:", fname, img.size)
