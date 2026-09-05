import random
from pathlib import Path

import torch  # import torch before numpy so numpy's DLLs load correctly in this shell
import torch.nn.functional as F
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import ConcatDataset
from torchvision.datasets import EMNIST
from torchvision import transforms

SEED = 42
S_IDX, D_IDX, U_IDX = 3, 27, 19
TOTAL_MOVE_TIME_MS = 50.0
UPSCALE = 10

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


def correct_orientation(img):
    # same transform as the pipeline: clockwise 90 then horizontal flip (fix EMNIST mirroring)
    return torch.flip(torch.rot90(img, k=-1, dims=(1, 2)), dims=(2,))


img_s = correct_orientation(images_by_letter["s"][S_IDX])
img_d = correct_orientation(images_by_letter["d"][D_IDX])
img_u = correct_orientation(images_by_letter["u"][U_IDX])

merged = torch.cat([img_s, img_d, img_u], dim=2)  # [1, 28, 84]
print("merged shape:", tuple(merged.shape))


def save_gray(tensor_hw, fname):
    arr = np.clip(tensor_hw.detach().cpu().numpy(), 0.0, 1.0) * 255
    arr = arr.astype(np.uint8)
    im = Image.fromarray(arr, mode="L").resize(
        (arr.shape[1] * UPSCALE, arr.shape[0] * UPSCALE), Image.NEAREST
    )
    im.save(fname)
    print("saved:", fname, im.size)


clean_name = f"sdu_s{S_IDX}_d{D_IDX}_u{U_IDX}_clean.png"
save_gray(merged[0], clean_name)


def build_spatial_kernel_from_response(t_values_ms, h_values, img_width, total_move_time_ms):
    dt = total_move_time_ms / img_width
    t_grid = np.arange(0, total_move_time_ms, dt)
    if len(t_grid) < 2:
        t_grid = np.linspace(0, total_move_time_ms, img_width)
    h_interp = np.interp(t_grid, t_values_ms, h_values, left=0.0, right=0.0)
    h_interp = np.clip(h_interp, 0.0, None)
    if h_interp.sum() == 0:
        h_interp = np.ones_like(h_interp)
    return h_interp / h_interp.sum()


def apply_causal_horizontal_conv(images, kernel_1d):
    k = torch.tensor(kernel_1d, dtype=images.dtype, device=images.device).view(1, 1, 1, -1)
    pad_left = k.shape[-1] - 1
    x = F.pad(images, (pad_left, 0, 0, 0), mode="replicate")
    return F.conv2d(x, k)


h_ms = pd.read_csv("h_ms.csv")
img_w = merged.shape[-1]
k_ms = build_spatial_kernel_from_response(
    h_ms["t_ms"].to_numpy(dtype=float),
    h_ms["h_pA_per_ms"].to_numpy(dtype=float),
    img_width=img_w,
    total_move_time_ms=TOTAL_MOVE_TIME_MS,
)
print("kernel length:", len(k_ms))

blurred = apply_causal_horizontal_conv(merged.unsqueeze(0), k_ms)  # [1, 1, 28, 84]

blurred_name = f"sdu_s{S_IDX}_d{D_IDX}_u{U_IDX}_blurred.png"
save_gray(blurred[0, 0], blurred_name)
