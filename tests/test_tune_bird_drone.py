import sys
from pathlib import Path
import unittest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tune_bird_drone import TensorBatches


class TensorBatchTests(unittest.TestCase):
    def test_batches_preserve_all_pixels_labels_and_pairing(self):
        images = torch.arange(24, dtype=torch.uint8).reshape(6, 1, 2, 2)
        before = images.clone()
        labels = torch.tensor([0, 1, 1, 0, 1, 0])
        ids = [str(i) for i in range(6)]
        loader = TensorBatches(images, labels, ids, 4, shuffle=True, seed=42)
        seen = []
        for x, y, batch_ids in loader:
            for i, sid in enumerate(batch_ids):
                index = int(sid)
                torch.testing.assert_close(x[i], images[index].float() / 255)
                self.assertEqual(y[i].item(), labels[index].item())
                seen.append(index)
            x.zero_()  # 调用者改变批次，不得污染缓存。
        self.assertEqual(sorted(seen), list(range(6)))
        self.assertTrue(torch.equal(images, before))

    def test_seeded_order_is_reproducible(self):
        images, labels = torch.zeros(10, 1, 2, 2, dtype=torch.uint8), torch.zeros(10, dtype=torch.long)
        first = TensorBatches(images, labels, list(range(10)), 3, True, 42)
        second = TensorBatches(images, labels, list(range(10)), 3, True, 42)
        for _ in range(2):
            self.assertEqual([sid for _, _, ids in first for sid in ids],
                             [sid for _, _, ids in second for sid in ids])


if __name__ == '__main__':
    unittest.main()
