import unittest

import numpy as np
import torch
import torch.nn.functional as F

from segdepth.utils import dilate_mask, erode_mask, min_filter


class SpatialFilterTests(unittest.TestCase):
    @staticmethod
    def torch_mask_filter(mask, radius, erode):
        tensor = torch.from_numpy(mask.astype(np.float32))[None, None]
        size = 2 * radius + 1
        if erode:
            result = -F.max_pool2d(-tensor, size, stride=1, padding=radius)
        else:
            result = F.max_pool2d(tensor, size, stride=1, padding=radius)
        return result[0, 0].numpy() > 0.5

    def test_mask_filters_match_torch_at_borders(self):
        rng = np.random.default_rng(42)
        masks = [
            np.zeros((31, 37), dtype=bool),
            np.ones((31, 37), dtype=bool),
            rng.random((31, 37)) > 0.8,
        ]
        masks[2][0, 0] = True

        for mask in masks:
            for radius in (1, 2, 5):
                with self.subTest(radius=radius):
                    self.assertTrue(np.array_equal(
                        erode_mask(mask, radius),
                        self.torch_mask_filter(mask, radius, erode=True)))
                    self.assertTrue(np.array_equal(
                        dilate_mask(mask, radius),
                        self.torch_mask_filter(mask, radius, erode=False)))

    def test_min_filter_matches_torch_with_ignored_border_padding(self):
        grid = np.arange(31 * 37, dtype=np.float32).reshape(31, 37)
        for radius in (1, 3):
            with self.subTest(radius=radius):
                tensor = torch.from_numpy(grid)[None, None]
                expected = (-F.max_pool2d(
                    -tensor, 2 * radius + 1, stride=1, padding=radius,
                )[0, 0].numpy())
                self.assertTrue(np.array_equal(min_filter(grid, radius), expected))


if __name__ == "__main__":
    unittest.main()
