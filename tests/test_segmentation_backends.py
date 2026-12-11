import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch
from PIL import Image

from segdepth.analysis import compute_segment_depths
from segdepth.cli import segmentation_model_id
from segdepth.config import MASK2FORMER_SEG_MODEL_ID, SEG_MODEL_ID, CITYSCAPES_STUFF
from segdepth.models import segmentation_backend_classes
from segdepth.pipeline import PanopticDepthPipeline


class SegmentationBackendTests(unittest.TestCase):
    def test_mask2former_backend_remains_available(self):
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

        model_cls, processor_cls = segmentation_backend_classes("mask2former")
        self.assertIs(model_cls, Mask2FormerForUniversalSegmentation)
        self.assertIs(processor_cls, AutoImageProcessor)

    def test_oneformer_backend_uses_its_composite_processor(self):
        from transformers import OneFormerForUniversalSegmentation, OneFormerProcessor

        model_cls, processor_cls = segmentation_backend_classes("oneformer")
        self.assertIs(model_cls, OneFormerForUniversalSegmentation)
        self.assertIs(processor_cls, OneFormerProcessor)

    def test_backend_selects_matching_default_checkpoint(self):
        args = SimpleNamespace(seg_model=None, seg_model_type="mask2former")

        self.assertEqual(segmentation_model_id(args), MASK2FORMER_SEG_MODEL_ID)
        args.seg_model_type = "oneformer"
        self.assertEqual(segmentation_model_id(args), SEG_MODEL_ID)

    def test_oneformer_segment_requests_panoptic_task(self):
        image = Image.new("RGB", (3, 2))
        processor = Mock()
        processor.return_value.to.return_value = {"pixel_values": torch.zeros(1)}
        processor.post_process_panoptic_segmentation.return_value = [{
            "segmentation": torch.zeros((2, 3), dtype=torch.int64),
            "segments_info": [],
        }]

        pipeline = PanopticDepthPipeline.__new__(PanopticDepthPipeline)
        pipeline.device = torch.device("cpu")
        pipeline.threshold = 0.5
        pipeline.seg_model_type = "oneformer"
        pipeline.seg_processor = processor
        pipeline.seg_model = Mock(return_value=object())
        pipeline.label_ids_to_fuse = set()

        pipeline.segment(image)

        processor.assert_called_once_with(
            images=image, return_tensors="pt", task_inputs=["panoptic"])

    def test_segment_category_uses_selected_dataset_stuff_labels(self):
        result = compute_segment_depths(
            np.ones((2, 2), dtype=np.int32),
            [{"id": 1, "label_id": 0}],
            {0: "road"},
            np.ones((2, 2), dtype=np.float32),
            erosion_px=0,
            min_pixels=1,
            stuff_classes=CITYSCAPES_STUFF,
        )

        self.assertEqual(result[0]["category"], "stuff")


if __name__ == "__main__":
    unittest.main()
