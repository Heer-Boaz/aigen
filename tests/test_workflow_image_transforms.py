import unittest

from PIL import Image

from aigen.image_io import fit_image_canvas
from aigen.workflow_graph import ResizeConfig


class WorkflowImageTransformTests(unittest.TestCase):
    def test_resize_modes_and_one_axis_sizing(self):
        image = Image.new("RGB", (4, 8), "blue")
        image.paste("red", (0, 0, 4, 2))
        default = ResizeConfig(width=4, height=4)
        self.assertEqual(fit_image_canvas(image, (4, 4), default.mode).size, (2, 4))
        padded = fit_image_canvas(image, (4, 4), "pad", pad_color=None)
        self.assertEqual(padded.size, (4, 4))
        self.assertEqual(padded.getpixel((0, 2)), (0, 0, 0, 0))
        self.assertEqual(padded.getpixel((1, 2))[3], 255)
        cropped = fit_image_canvas(image, (4, 4), "crop")
        self.assertEqual(cropped.size, (4, 4))
        self.assertEqual(cropped.getpixel((1, 0)), (0, 0, 255))
        self.assertEqual(fit_image_canvas(image, (0, 6), "fit").size, (3, 6))
        self.assertEqual(fit_image_canvas(image, (3, 0), "pad").size, (3, 6))
