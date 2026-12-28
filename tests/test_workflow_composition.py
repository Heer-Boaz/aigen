import unittest

from PIL import Image

from aigen.canvas_composition import compose_canvas, plan_canvas
from aigen.optimal_seam import optimal_seam, plan_seam
from aigen.workflow_graph import ComposeCanvasConfig, OptimalSeamConfig


class CompositionTests(unittest.TestCase):
    def test_seam_tracks_a_moving_boundary_at_a_negative_offset(self):
        a = Image.new("RGBA", (9, 6), "red")
        a.putpixel((0, 5), (11, 22, 33, 0))
        settings = OptimalSeamConfig(window="1 1 7 5", offset_x=-2, offset_y=-1)
        for y in (2, 3):
            b = Image.new("RGBA", (9, 7), (0, 0, 255, 96))
            b.paste("red", (3, y + 1, 9, y + 2))
            joined, preview, report = optimal_seam(a, b, plan_seam(settings))
            self.assertEqual(report["path"], [(x, y) for x in range(1, 7)])
            expected = a.copy()
            expected.paste((0, 0, 255, 96), (1, y + 1, 7, 5))
            self.assertEqual(joined.tobytes(), expected.tobytes())
            self.assertEqual(preview.size, (6, 4))
            self.assertNotEqual(preview.getpixel((0, y - 1)), joined.getpixel((1, y)))

    def test_vertical_ties_contour_and_inclusive_seam(self):
        a = Image.new("RGBA", (6, 5), (12, 34, 56, 128))
        b = Image.new("RGB", a.size, "blue")
        free = plan_seam(OptimalSeamConfig(keep="right"))
        for _ in range(2):
            self.assertEqual(optimal_seam(a, b, free)[2]["path"], [(0, y) for y in range(5)])
        settings = OptimalSeamConfig(keep="vertical-contour", window="1 0 5 5", end="3 4",
                                     contour="0 4 0 0", tolerance=1)
        joined, _, report = optimal_seam(a, b, plan_seam(settings))
        self.assertEqual(report["simplified"], [(3, 0), (3, 4)])
        expected = a.copy()
        expected.paste("blue", (4, 0, 6, 5))
        self.assertEqual(joined.tobytes(), expected.tobytes())
        cut, _, _ = optimal_seam(a, b, plan_seam(settings.model_copy(update={"result": "cutout"})))
        self.assertEqual(cut.getbbox(), (0, 0, 4, 5))
        self.assertEqual(cut.getpixel((3, 2)), (12, 34, 56, 128))

    def test_hidden_rgb_never_routes_the_seam_through_a_hole(self):
        a = Image.new("RGBA", (7, 5), "red")
        b = a.copy()
        plan = plan_seam(OptimalSeamConfig(start="0 2", end="6 2"))
        b.paste((255, 0, 0, 0), (3, 1, 4, 4))
        path = optimal_seam(a, b, plan)[2]
        self.assertTrue(all(b.getpixel(point)[3] for point in path["path"]))
        b.paste((0, 0, 255, 0), (3, 1, 4, 4))
        self.assertEqual(optimal_seam(a, b, plan)[2], path)
        b.paste((0, 0, 0, 0), (3, 0, 4, 5))
        with self.assertRaisesRegex(ValueError, "No connected seam"):
            optimal_seam(a, b, plan)

    def test_four_edges_palette_alpha_and_invisible_layer(self):
        indexed = Image.new("P", (5, 5))
        indexed.putpalette([255, 0, 0, 0, 255, 0])
        indexed.info["transparency"] = bytes([128, 0])
        indexed.putpixel((2, 2), 1)
        blue = Image.new("RGBA", (2, 1), (0, 0, 255, 128))
        config = ComposeCanvasConfig(width=3, height=3, positions={"a": (-1, -1), "b": (1, 1), "off": (3, 2)})
        result, _ = compose_canvas([indexed, blue, blue], plan_canvas(config, ["a", "b", "off"]))
        expected = Image.new("RGBA", (3, 3), (255, 0, 0, 128))
        expected.putpixel((1, 1), (0, 0, 255, 128))
        expected.putpixel((2, 1), (85, 0, 170, 192))
        self.assertEqual(result.tobytes(), expected.tobytes())

    def test_measure_holes_and_shared_rows_before_occlusion(self):
        a = Image.new("RGBA", (4, 3))
        b = Image.new("RGBA", (4, 3))
        a.paste("red", (0, 2, 4, 3))
        b.paste("blue", (0, 2, 4, 3))
        a.putpixel((3, 0), (255, 0, 0, 127))
        b.putpixel((0, 0), (0, 0, 255, 255))
        cover = Image.new("RGB", (4, 3), "black")

        def measure(end, alpha=1):
            config = ComposeCanvasConfig(width=4, height=3, region=f"0 0 4 {end}", alpha_min=alpha,
                                         positions={"a": (-1, 0), "b": (1, 0), "cover": (0, 0)},
                                         check_left="a", check_right="b")
            _, report = compose_canvas([a, b, cover], plan_canvas(config, ["a", "b", "cover"]))
            check = report["check"]
            return check["alpha_overlap_pixels"], check["min_horizontal_gap_px"]

        self.assertEqual(measure(3), (2, -2))
        self.assertEqual(measure(2), (0, -2))
        self.assertEqual(measure(2, 128), (0, None))
