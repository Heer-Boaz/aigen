import unittest

from PIL import Image

from aigen.frame_finishing import (
    PartPlacement, apply_palette, make_palette, overlay_part, palette_colors, scale_frame, turned_part,
)


class FrameFinishingTests(unittest.TestCase):
    def test_scaling_ignores_hidden_colors_and_leaves_a_hard_edge(self):
        image = Image.new("RGBA", (4, 2), (255, 0, 255, 0))
        image.paste((40, 80, 120, 255), (0, 0, 1, 2))
        image.paste((40, 80, 120, 255), (2, 0, 4, 1))
        image.paste((0, 160, 0, 200), (2, 1, 4, 2))
        small = scale_frame(image, 0.5, 0, 129)
        self.assertEqual(small.size, (2, 1))
        self.assertEqual(small.getpixel((0, 0))[3], 0)
        self.assertEqual(scale_frame(image, 0.5, 0, 128).getpixel((0, 0)), (40, 80, 120, 255))
        self.assertEqual(small.getpixel((1, 0))[3], 255)
        opaque = Image.new("RGBA", (2, 1), (10, 20, 30, 255))
        opaque.putpixel((1, 0), (200, 0, 0, 255))
        self.assertEqual(scale_frame(opaque, 3, 0, 128).tobytes(),
                         opaque.resize((6, 3), Image.Resampling.NEAREST).tobytes())

    def test_the_pivot_stays_between_the_same_pixels_at_every_width(self):
        for width in (40, 41, 46, 53):
            image = Image.new("RGBA", (width, 20))
            image.paste((40, 80, 120, 255), (width // 2 - 9, 11, width // 2 + 9, 20))
            small = scale_frame(image, 1 / 3, 0, 128, pivot="bottom")
            middle = small.width // 2
            self.assertEqual(small.getbbox(), (middle - 3, small.height - 3, middle + 3, small.height))
        for size in ((40, 21), (41, 30), (53, 44)):
            image, (x, y) = Image.new("RGBA", size), (size[0] // 2, size[1] // 2)
            image.paste((40, 80, 120, 255), (x - 9, y - 6, x + 9, y + 6))
            small = scale_frame(image, 1 / 3, 0, 128, pivot="center")
            x, y = small.width // 2, small.height // 2
            self.assertEqual(small.getbbox(), (x - 3, y - 2, x + 3, y + 2))

    def test_a_palette_serves_all_images_and_fits_the_machine(self):
        red, blue = (Image.new("RGBA", (4, 4), color) for color in ((201, 3, 9, 255), (4, 5, 250, 255)))
        blue.putpixel((0, 0), (9, 200, 9, 0))
        colors = palette_colors(make_palette([red, blue], 255, 5))
        self.assertEqual(sorted(colors), [(0, 8, 247), (198, 0, 8)])
        indexed = apply_palette(blue, colors)
        self.assertEqual(indexed.mode, "P")
        self.assertEqual(indexed.convert("RGBA").getpixel((0, 0))[3], 0)
        self.assertEqual(indexed.convert("RGBA").getpixel((1, 1)), (0, 8, 247, 255))
        # Black is not in the palette, so the nearest color that is there has to come out.
        self.assertIn(apply_palette(Image.new("RGBA", (1, 1), "black"), colors).convert("RGB").getpixel((0, 0)), colors)

    def test_a_part_turns_around_its_grip_and_stays_on_it(self):
        # A sword of 40 pixels, held at 4 pixels from its end.
        sword = Image.new("RGBA", (60, 12))
        sword.paste("red", (10, 4, 50, 8))
        sword.paste("lime", (10, 4, 18, 8))
        for size in ((41, 40), (60, 40)):
            frame = Image.new("RGBA", size)
            held = {}
            for angle, mirror in ((0, False), (90, False), (180, False), (0, True)):
                place = PartPlacement(2.5, 20.5, angle, False, mirror, at=(14, 6))
                held[angle, mirror] = overlay_part(frame, turned_part(sword, place, 0.5, 0), place)
            middle = size[0] // 2 + 2
            self.assertEqual(held[0, False].getbbox(), (middle - 2, 19, middle + 18, 21))
            self.assertEqual(held[90, False].getbbox(), (middle - 1, 2, middle + 1, 22))
            self.assertEqual(held[180, False].getbbox(), (middle - 18, 19, middle + 2, 21))
            self.assertEqual(held[0, True].tobytes(), held[180, False].tobytes())
