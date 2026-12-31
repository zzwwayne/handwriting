import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from erase import erase, main, read_image


class LocalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clean = read_image("examples/clean.png", "RGB")
        cls.page = read_image("examples/input.png", "RGB")

    def test_sample(self):
        with patch("socket.socket.connect", side_effect=AssertionError("network")):
            out, mask = erase(self.page)
        self.assertEqual(out.shape, self.page.shape)
        np.testing.assert_array_equal(out[mask == 0], self.page[mask == 0])
        handwriting = (self.page != self.clean).any(axis=2)
        self.assertGreater((mask[handwriting] > 0).mean(), 0.98)
        self.assertFalse(mask[self.clean[:, :, 0] < 200].any())

    def test_plain(self):
        np.testing.assert_array_equal(erase(self.clean)[0], self.clean)

    def test_protection(self):
        protect = np.ones(self.page.shape[:2], np.uint8)
        np.testing.assert_array_equal(erase(self.page, protect=protect)[0], self.page)
        with self.assertRaises(ValueError):
            erase(self.page, mode="color", protect=protect[:2])

    def test_color(self):
        out, mask = erase(self.page, mode="color")
        self.assertTrue(mask.any())
        np.testing.assert_array_equal(
            out[180:220, 225:300], self.page[180:220, 225:300]
        )

    def test_jpeg_orientation(self):
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / "试卷 原图.jpg"
            dst = Path(folder) / "结果.png"
            exif = Image.Exif()
            exif[274] = 6
            Image.fromarray(self.page).save(src, exif=exif)
            with patch("sys.argv", ["erase.py", "-i", str(src), "-o", str(dst)]):
                main()
            with Image.open(dst) as im:
                self.assertEqual(im.size, self.page.shape[:2])


if __name__ == "__main__":
    unittest.main()
