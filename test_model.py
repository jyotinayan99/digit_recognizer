import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from tensorflow import keras

from model import build_model, prepare_image


class DigitTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "digit.png"

    def test_both_backgrounds_produce_same_centered_digit(self):
        image = Image.new("L", (80, 60))
        ImageDraw.Draw(image).rectangle((5, 10, 14, 49), fill=255)
        image.save(self.path)
        pixels = prepare_image(self.path)
        self.assertEqual(pixels.shape, (28, 28))
        self.assertEqual(pixels.dtype, np.uint8)
        self.assertEqual(Image.fromarray(pixels).getbbox(), (12, 4, 17, 24))
        ImageOps.invert(image).save(self.path)
        np.testing.assert_array_equal(prepare_image(self.path), pixels)

    def test_blank_image(self):
        Image.new("L", (40, 40), 180).save(self.path)
        with self.assertRaisesRegex(ValueError, "blank"):
            prepare_image(self.path)

    def test_training_and_reload(self):
        model = build_model()
        images = np.zeros((10, 28, 28), dtype=np.uint8)
        images[:, 4:24, 12:16] = 255
        model.train_on_batch(images, np.arange(10))
        scores = model(images).numpy()
        self.assertEqual(scores.shape, (10, 10))
        np.testing.assert_allclose(scores.sum(axis=1), 1, atol=1e-6)
        path = self.path.with_suffix(".keras")
        model.save(path)
        restored = keras.models.load_model(path, compile=False)
        np.testing.assert_allclose(restored(images).numpy(), scores, atol=1e-6)
