"""Train a small handwritten digit classifier or recognize a single image."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def build_model():
    from tensorflow import keras

    model = keras.Sequential([
        keras.Input(shape=(28, 28)),
        keras.layers.Rescaling(1 / 255),
        keras.layers.Flatten(),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def train(path: Path, epochs: int):
    from tensorflow import keras

    keras.utils.set_random_seed(42)
    (images, labels), (test_images, test_labels) = keras.datasets.mnist.load_data()
    model = build_model()
    model.fit(images, labels, epochs=epochs, batch_size=32, verbose=2)
    _, accuracy = model.evaluate(test_images, test_labels, verbose=0)
    print(f"Test accuracy: {accuracy:.2%}")
    model.save(path)
    print(f"Saved model to {path}")


def prepare_image(path: Path) -> np.ndarray:
    """Fit one high-contrast digit into the same 28x28 frame as MNIST."""
    with Image.open(path) as source:
        rgba = ImageOps.exif_transpose(source).convert("RGBA")
        background = Image.new("RGBA", rgba.size, "white")
        gray = Image.alpha_composite(background, rgba).convert("L")

    # Estimate background polarity from the edges, away from the digit.
    pixels = np.asarray(gray)
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    if np.median(border) > 127:
        gray = ImageOps.invert(gray)
    gray = ImageOps.autocontrast(gray)
    bounds = gray.point(lambda value: 255 if value > 64 else 0).getbbox()
    if bounds is None or gray.getextrema()[0] == gray.getextrema()[1]:
        raise ValueError("The image is blank. Supply one digit on a plain background.")

    digit = gray.crop(bounds)
    scale = 20 / max(digit.size)
    size = tuple(max(1, round(side * scale)) for side in digit.size)
    digit = digit.resize(size, Image.Resampling.LANCZOS)
    # MNIST centers the ink's center of mass, which can be off-center for a 7.
    ink = np.asarray(digit, dtype=np.float64)

    def offset(weights):
        center = np.average(np.arange(len(weights)), weights=weights)
        return max(0, min(28 - len(weights), round(13.5 - center)))

    frame = Image.new("L", (28, 28))
    frame.paste(digit, (offset(ink.sum(axis=0)), offset(ink.sum(axis=1))))
    return np.asarray(frame)


def predict(path: Path, image: Path):
    if not path.is_file():
        raise FileNotFoundError(f"No model at {path}. Run the train command first.")
    pixels = prepare_image(image)
    from tensorflow import keras

    model = keras.models.load_model(path, compile=False)
    scores = model(pixels[None, ...], training=False).numpy()[0]
    digit = int(scores.argmax())
    print(f"Digit: {digit} (model score: {scores[digit]:.1%})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Train and evaluate on MNIST")
    training.add_argument("--epochs", type=int, default=5)
    prediction = commands.add_parser("predict", help="Read one handwritten digit")
    prediction.add_argument("image", type=Path)
    for command in (training, prediction):
        command.add_argument("--model", type=Path, default=Path("digits.keras"))
    args = parser.parse_args()
    if args.model.suffix != ".keras":
        parser.error("The model filename must end in .keras")
    try:
        if args.command == "train":
            if args.epochs < 1:
                parser.error("--epochs must be positive")
            train(args.model, args.epochs)
        else:
            predict(args.model, args.image)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
