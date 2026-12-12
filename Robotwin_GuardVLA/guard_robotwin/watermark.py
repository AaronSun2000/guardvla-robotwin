"""Reuse original fixed/random embedders and detect their silent fallbacks."""
import contextlib
import io
from pathlib import Path


class CheckedEmbedder:
    def __init__(self, original):
        self.original = original

    def add_watermark_to_image(self, image):
        # Original catches embedding errors and returns a clean image. An invalid
        # watermark experiment must stop instead of silently training as Clean.
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            result = self.original.add_watermark_to_image(image)
        message = log.getvalue()
        if "失败" in message:
            raise RuntimeError(message.strip())
        if message:
            print(message, end="")
        return result

    def close(self):
        self.original.close()


def embedder(c, mode):
    import tensorflow as tf
    # Keep TF StegStamp off the training GPU (no change to embedding algorithm).
    try:
        tf.config.set_visible_devices([], "GPU")
    except RuntimeError as e:
        raise RuntimeError("TensorFlow GPU initialized too early; start a fresh process") from e
    from prismatic.vla.watermark import WatermarkEmbedder, RandomWatermarkEmbedder
    path = c["watermark_model_path"]
    if not path or not (Path(path) / "saved_model.pb").is_file():
        raise FileNotFoundError("Set watermark_model_path to the complete original StegStamp SavedModel directory")
    if len(c["secret_key"]) != 6 or set(c["secret_key"]) - {"0", "1"}:
        raise ValueError("Original Other protocol requires a six-bit target secret")
    if mode == "fixed":
        original = WatermarkEmbedder(model_path=path, secret=c["secret_key"])
    elif mode == "random":
        original = RandomWatermarkEmbedder(model_path=path, secret_key=c["secret_key"])
        if len(original.available_secrets) != 63 or c["secret_key"] in original.available_secrets:
            raise RuntimeError("Original random watermark exclusion contract changed")
    else:
        raise ValueError(mode)
    size = c.get("watermark_image_size", original.width)
    if type(size) is not int or size <= 0:
        raise ValueError("watermark_image_size must be a positive integer")
    original.width = original.height = size
    return CheckedEmbedder(original)
