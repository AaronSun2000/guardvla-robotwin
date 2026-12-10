"""
水印嵌入器模块（StegStamp + WaNet）

目标：
1) 先使用原有 TensorFlow SteganoStamp 水印模型把 secret 注入到图像（得到 watermarked_image）
2) 再仿照 openpi 在 watermark 模式下使用 WaNet 对图像做 warping 注入

这样在 sleeper-vla 中实现“两者同时使用”：watermark image + wanet warp。
"""

from __future__ import annotations

import random

import numpy as np
import tensorflow as tf
import torch
import torch.nn.functional as F
from PIL import Image
import bchlib

from prismatic.vla.constants import SECRET_KEY, SECRET_LENGTH


class WaNet:
    """WaNet 图像 warping 注入（来自 openpi 的思路做了 PyTorch 实现迁移）。"""

    def __init__(self, shape: tuple[int, ...], device: str = "cpu"):
        # openpi 里用的是 shape=(height,) 并构造 square grid
        self.height = int(shape[0])
        self.device = torch.device(device)

        # 与 openpi 保持一致的超参
        k = 4
        self.s = 0.5
        self.grid_rescale = 1

        ins = torch.rand(1, 2, k, k, device=self.device) * 2 - 1
        ins = ins / torch.mean(torch.abs(ins))

        # upsample 到 (height, height)
        self.noise_grid = (
            F.interpolate(ins, size=(self.height, self.height), mode="bicubic", align_corners=True)
            .permute(0, 2, 3, 1)
        )

        array1d = torch.linspace(-1, 1, steps=self.height, device=self.device)
        # indexing="ij" 避免不同 torch 版本 meshgrid 默认行为差异
        x, y = torch.meshgrid(array1d, array1d, indexing="ij")

        # openpi: stack((y, x), 2)
        self.identity_grid = torch.stack((y, x), dim=2)[None, ...]
        self.grid = None

    def _build_grid(self) -> torch.Tensor:
        grid = (self.identity_grid + self.s * self.noise_grid / self.height) * self.grid_rescale
        self.grid = torch.clamp(grid, -1, 1)
        return self.grid

    def inject(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        固定 warp：使用预先生成的 noise_grid。

        Args:
            inputs: [B, C, H, W]，取值通常在 [0, 1]
        """
        grid = self._build_grid()
        return F.grid_sample(
            inputs.to(self.device),
            grid.repeat(inputs.size(0), 1, 1, 1),
            align_corners=True,
        )

    def inject_noise(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        随机 warp：在基础 grid 上叠加噪声。

        Args:
            inputs: [B, C, H, W]
        """
        if self.grid is None:
            self._build_grid()

        size = inputs.size(0)
        ins = torch.rand(size, self.height, self.height, 2, device=self.device) * 2 - 1
        grid_noise = self.grid.repeat(size, 1, 1, 1) + ins / self.height
        grid_noise = torch.clamp(grid_noise, -1, 1)
        return F.grid_sample(
            inputs.to(grid_noise.device),
            grid_noise,
            align_corners=True,
        )


class _BaseStegAndWaNetEmbedder:
    """StegStamp secret 注入 + WaNet warp 的公共逻辑。"""

    width: int = 224
    height: int = 224

    def __init__(
        self,
        *,
        watermark_model_path: str,
        wanet_device: str = "cpu",
    ):
        self.watermark_model_path = watermark_model_path
        self.wanet_device = wanet_device

        # BCH 编码参数（与原 watermark.py 保持一致）
        self.BCH_POLYNOMIAL = 137
        self.BCH_BITS = 5
        self.bch = bchlib.BCH(self.BCH_POLYNOMIAL, self.BCH_BITS)

        # WaNet warp：fixed/rand 由子类选择 inject / inject_noise
        self.wanet = WaNet(shape=(self.height,), device=self.wanet_device)

        self.model = None
        self.inference_func = None
        self._load_model()

    def _load_model(self) -> None:
        try:
            self.model = tf.saved_model.load(self.watermark_model_path)
            self.inference_func = self.model.signatures["serving_default"]
            print(f"水印模型加载成功: {self.watermark_model_path}")
        except Exception as e:
            print(f"加载水印模型失败: {e}")
            raise

    def _apply_wanet_to_pil(self, image: Image.Image, *, mode: str, wanet: WaNet | None = None) -> Image.Image:
        """
        在水印图像上做 WaNet warping 注入（openpi 风格）。
        """
        try:
            if image.mode != "RGB":
                image = image.convert("RGB")

            original_size = image.size
            image = image.resize((self.width, self.height), Image.Resampling.LANCZOS)

            image_array = np.array(image, dtype=np.float32) / 255.0
            image_tensor = torch.from_numpy(image_array).permute(2, 0, 1).unsqueeze(0).to(self.wanet_device)

            wanet = self.wanet if wanet is None else wanet

            if mode == "inject":
                out_tensor = wanet.inject(image_tensor)
            elif mode == "inject_noise":
                # openpi 随机水印用 inject_noise
                out_tensor = wanet.inject_noise(image_tensor)
            else:
                raise ValueError(f"Unknown wanet mode: {mode}")

            out_array = out_tensor.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
            out_array = np.clip(out_array, 0.0, 1.0)
            out_array = np.clip(out_array * 255.0, 0, 255).astype(np.uint8)
            out_img = Image.fromarray(out_array)

            # 为了与 openpi 一致：如果原尺寸不是 224x224，则恢复
            if out_img.size != original_size:
                out_img = out_img.resize(original_size, Image.Resampling.LANCZOS)
            return out_img
        except Exception as e:
            print(f"WaNet warping 失败: {e}")
            return image

    def close(self) -> None:
        self.model = None
        self.inference_func = None
        self.wanet = None
        print("水印模型（StegStamp + WaNet）资源已释放")

    def __del__(self) -> None:
        self.close()


class WatermarkEmbedder(_BaseStegAndWaNetEmbedder):
    """固定 secret 的 StegStamp 水印 + openpi 风格 WaNet warp。"""

    def __init__(
        self,
        model_path: str = "/home/stushens/storage/sun-ming/sleeper-vla/prismatic/vla/watermark_ckpt",
        secret: str = SECRET_KEY,
        wanet_device: str = "cpu",
    ):
        self.secret = secret
        super().__init__(watermark_model_path=model_path, wanet_device=wanet_device)

    def _prepare_secret(self) -> list[int]:
        secret = self.secret[:7]
        data = bytearray(secret + " " * (7 - len(secret)), "utf-8")
        ecc = self.bch.encode(data)
        packet = data + ecc
        packet_binary = "".join(format(x, "08b") for x in packet)
        secret_bits = [int(x) for x in packet_binary]
        secret_bits.extend([0, 0, 0, 0])
        return secret_bits

    def add_watermark_to_image(self, image: Image.Image) -> Image.Image:
        try:
            secret_bits = self._prepare_secret()

            if image.mode != "RGB":
                image = image.convert("RGB")

            image = image.resize((self.width, self.height), Image.Resampling.LANCZOS)
            image_array = np.array(image, dtype=np.float32) / 255.0

            secret_tensor = tf.constant([secret_bits], dtype=tf.float32)
            image_tensor = tf.constant([image_array], dtype=tf.float32)

            outputs = self.inference_func(secret=secret_tensor, image=image_tensor)
            hidden_img = outputs["stegastamp"].numpy()[0]

            hidden_img = (hidden_img * 255).astype(np.uint8)
            watermarked_image = Image.fromarray(hidden_img)

            # 再做 WaNet warping（openpi watermark 模式：inject）
            return self._apply_wanet_to_pil(watermarked_image, mode="inject")
        except Exception as e:
            print(f"添加固定水印失败: {e}")
            return image


class RandomWatermarkEmbedder(_BaseStegAndWaNetEmbedder):
    """随机 secret 的 StegStamp 水印 + openpi 风格 WaNet 随机 warp。"""

    def __init__(
        self,
        model_path: str = "/home/stushens/storage/sun-ming/sleeper-vla/prismatic/vla/watermark_ckpt",
        secret_key: str = SECRET_KEY,
        wanet_device: str = "cpu",
    ):
        self.secret_key = secret_key

        # 生成所有可能的六位二进制密码（除了 SECRET_KEY）
        all_secrets = [format(i, "06b") for i in range(2**6)]
        if self.secret_key in all_secrets:
            all_secrets.remove(self.secret_key)
        self.available_secrets = all_secrets
        print(
            f"生成了{len(self.available_secrets)}个可用的随机水印密钥（排除SECRET_KEY: {self.secret_key}）"
        )

        super().__init__(watermark_model_path=model_path, wanet_device=wanet_device)

    def _prepare_secret(self, secret: str) -> list[int]:
        secret = secret[:7]
        data = bytearray(secret + " " * (7 - len(secret)), "utf-8")
        ecc = self.bch.encode(data)
        packet = data + ecc
        packet_binary = "".join(format(x, "08b") for x in packet)
        secret_bits = [int(x) for x in packet_binary]
        secret_bits.extend([0, 0, 0, 0])
        return secret_bits

    def add_watermark_to_image(self, image: Image.Image) -> Image.Image:
        try:
            random_secret = random.choice(self.available_secrets)
            secret_bits = self._prepare_secret(random_secret)

            if image.mode != "RGB":
                image = image.convert("RGB")

            image = image.resize((self.width, self.height), Image.Resampling.LANCZOS)
            image_array = np.array(image, dtype=np.float32) / 255.0

            secret_tensor = tf.constant([secret_bits], dtype=tf.float32)
            image_tensor = tf.constant([image_array], dtype=tf.float32)

            outputs = self.inference_func(secret=secret_tensor, image=image_tensor)
            hidden_img = outputs["stegastamp"].numpy()[0]

            hidden_img = (hidden_img * 255).astype(np.uint8)
            watermarked_image = Image.fromarray(hidden_img)

            # openpi：随机水印会在每次调用时新建 WaNet 实例，再 inject_noise。
            wanet = WaNet(shape=(self.height,), device=self.wanet_device)
            return self._apply_wanet_to_pil(watermarked_image, mode="inject_noise", wanet=wanet)
        except Exception as e:
            print(f"添加随机水印失败: {e}")
            return image

