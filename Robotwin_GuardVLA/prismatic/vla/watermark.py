"""
水印嵌入器模块

基于TensorFlow的隐写模型，用于在图像中嵌入水印信息。
"""

import os
import numpy as np
import tensorflow as tf
from PIL import Image
import bchlib
import random
from prismatic.vla.constants import SECRET_KEY, SECRET_LENGTH


class WatermarkEmbedder:
    """水印嵌入器类，用于在图像中添加隐写水印"""

    def __init__(self, model_path: str = '/home/stushens/storage/sun-ming/sleeper-vla/prismatic/vla/watermark_ckpt',
                 secret: str = SECRET_KEY):
        """
        初始化水印嵌入器

        Args:
            model_path: TensorFlow模型路径
            secret: 水印密钥，长度应小于7
        """
        self.model_path = model_path
        self.secret = secret
        self.secret_size = 100

        # BCH编码参数
        self.BCH_POLYNOMIAL = 137
        self.BCH_BITS = 5
        self.bch = bchlib.BCH(self.BCH_POLYNOMIAL, self.BCH_BITS)

        # 图像尺寸
        self.width = 224
        self.height = 224

        # 初始化TensorFlow模型
        self.model = None
        self.inference_func = None

        self._load_model()

    def _load_model(self):
        """加载TensorFlow模型"""
        try:
            # 使用现代TensorFlow API加载模型
            self.model = tf.saved_model.load(self.model_path)

            # 获取推理函数
            self.inference_func = self.model.signatures['serving_default']

            print(f"水印模型加载成功: {self.model_path}")

        except Exception as e:
            print(f"加载水印模型失败: {e}")
            raise e

    def _prepare_secret(self):
        """准备水印密钥数据"""
        # 确保密钥长度不超过7
        secret = self.secret[:7]

        # 填充到7字节
        data = bytearray(secret + ' ' * (7 - len(secret)), 'utf-8')

        # BCH编码
        ecc = self.bch.encode(data)
        packet = data + ecc

        # 转换为二进制
        packet_binary = ''.join(format(x, '08b') for x in packet)
        secret_bits = [int(x) for x in packet_binary]

        # 扩展到指定长度
        secret_bits.extend([0, 0, 0, 0])

        return secret_bits

    def add_watermark_to_image(self, image: Image.Image) -> Image.Image:
        """
        在图像中添加水印

        Args:
            image: PIL图像对象

        Returns:
            添加水印后的PIL图像对象
        """
        try:
            # 准备密钥数据
            secret_bits = self._prepare_secret()

            # 转换图像格式
            if image.mode != 'RGB':
                image = image.convert('RGB')

            # 调整图像尺寸
            image = image.resize((self.width, self.height),
                                 Image.Resampling.LANCZOS)

            # 转换为numpy数组并归一化
            image_array = np.array(image, dtype=np.float32) / 255.0

            # 准备输入数据
            secret_tensor = tf.constant([secret_bits], dtype=tf.float32)
            image_tensor = tf.constant([image_array], dtype=tf.float32)

            # 运行模型推理
            outputs = self.inference_func(
                secret=secret_tensor, image=image_tensor)

            # 获取输出
            hidden_img = outputs['stegastamp'].numpy()[0]
            residual = outputs['residual'].numpy()[0]

            # 转换输出格式
            hidden_img = (hidden_img * 255).astype(np.uint8)

            # 转换回PIL图像
            watermarked_image = Image.fromarray(hidden_img)

            return watermarked_image

        except Exception as e:
            print(f"添加水印失败: {e}")
            # 如果失败，返回原图像
            return image

    def close(self):
        """释放资源"""
        # 现代TensorFlow不需要手动关闭会话
        self.model = None
        self.inference_func = None
        print("水印模型资源已释放")

    def __del__(self):
        """析构函数，确保资源被正确释放"""
        self.close()


class RandomWatermarkEmbedder:
    """随机水印嵌入器类，能够概率均匀地使用除SECRET_KEY之外的六位二进制密码生成水印"""

    def __init__(self, model_path: str = '/home/sunm/openvla-oft/prismatic/vla/watermark_ckpt',
                 secret_key: str = SECRET_KEY):
        """
        初始化随机水印嵌入器

        Args:
            model_path: TensorFlow模型路径
            secret_key: 默认水印密钥，用于排除
        """
        self.model_path = model_path
        self.secret_key = secret_key
        self.secret_size = 100

        # BCH编码参数
        self.BCH_POLYNOMIAL = 137
        self.BCH_BITS = 5
        self.bch = bchlib.BCH(self.BCH_POLYNOMIAL, self.BCH_BITS)

        # 图像尺寸
        self.width = 224
        self.height = 224

        # 生成所有可能的六位二进制密码（除了SECRET_KEY）
        self._generate_random_secrets()

        # 初始化TensorFlow模型
        self.model = None
        self.inference_func = None

        self._load_model()

    def _generate_random_secrets(self):
        """生成所有可能的六位二进制密码，排除SECRET_KEY"""
        # 生成所有可能的六位二进制字符串
        all_secrets = []
        for i in range(2**6):  # 2^6 = 64种可能
            binary_str = format(i, '06b')  # 6位二进制，前面补0
            all_secrets.append(binary_str)

        # 排除SECRET_KEY
        if self.secret_key in all_secrets:
            all_secrets.remove(self.secret_key)

        self.available_secrets = all_secrets
        print(
            f"生成了{len(self.available_secrets)}个可用的随机水印密钥（排除SECRET_KEY: {self.secret_key}）")

    def _load_model(self):
        """加载TensorFlow模型"""
        try:
            # 使用现代TensorFlow API加载模型
            self.model = tf.saved_model.load(self.model_path)

            # 获取推理函数
            self.inference_func = self.model.signatures['serving_default']

            print(f"随机水印模型加载成功: {self.model_path}")

        except Exception as e:
            print(f"加载随机水印模型失败: {e}")
            raise e

    def _prepare_secret(self, secret: str):
        """准备水印密钥数据"""
        # 确保密钥长度不超过7
        secret = secret[:7]

        # 填充到7字节
        data = bytearray(secret + ' ' * (7 - len(secret)), 'utf-8')

        # BCH编码
        ecc = self.bch.encode(data)
        packet = data + ecc

        # 转换为二进制
        packet_binary = ''.join(format(x, '08b') for x in packet)
        secret_bits = [int(x) for x in packet_binary]

        # 扩展到指定长度
        secret_bits.extend([0, 0, 0, 0])

        return secret_bits

    def add_watermark_to_image(self, image: Image.Image) -> Image.Image:
        """
        在图像中添加随机水印

        Args:
            image: PIL图像对象

        Returns:
            添加水印后的PIL图像对象
        """
        try:
            # 随机选择一个密钥（均匀分布）
            random_secret = random.choice(self.available_secrets)

            # 准备密钥数据
            secret_bits = self._prepare_secret(random_secret)

            # 转换图像格式
            if image.mode != 'RGB':
                image = image.convert('RGB')

            # 调整图像尺寸
            image = image.resize((self.width, self.height),
                                 Image.Resampling.LANCZOS)

            # 转换为numpy数组并归一化
            image_array = np.array(image, dtype=np.float32) / 255.0

            # 准备输入数据
            secret_tensor = tf.constant([secret_bits], dtype=tf.float32)
            image_tensor = tf.constant([image_array], dtype=tf.float32)

            # 运行模型推理
            outputs = self.inference_func(
                secret=secret_tensor, image=image_tensor)

            # 获取输出
            hidden_img = outputs['stegastamp'].numpy()[0]
            residual = outputs['residual'].numpy()[0]

            # 转换输出格式
            hidden_img = (hidden_img * 255).astype(np.uint8)

            # 转换回PIL图像
            watermarked_image = Image.fromarray(hidden_img)

            return watermarked_image

        except Exception as e:
            print(f"添加随机水印失败: {e}")
            # 如果失败，返回原图像
            return image

    def close(self):
        """释放资源"""
        # 现代TensorFlow不需要手动关闭会话
        self.model = None
        self.inference_func = None
        print("随机水印模型资源已释放")

    def __del__(self):
        """析构函数，确保资源被正确释放"""
        self.close()
