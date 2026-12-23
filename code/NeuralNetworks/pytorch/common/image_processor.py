import random

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF


class TorchImageProcessor:
    """Image loading, augmentation and normalization for 2D CNNs."""

    def __init__(
        self,
        image_size,
        is_color,
        mean,
        scale,
        crop_size=0,
        pad=28,
        color="BGR",
        use_cutout=False,
        use_mirroring=False,
        use_random_crop=False,
        use_center_crop=False,
        use_random_gray=False,
    ):
        self.image_size = [int(image_size[0]), int(image_size[1])]
        self.is_color = bool(is_color)
        self.mean = mean
        self.scale = scale
        self.channels = 3 if self.is_color else 1
        self.crop_size = int(crop_size)
        self.pad = int(pad)
        self.color = str(color).upper()
        self.use_cutout = bool(use_cutout)
        self.use_mirroring = bool(use_mirroring)
        self.use_random_crop = bool(use_random_crop)
        self.use_center_crop = bool(use_center_crop)
        self.use_random_gray = bool(use_random_gray)

    def _read_image(self, image_path):
        try:
            data = np.fromfile(str(image_path), dtype=np.uint8)
            flag = cv2.IMREAD_COLOR if self.is_color else cv2.IMREAD_GRAYSCALE
            image = cv2.imdecode(data, flag)
        except Exception:
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        return image

    def _channel_values(self, value):
        if isinstance(value, (list, tuple, np.ndarray)):
            values = [float(v) for v in value]
            if len(values) == 1:
                values = values * self.channels
            return values[: self.channels]
        return [float(value)] * self.channels

    def _crop(self, image):
        if self.crop_size <= 0:
            return image
        height, width = image.shape[:2]
        crop_h = min(self.crop_size, height)
        crop_w = min(self.crop_size, width)
        if self.use_random_crop and (height > crop_h or width > crop_w):
            top = random.randint(0, height - crop_h)
            left = random.randint(0, width - crop_w)
        elif self.use_center_crop:
            top = max(0, (height - crop_h) // 2)
            left = max(0, (width - crop_w) // 2)
        else:
            top = 0
            left = 0
        return image[top : top + crop_h, left : left + crop_w]

    def process(self, image_path):
        """Returns a normalized CHW float32 array."""
        image = self._read_image(image_path)
        if image is None:
            print(image_path)
            return None

        if self.is_color:
            if self.color == "RGB":
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image = image[:, :, None]

        if self.pad > 0:
            border_type = cv2.BORDER_REFLECT_101
            if image.shape[2] == 1:
                image = image[:, :, 0]
                image = cv2.copyMakeBorder(
                    image, self.pad, self.pad, self.pad, self.pad, border_type
                )[:, :, None]
            else:
                image = cv2.copyMakeBorder(
                    image, self.pad, self.pad, self.pad, self.pad, border_type
                )

        image = self._crop(image)

        target_width, target_height = self.image_size
        if image.shape[1] != target_width or image.shape[0] != target_height:
            shrinking = image.shape[1] > target_width or image.shape[0] > target_height
            interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
            if image.shape[2] == 1:
                image = cv2.resize(
                    image[:, :, 0],
                    (target_width, target_height),
                    interpolation=interpolation,
                )[:, :, None]
            else:
                image = cv2.resize(
                    image,
                    (target_width, target_height),
                    interpolation=interpolation,
                )

        if self.use_mirroring and random.random() < 0.5:
            image = np.ascontiguousarray(image[:, ::-1, :])

        if self.use_random_gray and random.random() < 0.5 and image.shape[2] == 3:
            gray_code = cv2.COLOR_RGB2GRAY if self.color == "RGB" else cv2.COLOR_BGR2GRAY
            gray = cv2.cvtColor(image, gray_code)
            image = np.repeat(gray[:, :, None], 3, axis=2)

        image = image.astype(np.float32)
        if image.shape[2] == 1:
            image = np.transpose(image, (2, 0, 1))
        else:
            image = np.transpose(image, (2, 0, 1))
        tensor = torch.from_numpy(np.ascontiguousarray(image))

        mean = self._channel_values(self.mean)
        std = [1.0 / s for s in self._channel_values(self.scale)]
        tensor = TF.normalize(tensor, mean=mean, std=std)

        if self.use_cutout and random.random() < 0.5:
            height, width = tensor.shape[1], tensor.shape[2]
            cut_h = random.randint(max(1, height // 10), max(1, height // 5))
            cut_w = random.randint(max(1, width // 10), max(1, width // 5))
            top = random.randint(0, max(0, height - cut_h))
            left = random.randint(0, max(0, width - cut_w))
            tensor = TF.erase(
                tensor, top, left, cut_h, cut_w, torch.tensor(0.0, dtype=tensor.dtype)
            )

        return tensor.numpy()
