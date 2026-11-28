import cv2
import numpy as np


def warp(photos, masks, matrix):
    height, width = masks.shape[-2:]
    def transform(channels, interpolation, border):
        return np.stack([cv2.warpAffine(channel, matrix, (width, height),
                                       flags=interpolation, borderMode=border)
                         for channel in channels])
    return (transform(photos, cv2.INTER_LINEAR, cv2.BORDER_REPLICATE),
            transform(masks, cv2.INTER_NEAREST, cv2.BORDER_CONSTANT))


def dilate_scratch(masks, size):
    if not size:
        return masks
    output = masks.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    output[2] = cv2.dilate(masks[2].astype(np.uint8), kernel)
    return output


def augment(photos, masks, mode, rng):
    if mode == "none":
        return photos, masks
    if mode == "full":
        height, width = masks.shape[-2:]
        matrix = cv2.getRotationMatrix2D(((width-1)/2, (height-1)/2),
                                        rng.uniform(-5, 5), rng.uniform(0.9, 1.1))
        matrix[:, 2] += rng.uniform(-0.04, 0.04, 2) * (width, height)
        warped_photos, warped_masks = warp(photos, masks, matrix)
        # Conserva el recorte si la transformación elimina por completo una clase anotada.
        if not (masks.any(axis=(1, 2)) & ~warped_masks.any(axis=(1, 2))).any():
            photos, masks = warped_photos, warped_masks
    adjusted = []
    for channel in photos:
        mean = channel.mean()
        image = (channel-mean) * rng.uniform(0.85, 1.15) + mean
        image = image * rng.uniform(0.85, 1.15) + rng.uniform(-0.05, 0.05)
        image += rng.normal(0, 0.008, channel.shape).astype(np.float32)
        adjusted.append(np.clip(image, 0, 1).astype(np.float32))
    return np.stack(adjusted), masks

