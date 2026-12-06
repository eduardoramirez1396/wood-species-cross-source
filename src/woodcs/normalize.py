from PIL import Image


def normalize_resolution(img, pixels_per_mm, target_pixels_per_mm):
    if not target_pixels_per_mm or not pixels_per_mm:
        return img
    f = target_pixels_per_mm / float(pixels_per_mm)
    if abs(f - 1.0) < 1e-3:
        return img
    w, h = img.size
    return img.resize((max(1, round(w * f)), max(1, round(h * f))), Image.BICUBIC)
