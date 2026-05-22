from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "assets" / "battery_operator.jpg"
AVATAR_OUT = ROOT / "assets" / "operator_avatar_full.png"
HEAD_OUT = ROOT / "assets" / "operator_head.png"
BLOCK_OUT = ROOT / "assets" / "operator_block.png"


def crop_avatar(img: Image.Image) -> Image.Image:
    avatar = img.convert("RGBA")
    avatar.thumbnail((420, 420), Image.Resampling.LANCZOS)
    return avatar


def crop_head(img: Image.Image) -> Image.Image:
    src = img.convert("RGBA")
    w, h = src.size
    crop = src.crop((int(w * 0.12), int(h * 0.00), int(w * 0.88), int(h * 0.72)))
    crop.thumbnail((280, 250), Image.Resampling.LANCZOS)
    return crop


def rounded_shadow(size: tuple[int, int]) -> Image.Image:
    w, h = size
    shadow = Image.new("RGBA", size, (0, 0, 0, 0))
    sx = np.linspace(-1, 1, w)
    sy = np.linspace(-1, 1, h)
    yy, xx = np.meshgrid(sy, sx, indexing="ij")
    alpha = (np.clip(1 - (xx**2 + yy**2), 0, 1) * 80).astype(np.uint8)
    shadow.putalpha(Image.fromarray(alpha, "L").filter(ImageFilter.GaussianBlur(12)))
    return shadow


def make_block_avatar(img: Image.Image) -> Image.Image:
    src = img.convert("RGBA")
    w, h = src.size
    texture = src.crop((int(w * 0.10), int(h * 0.00), int(w * 0.90), int(h * 0.70)))
    texture = texture.resize((270, 230), Image.Resampling.LANCZOS)

    canvas = Image.new("RGBA", (340, 340), (0, 0, 0, 0))
    canvas.alpha_composite(rounded_shadow((286, 250)), (28, 55))

    mask = Image.new("L", (286, 250), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle((0, 0, 285, 249), radius=48, fill=255)

    body = Image.new("RGBA", (286, 250), (238, 254, 255, 255))
    body.alpha_composite(texture, (8, 0))
    highlight = Image.new("RGBA", body.size, (0, 0, 0, 0))
    hd = ImageDraw.Draw(highlight)
    hd.rounded_rectangle((16, 16, 270, 234), radius=40, outline=(255, 255, 255, 230), width=10)
    hd.rounded_rectangle((24, 24, 262, 226), radius=34, outline=(31, 39, 36, 255), width=5)
    hd.arc((20, -35, 266, 210), start=22, end=150, fill=(32, 236, 196, 170), width=6)
    body.alpha_composite(highlight)
    body.putalpha(mask)
    canvas.alpha_composite(body, (27, 35))
    return canvas


def main() -> None:
    img = Image.open(SRC)
    crop_avatar(img).save(AVATAR_OUT)
    crop_head(img).save(HEAD_OUT)
    make_block_avatar(img).save(BLOCK_OUT)
    print(AVATAR_OUT)
    print(HEAD_OUT)
    print(BLOCK_OUT)


if __name__ == "__main__":
    main()
