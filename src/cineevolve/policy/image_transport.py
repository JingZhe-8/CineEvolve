from __future__ import annotations


import base64


import io


import mimetypes


from pathlib import Path


def inline_image(
    path: str, *, max_side: int = 0, quality: int = 85
) -> tuple[str, str]:
    source = Path(path)
    if max_side > 0:
        if not 1 <= quality <= 100:
            raise ValueError("image JPEG quality must be in [1,100]")
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("Pillow is required for compressed image transport") from exc
        with Image.open(source) as opened:
            image = opened.convert("RGB")
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            output = io.BytesIO()
            image.save(
                output,
                format="JPEG",
                quality=quality,
                optimize=True,
                progressive=True,
            )
        return "image/jpeg", base64.b64encode(output.getvalue()).decode()
    mime = mimetypes.guess_type(source.name)[0] or "image/png"
    return mime, base64.b64encode(source.read_bytes()).decode()


def image_data_url(path: str, *, max_side: int = 0, quality: int = 85) -> str:
    mime, data = inline_image(path, max_side=max_side, quality=quality)
    return f"data:{mime};base64,{data}"

