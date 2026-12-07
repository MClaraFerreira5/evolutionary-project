from __future__ import annotations

import math
from pathlib import Path
from PIL import Image, ImageDraw

from src.dna.gene import Circle, Line, Rectangle, Triangle
from src.dna.individual import Individual


def render_upscaled(
    individual: Individual,
    base_width: int,
    base_height: int,
    scale: int = 3,
    bg_color: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    """Renderiza as primitivas geométricas em alta resolução vetorial (sem pixelização!)."""
    scale = max(1, int(scale))
    if scale == 1:
        return individual.render_pil(base_width, base_height, bg_color=bg_color)

    out_w, out_h = base_width * scale, base_height * scale
    canvas = Image.new("RGB", (out_w, out_h), bg_color)
    draw = ImageDraw.Draw(canvas, "RGBA")

    for gene in individual.genes:
        if not gene.active:
            continue

        if isinstance(gene, Triangle):
            verts = [(vx * scale, vy * scale) for vx, vy in gene.vertices]
            draw.polygon(verts, fill=gene.color)
        elif isinstance(gene, Circle):
            cx, cy = gene.cx * scale, gene.cy * scale
            rx, ry = gene.rx * scale, gene.ry * scale
            draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=gene.color)
        elif isinstance(gene, Rectangle):
            cos_a = math.cos(gene.angle)
            sin_a = math.sin(gene.angle)
            hw, hh = gene.half_w * scale, gene.half_h * scale
            cx, cy = gene.cx * scale, gene.cy * scale
            dx_w, dy_w = hw * cos_a, hw * sin_a
            dx_h, dy_h = -hh * sin_a, hh * cos_a
            corners = [
                (int(round(cx - dx_w - dx_h)), int(round(cy - dy_w - dy_h))),
                (int(round(cx + dx_w - dx_h)), int(round(cy + dy_w - dy_h))),
                (int(round(cx + dx_w + dx_h)), int(round(cy + dy_w + dy_h))),
                (int(round(cx - dx_w + dx_h)), int(round(cy - dy_w + dy_h))),
            ]
            draw.polygon(corners, fill=gene.color)
        elif isinstance(gene, Line):
            p1 = (gene.p1[0] * scale, gene.p1[1] * scale)
            p2 = (gene.p2[0] * scale, gene.p2[1] * scale)
            draw.line([p1, p2], fill=gene.color, width=max(1, gene.thickness * scale))

    return canvas


def save_comparison_panel(
    target_img: Image.Image,
    generated_img: Image.Image,
    output_path: str | Path,
) -> Path:
    """Salva uma imagem lado a lado (Alvo Original | Reconstrução Evolucionária)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    target_resized = target_img.resize(generated_img.size, Image.Resampling.NEAREST)
    w, h = generated_img.size
    gap = 16
    panel = Image.new("RGB", (w * 2 + gap, h), (24, 24, 30))
    panel.paste(target_resized, (0, 0))
    panel.paste(generated_img, (w + gap, 0))
    panel.save(out)
    return out
