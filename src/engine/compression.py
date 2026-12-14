from __future__ import annotations

from dataclasses import dataclass
import io
import math
import struct
from typing import Sequence
import zlib
import numpy as np
from PIL import Image, features

from src.dna.gene import Circle, Gene, Line, Rectangle, Triangle, _clamp_int
from src.dna.individual import Individual
from src.engine.fitness import FitnessEvaluator

MAGIC_RAW = b"EVG1"
MAGIC_ZLIB = b"EVGZ"

SHAPE_CODE_TRIANGLE = 0
SHAPE_CODE_CIRCLE = 1
SHAPE_CODE_RECTANGLE = 2
SHAPE_CODE_LINE = 3


def _pack_raw_stream(
    individual: Individual,
    width: int,
    height: int,
    bg_color: tuple[int, int, int] = (255, 255, 255),
) -> bytes:
    """Empacota apenas as primitivas ativas do indivíduo em um stream binário compacto:
    Cabeçalho (10 bytes):
      - flags (uint8): bit 0 indica coordenadas de 16 bits (1) vs 8 bits (0)
      - width (uint16), height (uint16)
      - bg_r, bg_g, bg_b (3 x uint8)
      - num_active (uint16)
    Cada forma ativa:
      - type_code (uint8: 0=tri, 1=cir, 2=rec, 3=lin) + R, G, B, A (4 x uint8)
      - parâmetros geométricos (uint8 se max(W,H) <= 255, senão uint16).
    """
    w = max(1, int(width))
    h = max(1, int(height))
    use_u16 = max(w, h) > 255
    flags = 1 if use_u16 else 0
    coord_fmt = "H" if use_u16 else "B"
    max_coord = 65535 if use_u16 else 255

    active_genes = [g for g in individual.genes if g.active]
    buf = bytearray()
    buf.extend(
        struct.pack(
            "<BHHBBBH",
            flags,
            w,
            h,
            _clamp_int(bg_color[0], 0, 255),
            _clamp_int(bg_color[1], 0, 255),
            _clamp_int(bg_color[2], 0, 255),
            len(active_genes),
        )
    )

    for gene in active_genes:
        r, g, b, a = (
            _clamp_int(gene.color[0], 0, 255),
            _clamp_int(gene.color[1], 0, 255),
            _clamp_int(gene.color[2], 0, 255),
            _clamp_int(gene.color[3], 0, 255),
        )
        if isinstance(gene, Triangle):
            buf.extend(struct.pack("<BBBBB", SHAPE_CODE_TRIANGLE, r, g, b, a))
            coords = []
            for vx, vy in gene.vertices:
                coords.append(_clamp_int(vx, 0, min(w, max_coord)))
                coords.append(_clamp_int(vy, 0, min(h, max_coord)))
            buf.extend(struct.pack("<" + coord_fmt * 6, *coords))

        elif isinstance(gene, Circle):
            buf.extend(struct.pack("<BBBBB", SHAPE_CODE_CIRCLE, r, g, b, a))
            vals = (
                _clamp_int(gene.cx, 0, min(w, max_coord)),
                _clamp_int(gene.cy, 0, min(h, max_coord)),
                _clamp_int(gene.rx, 1, min(w, max_coord)),
                _clamp_int(gene.ry, 1, min(h, max_coord)),
            )
            buf.extend(struct.pack("<" + coord_fmt * 4, *vals))

        elif isinstance(gene, Rectangle):
            buf.extend(struct.pack("<BBBBB", SHAPE_CODE_RECTANGLE, r, g, b, a))
            ang_u8 = _clamp_int(((gene.angle % math.pi) / math.pi) * 255.0, 0, 255)
            vals = (
                _clamp_int(gene.cx, 0, min(w, max_coord)),
                _clamp_int(gene.cy, 0, min(h, max_coord)),
                _clamp_int(gene.half_w, 1, min(w, max_coord)),
                _clamp_int(gene.half_h, 1, min(h, max_coord)),
            )
            buf.extend(struct.pack("<" + coord_fmt * 4 + "B", *vals, ang_u8))

        elif isinstance(gene, Line):
            buf.extend(struct.pack("<BBBBB", SHAPE_CODE_LINE, r, g, b, a))
            thick_u8 = _clamp_int(gene.thickness, 1, 255)
            vals = (
                _clamp_int(gene.p1[0], 0, min(w, max_coord)),
                _clamp_int(gene.p1[1], 0, min(h, max_coord)),
                _clamp_int(gene.p2[0], 0, min(w, max_coord)),
                _clamp_int(gene.p2[1], 0, min(h, max_coord)),
            )
            buf.extend(struct.pack("<" + coord_fmt * 4 + "B", *vals, thick_u8))

        else:
            raise TypeError(f"Tipo de gene não suportado na serialização: {type(gene)!r}")

    return bytes(buf)


def serialize_individual(
    individual: Individual,
    width: int,
    height: int,
    bg_color: tuple[int, int, int] = (255, 255, 255),
    use_zlib: bool = True,
) -> bytes:
    """Serializa o indivíduo em formato vetorial binário completo e autossuficiente (`.evg`).

    Se `use_zlib=True`, aplica codificação de entropia Deflate (`zlib` nível 9) caso reduza
    o tamanho final (equivalente ao estágio de entropia Huffman/VP8 de JPEG e WebP).
    """
    payload = _pack_raw_stream(individual, width, height, bg_color=bg_color)
    raw_blob = MAGIC_RAW + payload
    if not use_zlib:
        return raw_blob

    compressed_payload = zlib.compress(payload, level=9)
    zlib_blob = MAGIC_ZLIB + compressed_payload
    return zlib_blob if len(zlib_blob) < len(raw_blob) else raw_blob


def deserialize_individual(
    blob: bytes,
) -> tuple[Individual, int, int, tuple[int, int, int]]:
    """Decodifica um arquivo/buffer `.evg` de volta para `(Individual, width, height, bg_color)`."""
    if len(blob) < 14:
        raise ValueError("Stream .evg inválido ou truncado.")

    magic = blob[:4]
    if magic == MAGIC_ZLIB:
        payload = zlib.decompress(blob[4:])
    elif magic == MAGIC_RAW:
        payload = blob[4:]
    else:
        raise ValueError(f"Assinatura mágica .evg desconhecida: {magic!r}")

    offset = 0
    flags, w, h, bg_r, bg_g, bg_b, num_active = struct.unpack_from(
        "<BHHBBBH", payload, offset
    )
    offset += struct.calcsize("<BHHBBBH")

    use_u16 = bool(flags & 1)
    coord_fmt = "H" if use_u16 else "B"

    genes: list[Gene] = []
    for _ in range(num_active):
        s_code, r, g, b, a = struct.unpack_from("<BBBBB", payload, offset)
        offset += 5
        color = (int(r), int(g), int(b), int(a))

        if s_code == SHAPE_CODE_TRIANGLE:
            fmt = "<" + coord_fmt * 6
            c = struct.unpack_from(fmt, payload, offset)
            offset += struct.calcsize(fmt)
            verts = [(int(c[0]), int(c[1])), (int(c[2]), int(c[3])), (int(c[4]), int(c[5]))]
            genes.append(Triangle(w, h, vertices=verts, color=color, active=True))

        elif s_code == SHAPE_CODE_CIRCLE:
            fmt = "<" + coord_fmt * 4
            cx, cy, rx, ry = struct.unpack_from(fmt, payload, offset)
            offset += struct.calcsize(fmt)
            genes.append(
                Circle(w, h, cx=int(cx), cy=int(cy), rx=int(rx), ry=int(ry), color=color, active=True)
            )

        elif s_code == SHAPE_CODE_RECTANGLE:
            fmt = "<" + coord_fmt * 4 + "B"
            cx, cy, hw, hh, ang_u8 = struct.unpack_from(fmt, payload, offset)
            offset += struct.calcsize(fmt)
            angle = (float(ang_u8) / 255.0) * math.pi
            genes.append(
                Rectangle(
                    w,
                    h,
                    cx=int(cx),
                    cy=int(cy),
                    half_w=int(hw),
                    half_h=int(hh),
                    angle=angle,
                    color=color,
                    active=True,
                )
            )

        elif s_code == SHAPE_CODE_LINE:
            fmt = "<" + coord_fmt * 4 + "B"
            x1, y1, x2, y2, thick_u8 = struct.unpack_from(fmt, payload, offset)
            offset += struct.calcsize(fmt)
            genes.append(
                Line(
                    w,
                    h,
                    thickness=int(thick_u8),
                    p1=(int(x1), int(y1)),
                    p2=(int(x2), int(y2)),
                    color=color,
                    active=True,
                )
            )
        else:
            raise ValueError(f"Código de primitiva inválido no stream .evg: {s_code}")

    return Individual(genes), int(w), int(h), (int(bg_r), int(bg_g), int(bg_b))


def measure_individual_bytes(
    individual: Individual,
    evaluator: FitnessEvaluator,
    use_zlib: bool = True,
) -> tuple[int, int]:
    """Retorna `(evg_bytes, raw_bytes)` do indivíduo serializado."""
    payload = _pack_raw_stream(
        individual,
        evaluator.width,
        evaluator.height,
        bg_color=evaluator.mean_bg_color,
    )
    raw_len = 4 + len(payload)
    if not use_zlib:
        return raw_len, raw_len
    comp_len = 4 + len(zlib.compress(payload, level=9))
    return min(raw_len, comp_len), raw_len


@dataclass
class RasterCodecPoint:
    """Ponto da curva Taxa-Distorção (Rate-Distortion) de um codec raster (JPEG ou WebP)."""

    codec: str
    quality: int
    byte_size: int
    psnr_db: float
    relative_fitness: float
    mse: float
    encoded_bytes: bytes
    within_budget: bool = True

    def decode_pil(self) -> Image.Image:
        return Image.open(io.BytesIO(self.encoded_bytes)).convert("RGB")


class RasterCodecBenchmark:
    """Pré-calcula e consulta curvas Taxa-Distorção reais de JPEG e WebP na imagem-alvo
    para comparação científica justa no mesmo orçamento de bytes (trabalho futuro de Zamuda).
    """

    def __init__(self, evaluator: FitnessEvaluator) -> None:
        self.evaluator = evaluator
        self.target_pil = Image.fromarray(
            np.clip(np.round(evaluator.target_rgb), 0, 255).astype(np.uint8),
            mode="RGB",
        )
        self.has_webp: bool = bool(features.check("webp"))
        self.jpeg_curve: list[RasterCodecPoint] = self._build_curve("JPEG")
        self.webp_curve: list[RasterCodecPoint] = (
            self._build_curve("WEBP") if self.has_webp else []
        )

    def _encode_once(self, fmt: str, quality: int) -> RasterCodecPoint:
        buf = io.BytesIO()
        save_kwargs: dict[str, object] = {"format": fmt, "quality": int(quality)}
        if fmt == "JPEG":
            save_kwargs["optimize"] = True
        elif fmt == "WEBP":
            save_kwargs["method"] = 6

        self.target_pil.save(buf, **save_kwargs)
        raw = buf.getvalue()

        decoded_pil = Image.open(io.BytesIO(raw)).convert("RGB")
        arr = np.asarray(decoded_pil, dtype=np.float32)
        metrics = self.evaluator.compute_benchmark_metrics(arr)

        return RasterCodecPoint(
            codec=fmt,
            quality=int(quality),
            byte_size=len(raw),
            psnr_db=metrics["psnr_db"],
            relative_fitness=metrics["relative_fitness"],
            mse=metrics["mse"],
            encoded_bytes=raw,
            within_budget=True,
        )

    def _build_curve(self, fmt: str) -> list[RasterCodecPoint]:
        points: list[RasterCodecPoint] = []
        # Amostra densamente qualidades baixas/médias (1..40 passo 1) e altas (42..98 passo 2)
        qualities = list(range(1, 41)) + list(range(42, 99, 2))
        for q in qualities:
            try:
                points.append(self._encode_once(fmt, q))
            except Exception:
                continue
        points.sort(key=lambda pt: (pt.byte_size, -pt.psnr_db))
        return points

    def match_budget(self, fmt: str, target_bytes: int) -> RasterCodecPoint | None:
        """Encontra a melhor codificação `fmt` ('JPEG' ou 'WEBP') com tamanho `<= target_bytes`.

        Caso até mesmo `quality=1` ultrapasse `target_bytes` (comum em orçamentos ultra-baixos
        onde os cabeçalhos Huffman/JFIF do JPEG excedem o vetor `.evg`), retorna o menor arquivo
        possível do codec sinalizado com `within_budget=False`.
        """
        curve = self.jpeg_curve if fmt.upper() == "JPEG" else self.webp_curve
        if not curve:
            return None

        feasible = [pt for pt in curve if pt.byte_size <= target_bytes]
        if feasible:
            best = max(feasible, key=lambda pt: (pt.psnr_db, pt.quality))
            return RasterCodecPoint(
                codec=best.codec,
                quality=best.quality,
                byte_size=best.byte_size,
                psnr_db=best.psnr_db,
                relative_fitness=best.relative_fitness,
                mse=best.mse,
                encoded_bytes=best.encoded_bytes,
                within_budget=True,
            )

        smallest = min(curve, key=lambda pt: (pt.byte_size, -pt.psnr_db))
        return RasterCodecPoint(
            codec=smallest.codec,
            quality=smallest.quality,
            byte_size=smallest.byte_size,
            psnr_db=smallest.psnr_db,
            relative_fitness=smallest.relative_fitness,
            mse=smallest.mse,
            encoded_bytes=smallest.encoded_bytes,
            within_budget=False,
        )


def summarize_single_codec_comparison(
    individual: Individual,
    evaluator: FitnessEvaluator,
    use_zlib: bool = True,
    benchmark: RasterCodecBenchmark | None = None,
) -> dict[str, object]:
    """Compara um único `Individual` contra JPEG e WebP no mesmo orçamento de bytes."""
    bench = benchmark if benchmark is not None else RasterCodecBenchmark(evaluator)
    evg_bytes, raw_bytes = measure_individual_bytes(
        individual, evaluator, use_zlib=use_zlib
    )
    # Renderiza a partir da versão serializada para medir PSNR real pós-quantização de 8/16 bits
    blob = serialize_individual(
        individual,
        evaluator.width,
        evaluator.height,
        bg_color=evaluator.mean_bg_color,
        use_zlib=use_zlib,
    )
    dec_ind, w, h, bg = deserialize_individual(blob)
    arr = dec_ind.render(w, h, bg_color=bg)
    metrics = evaluator.compute_benchmark_metrics(
        arr, num_active_genes=dec_ind.num_active_genes
    )

    jpeg_match = bench.match_budget("JPEG", evg_bytes)
    webp_match = bench.match_budget("WEBP", evg_bytes)

    return {
        "active_shapes": dec_ind.num_active_genes,
        "evg_bytes": len(blob),
        "raw_bytes": raw_bytes,
        "evg_blob": blob,
        "decoded_individual": dec_ind,
        "psnr_db": metrics["psnr_db"],
        "relative_fitness": metrics["relative_fitness"],
        "loss": metrics["loss"],
        "jpeg": jpeg_match,
        "webp": webp_match,
    }
