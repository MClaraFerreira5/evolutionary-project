from __future__ import annotations

import math
import random
from typing import Sequence
import numpy as np

from src.dna.gene import (
    Circle,
    Gene,
    Line,
    Rectangle,
    Triangle,
    _clamp_float,
    _clamp_int,
)
from src.dna.individual import Individual

# Layout homólogo de 17 parâmetros contínuos normalizados em [0.0, 1.0] por gene/camada:
#   0 : código contínuo do tipo da forma (mapeado para `shape_types`)
#   1 : ativação contínua (>= ACTIVE_THRESHOLD -> active=True)
#   2 : centro normalizado X (cx / width)   \ compartilhados semanticamente
#   3 : centro normalizado Y (cy / height)  / entre TODAS as 4 primitivas!
#   4 : escala/raio X normalizado (rx, half_w, bbox_rx do triângulo ou meio-comprimento da linha)
#   5 : escala/raio Y normalizado (ry, half_h, bbox_ry do triângulo ou espessura da linha)
#   6 : ângulo normalizado em [0, 1) -> [0, pi) rad (Rectangle e Line)
# 7..12: coordenadas locais normalizadas (u0, v0, u1, v1, u2, v2) dos 3 vértices do Triangle
# 13..16: canais de cor normalizados (R, G, B em [0, 255] e A em [15, 220])
IDX_SHAPE = 0
IDX_ACTIVE = 1
IDX_CX = 2
IDX_CY = 3
IDX_RX = 4
IDX_RY = 5
IDX_ANGLE = 6
IDX_TRI_START = 7
IDX_TRI_END = 13
IDX_R = 13
IDX_G = 14
IDX_B = 15
IDX_A = 16
GENES_PER_SHAPE = 17

ACTIVE_THRESHOLD = 0.15
ALPHA_MIN = 15.0
ALPHA_MAX = 220.0


class MultiShapeCodec:
    """Codificador/decodificador contínuo homólogo entre vetores reais em [0, 1]^(N x 17)
    e indivíduos `Individual` compostos por múltiplas primitivas geométricas
    (`Triangle`, `Circle`, `Rectangle`, `Line`).

    Essa representação unifica o genoma multiforma com operadores diferenciais contínuos
    (DE / jDE), preservando homologia espacial (centro, escala e cor RGBA) mesmo quando
    um gene transiciona de uma primitiva geométrica para outra.
    """

    def __init__(
        self,
        width: int,
        height: int,
        shape_types: Sequence[str] = ("triangle", "circle", "rectangle"),
    ) -> None:
        if not shape_types:
            raise ValueError("shape_types deve conter pelo menos uma primitiva geométrica.")

        self.width = int(width)
        self.height = int(height)
        self.shape_types: tuple[str, ...] = tuple(s.lower() for s in shape_types)

        self.max_rx: float = max(4.0, 0.5 * self.width)
        self.max_ry: float = max(4.0, 0.5 * self.height)
        self.max_half_len: float = max(4.0, 0.5 * math.hypot(self.width, self.height))

    def _shape_name_of(self, gene: Gene) -> str:
        if isinstance(gene, Triangle):
            return "triangle"
        if isinstance(gene, Circle):
            return "circle"
        if isinstance(gene, Rectangle):
            return "rectangle"
        if isinstance(gene, Line):
            return "line"
        raise TypeError(f"Tipo de gene não suportado pelo codec: {type(gene)!r}")

    def encode_gene(self, gene: Gene, randomize_latent: bool = True) -> np.ndarray:
        """Converte um objeto `Gene` em um vetor contínuo normalizado de 17 posições em [0, 1]."""
        row = np.zeros(GENES_PER_SHAPE, dtype=np.float64)
        k = len(self.shape_types)
        s_name = self._shape_name_of(gene)
        s_idx = self.shape_types.index(s_name) if s_name in self.shape_types else 0
        row[IDX_SHAPE] = (s_idx + 0.5) / float(k)
        row[IDX_ACTIVE] = 0.75 if gene.active else 0.05

        # Inicializa graus de liberdade latentes para evitar formas degeneradas caso o tipo mute
        if randomize_latent:
            row[IDX_ANGLE] = random.random()
            # Vértices latentes bem distribuídos no bounding box local
            row[IDX_TRI_START:IDX_TRI_END] = [
                random.uniform(0.0, 0.35),
                random.uniform(0.0, 0.45),
                random.uniform(0.65, 1.0),
                random.uniform(0.0, 0.45),
                random.uniform(0.25, 0.75),
                random.uniform(0.60, 1.0),
            ]
        else:
            row[IDX_ANGLE] = 0.0
            row[IDX_TRI_START:IDX_TRI_END] = [0.1, 0.1, 0.9, 0.1, 0.5, 0.9]

        w = max(1.0, float(self.width))
        h = max(1.0, float(self.height))

        if isinstance(gene, Triangle):
            xs = [float(v[0]) for v in gene.vertices]
            ys = [float(v[1]) for v in gene.vertices]
            xmin, xmax = min(xs), max(xs)
            ymin, ymax = min(ys), max(ys)
            cx = 0.5 * (xmin + xmax)
            cy = 0.5 * (ymin + ymax)
            rx = max(2.0, 0.5 * (xmax - xmin))
            ry = max(2.0, 0.5 * (ymax - ymin))

            row[IDX_CX] = _clamp_float(cx / w, 0.0, 1.0)
            row[IDX_CY] = _clamp_float(cy / h, 0.0, 1.0)
            row[IDX_RX] = _clamp_float(
                (rx - 2.0) / max(1e-6, self.max_rx - 2.0), 0.0, 1.0
            )
            row[IDX_RY] = _clamp_float(
                (ry - 2.0) / max(1e-6, self.max_ry - 2.0), 0.0, 1.0
            )

            for v_idx, (vx, vy) in enumerate(zip(xs, ys)):
                u_val = _clamp_float(0.5 + (vx - cx) / (2.0 * rx), 0.0, 1.0)
                v_val = _clamp_float(0.5 + (vy - cy) / (2.0 * ry), 0.0, 1.0)
                row[IDX_TRI_START + 2 * v_idx] = u_val
                row[IDX_TRI_START + 2 * v_idx + 1] = v_val

        elif isinstance(gene, Circle):
            row[IDX_CX] = _clamp_float(gene.cx / w, 0.0, 1.0)
            row[IDX_CY] = _clamp_float(gene.cy / h, 0.0, 1.0)
            row[IDX_RX] = _clamp_float(
                (gene.rx - 1.0) / max(1e-6, self.max_rx - 1.0), 0.0, 1.0
            )
            row[IDX_RY] = _clamp_float(
                (gene.ry - 1.0) / max(1e-6, self.max_ry - 1.0), 0.0, 1.0
            )

        elif isinstance(gene, Rectangle):
            row[IDX_CX] = _clamp_float(gene.cx / w, 0.0, 1.0)
            row[IDX_CY] = _clamp_float(gene.cy / h, 0.0, 1.0)
            row[IDX_RX] = _clamp_float(
                (gene.half_w - 1.0) / max(1e-6, self.max_rx - 1.0), 0.0, 1.0
            )
            row[IDX_RY] = _clamp_float(
                (gene.half_h - 1.0) / max(1e-6, self.max_ry - 1.0), 0.0, 1.0
            )
            row[IDX_ANGLE] = _clamp_float((gene.angle % math.pi) / math.pi, 0.0, 0.999999)

        elif isinstance(gene, Line):
            x1, y1 = float(gene.p1[0]), float(gene.p1[1])
            x2, y2 = float(gene.p2[0]), float(gene.p2[1])
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            dx = x2 - x1
            dy = y2 - y1
            if dy < 0.0 or (dy == 0.0 and dx < 0.0):
                dx, dy = -dx, -dy
            half_len = 0.5 * math.hypot(dx, dy)
            angle = math.atan2(dy, dx) % math.pi

            row[IDX_CX] = _clamp_float(cx / w, 0.0, 1.0)
            row[IDX_CY] = _clamp_float(cy / h, 0.0, 1.0)
            row[IDX_RX] = _clamp_float(
                (half_len - 1.0) / max(1e-6, self.max_half_len - 1.0), 0.0, 1.0
            )
            row[IDX_RY] = _clamp_float((gene.thickness - 1.0) / 15.0, 0.0, 1.0)
            row[IDX_ANGLE] = _clamp_float(angle / math.pi, 0.0, 0.999999)

        r, g, b, a = gene.color
        row[IDX_R] = _clamp_float(r / 255.0, 0.0, 1.0)
        row[IDX_G] = _clamp_float(g / 255.0, 0.0, 1.0)
        row[IDX_B] = _clamp_float(b / 255.0, 0.0, 1.0)
        row[IDX_A] = _clamp_float(
            (a - ALPHA_MIN) / (ALPHA_MAX - ALPHA_MIN), 0.0, 1.0
        )
        return row

    def decode_gene(self, row: np.ndarray) -> Gene:
        """Decodifica um vetor normalizado de 17 posições em sua primitiva `Gene` correspondente."""
        k = len(self.shape_types)
        type_idx = min(k - 1, max(0, int(float(row[IDX_SHAPE]) * k)))
        shape_name = self.shape_types[type_idx]
        active = bool(float(row[IDX_ACTIVE]) >= ACTIVE_THRESHOLD)

        w, h = self.width, self.height
        cx = float(row[IDX_CX]) * w
        cy = float(row[IDX_CY]) * h

        color = (
            _clamp_int(float(row[IDX_R]) * 255.0, 0, 255),
            _clamp_int(float(row[IDX_G]) * 255.0, 0, 255),
            _clamp_int(float(row[IDX_B]) * 255.0, 0, 255),
            _clamp_int(
                ALPHA_MIN + float(row[IDX_A]) * (ALPHA_MAX - ALPHA_MIN),
                int(ALPHA_MIN),
                int(ALPHA_MAX),
            ),
        )

        if shape_name == "triangle":
            rx = 2.0 + float(row[IDX_RX]) * (self.max_rx - 2.0)
            ry = 2.0 + float(row[IDX_RY]) * (self.max_ry - 2.0)
            verts: list[tuple[int, int]] = []
            for v_idx in range(3):
                u_val = float(row[IDX_TRI_START + 2 * v_idx])
                v_val = float(row[IDX_TRI_START + 2 * v_idx + 1])
                vx = _clamp_int(cx + (2.0 * u_val - 1.0) * rx, 0, w)
                vy = _clamp_int(cy + (2.0 * v_val - 1.0) * ry, 0, h)
                verts.append((vx, vy))
            return Triangle(w, h, vertices=verts, color=color, active=active)

        if shape_name == "circle":
            rx_i = _clamp_int(
                1.0 + float(row[IDX_RX]) * (self.max_rx - 1.0), 1, int(self.max_rx)
            )
            ry_i = _clamp_int(
                1.0 + float(row[IDX_RY]) * (self.max_ry - 1.0), 1, int(self.max_ry)
            )
            return Circle(
                w,
                h,
                cx=_clamp_int(cx, 0, w),
                cy=_clamp_int(cy, 0, h),
                rx=rx_i,
                ry=ry_i,
                color=color,
                active=active,
            )

        if shape_name == "rectangle":
            hw = _clamp_int(
                1.0 + float(row[IDX_RX]) * (self.max_rx - 1.0), 1, int(self.max_rx)
            )
            hh = _clamp_int(
                1.0 + float(row[IDX_RY]) * (self.max_ry - 1.0), 1, int(self.max_ry)
            )
            angle = (float(row[IDX_ANGLE]) % 1.0) * math.pi
            return Rectangle(
                w,
                h,
                cx=_clamp_int(cx, 0, w),
                cy=_clamp_int(cy, 0, h),
                half_w=hw,
                half_h=hh,
                angle=angle,
                color=color,
                active=active,
            )

        if shape_name == "line":
            half_len = 1.0 + float(row[IDX_RX]) * (self.max_half_len - 1.0)
            thickness = _clamp_int(1.0 + float(row[IDX_RY]) * 15.0, 1, 16)
            angle = (float(row[IDX_ANGLE]) % 1.0) * math.pi
            ux = half_len * math.cos(angle)
            uy = half_len * math.sin(angle)
            p1 = (_clamp_int(cx - ux, 0, w), _clamp_int(cy - uy, 0, h))
            p2 = (_clamp_int(cx + ux, 0, w), _clamp_int(cy + uy, 0, h))
            return Line(
                w,
                h,
                thickness=thickness,
                p1=p1,
                p2=p2,
                color=color,
                active=active,
            )

        raise ValueError(f"Tipo de forma desconhecido durante decodificação: {shape_name!r}")

    def encode_individual(
        self,
        individual: Individual,
        randomize_latent: bool = True,
    ) -> np.ndarray:
        """Codifica um `Individual` em uma matriz NumPy float64 de formato `(num_genes, 17)`."""
        if not individual.genes:
            return np.zeros((0, GENES_PER_SHAPE), dtype=np.float64)
        rows = [
            self.encode_gene(gene, randomize_latent=randomize_latent)
            for gene in individual.genes
        ]
        return np.vstack(rows)

    def decode_individual(self, matrix: np.ndarray) -> Individual:
        """Decodifica uma matriz `(num_genes, 17)` (ou vetor 1D `num_genes * 17`) em `Individual`."""
        arr = np.asarray(matrix, dtype=np.float64).reshape(-1, GENES_PER_SHAPE)
        genes = [self.decode_gene(arr[idx]) for idx in range(arr.shape[0])]
        return Individual(genes)

    @staticmethod
    def repair_bounds(trial: np.ndarray, parent: np.ndarray) -> np.ndarray:
        """Repara violações de domínio [0, 1] usando wrap periódico no ângulo e
        reflexão pelo ponto médio (midpoint bounce) nos parâmetros geométricos/cromáticos.
        """
        # Ângulo é periódico em [0, pi) -> módulo 1.0 contínuo sem viés de borda
        trial[:, IDX_ANGLE] = np.mod(trial[:, IDX_ANGLE], 1.0)

        low_mask = trial < 0.0
        if np.any(low_mask):
            trial[low_mask] = 0.5 * parent[low_mask]

        high_mask = trial > 1.0
        if np.any(high_mask):
            trial[high_mask] = 0.5 * (parent[high_mask] + 1.0)

        np.clip(trial, 0.0, 1.0, out=trial)
        return trial
