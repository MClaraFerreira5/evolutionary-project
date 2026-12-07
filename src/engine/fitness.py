from __future__ import annotations

from typing import Literal
import numpy as np
from PIL import Image

FitnessMode = Literal["perceptual_edge", "redmean", "mse", "l1"]


class FitnessEvaluator:
    """Avaliador de aptidão (fitness/erro) para aproximação evolucionária de imagens.

    Convenção: problema de MINIMIZAÇÃO (quanto menor o valor de `evaluate`, melhor o indivíduo;
    0.0 representa reconstrução idêntica à imagem-alvo).

    Para comparação direta com artigos clássicos (onde maior % = melhor), utilize
    `compute_benchmark_metrics()`, que calcula `absolute_fitness`, `relative_fitness` (%) e `psnr_db`.
    """

    VALID_MODES = ("perceptual_edge", "redmean", "mse", "l1")

    def __init__(
        self,
        target_image: Image.Image | np.ndarray,
        mode: FitnessMode = "perceptual_edge",
        edge_weight: float = 2.0,
        parsimony_weight: float = 0.0,
    ) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(
                f"Modo '{mode}' inválido. Escolha entre: {self.VALID_MODES}"
            )

        if isinstance(target_image, Image.Image):
            target_rgb = np.asarray(target_image.convert("RGB"), dtype=np.float32)
        else:
            target_rgb = np.asarray(target_image, dtype=np.float32)
            if target_rgb.ndim != 3 or target_rgb.shape[2] != 3:
                raise ValueError(
                    "target_image como ndarray deve ter formato (H, W, 3) em RGB."
                )

        self.target_rgb: np.ndarray = target_rgb
        self.height: int = int(target_rgb.shape[0])
        self.width: int = int(target_rgb.shape[1])
        self.mode: FitnessMode = mode
        self.edge_weight: float = float(edge_weight)
        self.parsimony_weight: float = float(parsimony_weight)

        # Cor média da imagem-alvo (ideal para inicializar o fundo do canvas)
        mean_rgb = np.mean(self.target_rgb, axis=(0, 1))
        self.mean_bg_color: tuple[int, int, int] = (
            int(round(mean_rgb[0])),
            int(round(mean_rgb[1])),
            int(round(mean_rgb[2])),
        )

        # Pré-calcula o mapa de bordas (Sobel) e a matriz de pesos M(x, y) uma única vez
        self.edge_map: np.ndarray = self._compute_sobel_edges(self.target_rgb)
        raw_weights = 1.0 + self.edge_weight * self.edge_map
        # Normaliza pela média para manter a escala numérica do erro consistente
        self.weight_map: np.ndarray = (raw_weights / np.mean(raw_weights)).astype(
            np.float32
        )

        # Denominador máximo possível para o Relative Fitness (%) do artigo base
        self._max_l1_error: float = float(self.height * self.width * 3 * 255.0)

    @staticmethod
    def _compute_sobel_edges(rgb: np.ndarray) -> np.ndarray:
        """Calcula magnitude de gradiente Sobel 3x3 normalizada em [0, 1] usando apenas NumPy."""
        # Luminância perceptual ITU-R BT.601
        lum = (
            0.299 * rgb[:, :, 0]
            + 0.587 * rgb[:, :, 1]
            + 0.114 * rgb[:, :, 2]
        )
        p = np.pad(lum, pad_width=1, mode="edge")

        gx = (
            (p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:])
            - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])
        )
        gy = (
            (p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:])
            - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:])
        )

        mag = np.hypot(gx, gy)
        max_val = float(np.max(mag))
        if max_val > 1e-6:
            mag = mag / max_val
        return mag.astype(np.float32)

    def _perceptual_redmean_sq(self, rendered_rgb: np.ndarray) -> np.ndarray:
        """Distância quadrática perceptual Redmean por pixel, normalizada para a escala do MSE."""
        dr = rendered_rgb[:, :, 0] - self.target_rgb[:, :, 0]
        dg = rendered_rgb[:, :, 1] - self.target_rgb[:, :, 1]
        db = rendered_rgb[:, :, 2] - self.target_rgb[:, :, 2]

        r_bar = 0.5 * (rendered_rgb[:, :, 0] + self.target_rgb[:, :, 0])

        dist_sq = (
            (2.0 + r_bar / 256.0) * (dr * dr)
            + 4.0 * (dg * dg)
            + (2.0 + (255.0 - r_bar) / 256.0) * (db * db)
        )
        # Soma dos pesos dos canais (2+r/256 + 4 + 2+(255-r)/256) ≈ 9.0
        return dist_sq / 9.0

    def evaluate(
        self,
        rendered_rgb: np.ndarray,
        num_active_genes: int = 0,
    ) -> float:
        """Retorna o custo/erro do indivíduo (menor = melhor)."""
        if self.mode == "perceptual_edge":
            pixel_error = self._perceptual_redmean_sq(rendered_rgb)
            loss = float(np.mean(pixel_error * self.weight_map))
        elif self.mode == "redmean":
            pixel_error = self._perceptual_redmean_sq(rendered_rgb)
            loss = float(np.mean(pixel_error))
        elif self.mode == "mse":
            diff = rendered_rgb - self.target_rgb
            loss = float(np.mean(diff * diff))
        elif self.mode == "l1":
            loss = float(np.mean(np.abs(rendered_rgb - self.target_rgb)))
        else:
            raise ValueError(f"Modo desconhecido: {self.mode}")

        if self.parsimony_weight > 0.0 and num_active_genes > 0:
            loss += self.parsimony_weight * float(num_active_genes)

        return loss

    def compute_benchmark_metrics(
        self,
        rendered_rgb: np.ndarray,
        num_active_genes: int = 0,
    ) -> dict[str, float]:
        """Calcula as métricas de comparação científica com o artigo original:
        - `loss`: valor da função guia atual
        - `absolute_fitness`: soma da diferença absoluta L1 em todos os canais (padrão EvoLisa/artigo)
        - `relative_fitness`: similaridade percentual [0.0, 100.0]% (ex: 91.54% no artigo)
        - `mse`: erro quadrático médio padrão em RGB
        - `psnr_db`: Peak Signal-to-Noise Ratio em decibéis (métrica acadêmica de reconstrução)
        """
        abs_diff = np.abs(rendered_rgb - self.target_rgb)
        absolute_fitness = float(np.sum(abs_diff))
        relative_fitness = (1.0 - (absolute_fitness / self._max_l1_error)) * 100.0

        sq_diff = (rendered_rgb - self.target_rgb) ** 2
        mse = float(np.mean(sq_diff))
        psnr_db = (
            float("inf")
            if mse <= 1e-10
            else float(10.0 * np.log10((255.0**2) / mse))
        )

        return {
            "loss": self.evaluate(rendered_rgb, num_active_genes=num_active_genes),
            "absolute_fitness": absolute_fitness,
            "relative_fitness": relative_fitness,
            "mse": mse,
            "psnr_db": psnr_db,
        }
