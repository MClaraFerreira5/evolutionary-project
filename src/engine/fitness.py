from __future__ import annotations

import math
from typing import Literal, Sequence
import numpy as np
from PIL import Image

from src.dna.gene import Circle, Gene, Line, Rectangle, _clamp_int

FitnessMode = Literal[
    "perceptual_edge",
    "ssim_lab",
    "ssim",
    "lab",
    "redmean",
    "mse",
    "l1",
]

# LUT sRGB [0..255] -> RGB Linear D65 pré-calculada uma única vez para conversão CIELAB ultra-rápida
_U8_NORM = np.arange(256, dtype=np.float64) / 255.0
_SRGB_TO_LINEAR_LUT: np.ndarray = np.where(
    _U8_NORM <= 0.04045,
    _U8_NORM / 12.92,
    ((_U8_NORM + 0.055) / 1.055) ** 2.4,
).astype(np.float32)

# Matriz sRGB Linear -> CIE XYZ já normalizada pelo iluminante padrão D65 (Xn=0.95047, Yn=1.0, Zn=1.08883)
_M_LIN_TO_XYZ_D65: np.ndarray = (
    np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float32,
    )
    / np.array([[0.95047], [1.00000], [1.08883]], dtype=np.float32)
).T.copy()


def rgb_to_cielab(rgb: np.ndarray) -> np.ndarray:
    """Converte imagem RGB em `[0, 255]` `(H, W, 3)` para o espaço perceptual uniforme CIE L*a*b* (D65)."""
    idx = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    lin = _SRGB_TO_LINEAR_LUT[idx]
    xyz_n = lin @ _M_LIN_TO_XYZ_D65

    f_xyz = np.where(
        xyz_n > 0.008856452,
        np.cbrt(np.maximum(xyz_n, 0.0)),
        7.787037 * xyz_n + 0.13793103,
    )
    l_star = 116.0 * f_xyz[:, :, 1] - 16.0
    a_star = 500.0 * (f_xyz[:, :, 0] - f_xyz[:, :, 1])
    b_star = 200.0 * (f_xyz[:, :, 1] - f_xyz[:, :, 2])
    return np.stack((l_star, a_star, b_star), axis=-1).astype(np.float32)


# Kernel Gaussiano 1D separável 11x11 (raio=5, sigma=1.5) padrão de Wang et al. (2004) para o SSIM
_GAUSS_COORDS = np.arange(-5, 6, dtype=np.float64)
_SSIM_GAUSS_1D: np.ndarray = np.exp(-(_GAUSS_COORDS * _GAUSS_COORDS) / (2.0 * 1.5 * 1.5))
_SSIM_GAUSS_1D /= np.sum(_SSIM_GAUSS_1D)


def _gaussian_filter_11x11(arr: np.ndarray) -> np.ndarray:
    """Convolução Gaussiana 2D separável 11x11 (sigma=1.5) exata em float64 com bordas refletidas,
    seguindo a especificação padrão de Wang et al. (2004) / scikit-image.
    """
    arr64 = arr.astype(np.float64, copy=False)
    r = 5
    k = _SSIM_GAUSS_1D

    # Eixo vertical (H) aproveitando simetria k[5-d] == k[5+d]
    pad_y = [(0, 0)] * arr64.ndim
    pad_y[0] = (r, r)
    py = np.pad(arr64, pad_y, mode="reflect")
    h = arr64.shape[0]
    tmp = k[r] * py[r : r + h]
    for d in range(1, r + 1):
        tmp = tmp + k[r + d] * (py[r - d : r - d + h] + py[r + d : r + d + h])

    # Eixo horizontal (W)
    pad_x = [(0, 0)] * arr64.ndim
    pad_x[1] = (r, r)
    px = np.pad(tmp, pad_x, mode="reflect")
    w = arr64.shape[1]
    out = k[r] * px[:, r : r + w]
    for d in range(1, r + 1):
        out = out + k[r + d] * (px[:, r - d : r - d + w] + px[:, r + d : r + d + w])

    return out


class FitnessEvaluator:
    """Avaliador de aptidão (fitness/erro) para aproximação evolucionária de imagens.

    Convenção: problema de MINIMIZAÇÃO (quanto menor o valor de `evaluate`, melhor o indivíduo;
    0.0 representa reconstrução idêntica à imagem-alvo).

    Para comparação direta com artigos clássicos (onde maior % = melhor), utilize
    `compute_benchmark_metrics()`, que calcula `absolute_fitness`, `relative_fitness` (%),
    `psnr_db`, `ssim` e `delta_e_lab`.
    """

    VALID_MODES = (
        "perceptual_edge",
        "ssim_lab",
        "ssim",
        "lab",
        "redmean",
        "mse",
        "l1",
    )

    def __init__(
        self,
        target_image: Image.Image | np.ndarray,
        mode: FitnessMode = "perceptual_edge",
        edge_weight: float = 2.0,
        parsimony_weight: float = 0.0,
        bg_color: tuple[int, int, int] | None = None,
        weight_map_override: np.ndarray | None = None,
        base_canvas: Image.Image | None = None,
        internal_edges: tuple[bool, bool, bool, bool] | None = None,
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

        # Cor média da imagem-alvo (ou cor global herdada no modo Tiling)
        if bg_color is not None:
            self.mean_bg_color: tuple[int, int, int] = (
                int(bg_color[0]),
                int(bg_color[1]),
                int(bg_color[2]),
            )
        else:
            mean_rgb = np.mean(self.target_rgb, axis=(0, 1))
            self.mean_bg_color = (
                int(round(mean_rgb[0])),
                int(round(mean_rgb[1])),
                int(round(mean_rgb[2])),
            )

        # Canvas base contextual (usado no Tiling com sobreposição para compor sobre tiles anteriores)
        self.base_canvas: Image.Image | None = base_canvas
        # Bordas internas do tile (has_left, has_right, has_top, has_bottom) para evitar lóbulos cegos fora da ROI
        self.internal_edges: tuple[bool, bool, bool, bool] | None = internal_edges

        # Pré-calcula o mapa de bordas (Sobel) e a matriz de pesos M(x, y) uma única vez
        self.edge_map: np.ndarray = self._compute_sobel_edges(self.target_rgb)
        if weight_map_override is not None:
            self.weight_map: np.ndarray = np.asarray(
                weight_map_override, dtype=np.float32
            )
        else:
            raw_weights = 1.0 + self.edge_weight * self.edge_map
            # Normaliza pela média para manter a escala numérica do erro consistente
            self.weight_map = (raw_weights / np.mean(raw_weights)).astype(np.float32)

        # Denominador máximo possível para o Relative Fitness (%) do artigo base
        self._max_l1_error: float = float(self.height * self.width * 3 * 255.0)

        # Pré-cálculo único do alvo em CIE L*a*b* e das estatísticas Gaussianas 11x11 (sigma=1.5) do SSIM
        self.target_lab: np.ndarray = rgb_to_cielab(self.target_rgb)
        t64 = self.target_rgb.astype(np.float64)
        self._ssim_mu_t: np.ndarray = _gaussian_filter_11x11(t64)
        self._ssim_mu_t_sq: np.ndarray = self._ssim_mu_t * self._ssim_mu_t
        self._ssim_sigma_t_sq: np.ndarray = np.maximum(
            0.0, _gaussian_filter_11x11(t64 * t64) - self._ssim_mu_t_sq
        )

        # Máscara da faixa de fronteira central (2x2 tiles, +-2 px) para medir a costura de Zamuda
        seam_mask = np.zeros((self.height, self.width), dtype=bool)
        mx, my = self.width // 2, self.height // 2
        seam_mask[:, max(0, mx - 2) : min(self.width, mx + 2)] = True
        seam_mask[max(0, my - 2) : min(self.height, my + 2), :] = True
        self._seam_mask_2x2: np.ndarray = seam_mask

    def constrain_genes_to_tile(self, genes: Sequence[Gene]) -> None:
        """Mantém formas contidas nas bordas INTERNAS da ROI do tile para que 100% dos pixels
        desenhados pelo tile sejam avaliados localmente (evitando artefatos na costura global).
        """
        if self.internal_edges is None:
            return
        has_left, has_right, has_top, has_bottom = self.internal_edges
        if not (has_left or has_right or has_top or has_bottom):
            return

        w, h = self.width, self.height
        max_rx = max(1, w // 2)
        max_ry = max(1, h // 2)

        for gene in genes:
            if isinstance(gene, Circle):
                if has_left or has_right:
                    gene.rx = min(gene.rx, max_rx)
                if has_top or has_bottom:
                    gene.ry = min(gene.ry, max_ry)
                if has_left and gene.cx - gene.rx < 0:
                    gene.cx = min(w, gene.rx)
                if has_right and gene.cx + gene.rx > w:
                    gene.cx = max(0, w - gene.rx)
                if has_top and gene.cy - gene.ry < 0:
                    gene.cy = min(h, gene.ry)
                if has_bottom and gene.cy + gene.ry > h:
                    gene.cy = max(0, h - gene.ry)

            elif isinstance(gene, Rectangle):
                cos_a = abs(math.cos(gene.angle))
                sin_a = abs(math.sin(gene.angle))
                ext_x = int(math.ceil(gene.half_w * cos_a + gene.half_h * sin_a))
                ext_y = int(math.ceil(gene.half_w * sin_a + gene.half_h * cos_a))
                if (has_left or has_right) and ext_x > max_rx and ext_x > 0:
                    scale = max_rx / float(ext_x)
                    gene.half_w = max(1, int(gene.half_w * scale))
                    gene.half_h = max(1, int(gene.half_h * scale))
                    ext_x = int(math.ceil(gene.half_w * cos_a + gene.half_h * sin_a))
                    ext_y = int(math.ceil(gene.half_w * sin_a + gene.half_h * cos_a))
                if (has_top or has_bottom) and ext_y > max_ry and ext_y > 0:
                    scale = max_ry / float(ext_y)
                    gene.half_w = max(1, int(gene.half_w * scale))
                    gene.half_h = max(1, int(gene.half_h * scale))
                    ext_x = int(math.ceil(gene.half_w * cos_a + gene.half_h * sin_a))
                    ext_y = int(math.ceil(gene.half_w * sin_a + gene.half_h * cos_a))

                if has_left and gene.cx - ext_x < 0:
                    gene.cx = min(w, ext_x)
                if has_right and gene.cx + ext_x > w:
                    gene.cx = max(0, w - ext_x)
                if has_top and gene.cy - ext_y < 0:
                    gene.cy = min(h, ext_y)
                if has_bottom and gene.cy + ext_y > h:
                    gene.cy = max(0, h - ext_y)

            elif isinstance(gene, Line):
                pad = max(0, gene.thickness // 2)
                if pad > 0:
                    min_x = pad if has_left else 0
                    max_x = max(min_x, w - pad) if has_right else w
                    min_y = pad if has_top else 0
                    max_y = max(min_y, h - pad) if has_bottom else h
                    gene.p1 = (
                        _clamp_int(gene.p1[0], min_x, max_x),
                        _clamp_int(gene.p1[1], min_y, max_y),
                    )
                    gene.p2 = (
                        _clamp_int(gene.p2[0], min_x, max_x),
                        _clamp_int(gene.p2[1], min_y, max_y),
                    )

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

    def compute_ssim(self, rendered_rgb: np.ndarray) -> float:
        """Calcula o índice SSIM multicanal com janela Gaussiana 11x11 (sigma=1.5) padrão (Wang et al., 2004)."""
        x64 = rendered_rgb.astype(np.float64)
        mu_x = _gaussian_filter_11x11(x64)
        mu_x_sq = mu_x * mu_x
        sigma_x_sq = np.maximum(0.0, _gaussian_filter_11x11(x64 * x64) - mu_x_sq)
        sigma_xt = _gaussian_filter_11x11(x64 * self.target_rgb) - (
            mu_x * self._ssim_mu_t
        )

        c1 = 6.5025   # (0.01 * 255)^2
        c2 = 58.5225  # (0.03 * 255)^2

        num = (2.0 * mu_x * self._ssim_mu_t + c1) * (2.0 * sigma_xt + c2)
        den = (mu_x_sq + self._ssim_mu_t_sq + c1) * (
            sigma_x_sq + self._ssim_sigma_t_sq + c2
        )
        return float(np.mean(num / den))

    def _cielab_sq_error(self, rendered_rgb: np.ndarray) -> np.ndarray:
        """Erro quadrático perceptual Delta-E*76 no espaço uniforme CIE L*a*b* por pixel."""
        rendered_lab = rgb_to_cielab(rendered_rgb)
        diff_lab = rendered_lab - self.target_lab
        return np.sum(diff_lab * diff_lab, axis=2)

    def evaluate(
        self,
        rendered_rgb: np.ndarray,
        num_active_genes: int = 0,
    ) -> float:
        """Retorna o custo/erro do indivíduo (menor = melhor)."""
        if self.mode == "perceptual_edge":
            pixel_error = self._perceptual_redmean_sq(rendered_rgb)
            loss = float(np.mean(pixel_error * self.weight_map))
        elif self.mode == "ssim_lab":
            lab_de = np.sqrt(np.maximum(0.0, self._cielab_sq_error(rendered_rgb)))
            ssim_val = self.compute_ssim(rendered_rgb)
            loss = 0.5 * float(np.mean(lab_de * self.weight_map)) + 0.5 * max(
                0.0, (1.0 - ssim_val) * 100.0
            )
        elif self.mode == "ssim":
            ssim_val = self.compute_ssim(rendered_rgb)
            loss = max(0.0, (1.0 - ssim_val) * 100.0)
        elif self.mode == "lab":
            lab_sq = self._cielab_sq_error(rendered_rgb)
            loss = float(np.mean(lab_sq))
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
        """Calcula as métricas de comparação científica com a literatura:
        - `loss`: valor da função guia atual
        - `absolute_fitness`: soma da diferença absoluta L1 em todos os canais (padrão EvoLisa/artigo)
        - `relative_fitness`: similaridade percentual [0.0, 100.0]% (ex: 91.54% no artigo)
        - `mse`: erro quadrático médio padrão em RGB
        - `psnr_db`: Peak Signal-to-Noise Ratio em decibéis (métrica acadêmica de reconstrução)
        - `ssim`: Structural Similarity Index em [-1.0, 1.0] (1.0 = estrutura idêntica)
        - `delta_e_lab`: distância perceptual média Delta-E* no espaço CIE L*a*b*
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
        ssim_val = self.compute_ssim(rendered_rgb)
        lab_de_map = np.sqrt(np.maximum(0.0, self._cielab_sq_error(rendered_rgb)))
        delta_e = float(np.mean(lab_de_map))
        seam_delta_e = (
            float(np.mean(lab_de_map[self._seam_mask_2x2]))
            if np.any(self._seam_mask_2x2)
            else delta_e
        )

        return {
            "loss": self.evaluate(rendered_rgb, num_active_genes=num_active_genes),
            "absolute_fitness": absolute_fitness,
            "relative_fitness": relative_fitness,
            "mse": mse,
            "psnr_db": psnr_db,
            "ssim": ssim_val,
            "delta_e_lab": delta_e,
            "seam_delta_e_lab": seam_delta_e,
        }
