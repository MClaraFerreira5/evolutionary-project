from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import random
from typing import Any
import numpy as np
from PIL import Image, ImageDraw, ImageOps

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]


def set_global_seed(seed: int | None) -> int | None:
    """Fixa a semente global tanto do `random` padrão do Python quanto do `numpy.random`."""
    if seed is None:
        return None
    s = int(seed)
    random.seed(s)
    np.random.seed(s % (2**32))
    return s


def parse_fixed_size(val: Any) -> tuple[int, int] | None:
    """Interpreta resolução fixa `[W, H]` ou string `'WxH'` / `'180'`."""
    if val is None:
        return None
    if isinstance(val, (list, tuple)) and len(val) == 2:
        return (max(16, int(val[0])), max(16, int(val[1])))
    if isinstance(val, int):
        d = max(16, int(val))
        return (d, d)
    if isinstance(val, str):
        cleaned = val.strip().lower()
        if cleaned in ("", "none", "null", "auto"):
            return None
        if "x" in cleaned:
            parts = cleaned.split("x", 1)
            return (max(16, int(parts[0])), max(16, int(parts[1])))
        d = max(16, int(cleaned))
        return (d, d)
    return None


@dataclass
class ProjectConfig:
    max_dimension: int = 180
    fixed_size: tuple[int, int] | None = (180, 180)

    algorithm: str = "adaptive_es"
    max_fes: int = 100000
    generations: int = 10000
    seed: int | None = None
    num_genes: int = 150
    berg_strength: float = 0.50
    constant_strength: bool = False
    allow_gene_toggle: bool = True
    shape_types: list[str] = field(
        default_factory=lambda: ["triangle", "circle", "rectangle"]
    )
    initial_strength: float = 1.0
    min_strength: float = 0.10
    medium_rate: float = 0.15
    reorder_rate: float = 0.04
    self_adaptive_mutation: bool = True
    tau_mutation: float = 0.10

    fitness_mode: str = "perceptual_edge"
    edge_weight: float = 2.0
    parsimony_weight: float = 0.0
    paper_baseline_pct: float = 91.54

    lambda_offspring: int = 1
    progressive_unlock: bool = True
    use_error_guidance: bool = True
    guided_respawn_rate: float = 0.08

    population_size: int = 30
    elite_size: int = 2
    crossover_rate: float = 0.80
    crossover_type: str = "blend"
    tournament_k: int = 3
    mutation_rate: float = 0.04

    de_population_size: int = 30
    de_self_adaptive: bool = True
    de_strategy: str = "current-to-best/1"
    de_crossover_scope: str = "bin"
    de_f_init: float = 0.50
    de_cr_init: float = 0.90
    de_f_lower: float = 0.10
    de_f_upper: float = 0.90
    de_tau_f: float = 0.10
    de_tau_cr: float = 0.10

    tiling_mode: str = "off"
    tile_grid: int = 2
    tile_overlap: float = 0.20
    tile_global_ratio: float = 0.30

    mo_population_size: int = 36
    mo_complexity_metric: str = "bytes"
    mo_archive_limit: int = 120
    mo_use_zlib: bool = True

    @classmethod
    def from_yaml(cls, path: str | Path) -> ProjectConfig:
        cfg = cls()
        yaml_path = Path(path)
        if not yaml_path.exists() or yaml is None:
            return cfg

        raw: dict[str, Any] = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}

        img_sec = raw.get("image", {})
        evo_sec = raw.get("evolution", {})
        fit_sec = raw.get("fitness", {})
        es_sec = raw.get("adaptive_es", {})
        ga_sec = raw.get("genetic_algo", {})
        jde_sec = raw.get("jde", {})
        tile_sec = raw.get("tiling", {})
        mo_sec = raw.get("multiobjective", {})

        cfg.max_dimension = int(img_sec.get("max_dimension", cfg.max_dimension))
        if "fixed_size" in img_sec:
            cfg.fixed_size = parse_fixed_size(img_sec.get("fixed_size"))

        cfg.algorithm = str(evo_sec.get("algorithm", cfg.algorithm))
        cfg.generations = int(evo_sec.get("generations", cfg.generations))
        cfg.max_fes = int(float(evo_sec.get("max_fes", cfg.max_fes)))
        raw_seed = evo_sec.get("seed", cfg.seed)
        cfg.seed = int(raw_seed) if raw_seed is not None else None
        cfg.num_genes = int(evo_sec.get("num_genes", cfg.num_genes))
        cfg.shape_types = list(evo_sec.get("shape_types", cfg.shape_types))
        cfg.initial_strength = float(evo_sec.get("initial_strength", cfg.initial_strength))
        cfg.min_strength = float(evo_sec.get("min_strength", cfg.min_strength))
        cfg.medium_rate = float(evo_sec.get("medium_rate", cfg.medium_rate))
        cfg.reorder_rate = float(evo_sec.get("reorder_rate", cfg.reorder_rate))
        cfg.self_adaptive_mutation = bool(
            evo_sec.get("self_adaptive_mutation", cfg.self_adaptive_mutation)
        )
        cfg.tau_mutation = float(evo_sec.get("tau_mutation", cfg.tau_mutation))

        cfg.fitness_mode = str(fit_sec.get("mode", cfg.fitness_mode))
        cfg.edge_weight = float(fit_sec.get("edge_weight", cfg.edge_weight))
        cfg.parsimony_weight = float(fit_sec.get("parsimony_weight", cfg.parsimony_weight))
        cfg.paper_baseline_pct = float(
            fit_sec.get("paper_baseline_pct", cfg.paper_baseline_pct)
        )

        cfg.lambda_offspring = int(es_sec.get("lambda_offspring", cfg.lambda_offspring))
        cfg.progressive_unlock = bool(
            es_sec.get("progressive_unlock", cfg.progressive_unlock)
        )
        cfg.use_error_guidance = bool(
            es_sec.get("use_error_guidance", cfg.use_error_guidance)
        )
        cfg.guided_respawn_rate = float(
            es_sec.get("guided_respawn_rate", cfg.guided_respawn_rate)
        )

        cfg.population_size = int(ga_sec.get("population_size", cfg.population_size))
        cfg.elite_size = int(ga_sec.get("elite_size", cfg.elite_size))
        cfg.crossover_rate = float(ga_sec.get("crossover_rate", cfg.crossover_rate))
        cfg.crossover_type = str(ga_sec.get("crossover_type", cfg.crossover_type))
        cfg.tournament_k = int(ga_sec.get("tournament_k", cfg.tournament_k))
        cfg.mutation_rate = float(ga_sec.get("mutation_rate", cfg.mutation_rate))

        cfg.de_population_size = int(
            jde_sec.get("population_size", cfg.de_population_size)
        )
        cfg.de_self_adaptive = bool(
            jde_sec.get("self_adaptive", cfg.de_self_adaptive)
        )
        cfg.de_strategy = str(jde_sec.get("strategy", cfg.de_strategy))
        cfg.de_crossover_scope = str(
            jde_sec.get("crossover_scope", cfg.de_crossover_scope)
        )
        cfg.de_f_init = float(jde_sec.get("f_init", cfg.de_f_init))
        cfg.de_cr_init = float(jde_sec.get("cr_init", cfg.de_cr_init))
        cfg.de_f_lower = float(jde_sec.get("f_lower", cfg.de_f_lower))
        cfg.de_f_upper = float(jde_sec.get("f_upper", cfg.de_f_upper))
        cfg.de_tau_f = float(jde_sec.get("tau_f", cfg.de_tau_f))
        cfg.de_tau_cr = float(jde_sec.get("tau_cr", cfg.de_tau_cr))

        cfg.tiling_mode = str(tile_sec.get("mode", cfg.tiling_mode))
        cfg.tile_grid = int(tile_sec.get("grid_size", cfg.tile_grid))
        cfg.tile_overlap = float(tile_sec.get("overlap", cfg.tile_overlap))
        cfg.tile_global_ratio = float(
            tile_sec.get("global_refine_ratio", cfg.tile_global_ratio)
        )

        cfg.mo_population_size = int(
            mo_sec.get("population_size", cfg.mo_population_size)
        )
        cfg.mo_complexity_metric = str(
            mo_sec.get("complexity_metric", cfg.mo_complexity_metric)
        )
        cfg.mo_archive_limit = int(mo_sec.get("archive_limit", cfg.mo_archive_limit))
        cfg.mo_use_zlib = bool(mo_sec.get("use_zlib", cfg.mo_use_zlib))

        return cfg


def load_and_prepare_image(
    path: str | Path,
    max_dimension: int = 180,
    fixed_size: tuple[int, int] | None = None,
) -> Image.Image:
    """Carrega uma imagem de entrada em RGB e garante resolução padronizada idêntica para todos os métodos.

    - Se `fixed_size=(W, H)` for fornecido, aplica recorte central + redimensionamento Lanczos
      sem distorção geométrica para garantir dimensão exata `(W, H)` em todo o dataset.
    - Caso contrário, normaliza a maior dimensão exatamente para `max_dimension`.
    """
    img = Image.open(path).convert("RGB")
    if fixed_size is not None:
        target_wh = (max(16, int(fixed_size[0])), max(16, int(fixed_size[1])))
        if img.size != target_wh:
            img = ImageOps.fit(
                img,
                target_wh,
                method=Image.Resampling.LANCZOS,
                centering=(0.5, 0.5),
            )
        return img

    w, h = img.size
    longest = max(w, h)
    if longest != max_dimension:
        scale = max_dimension / float(max(1, longest))
        new_size = (max(16, int(round(w * scale))), max(16, int(round(h * scale))))
        img = img.resize(new_size, Image.Resampling.LANCZOS)
    return img


def create_demo_target_image(size: int = 180) -> Image.Image:
    """Gera uma imagem artística de demonstração (pôr do sol geométrico e montanhas)
    para que o usuário possa testar a interface imediatamente sem precisar buscar arquivo.
    """
    img = Image.new("RGB", (size, size))
    pixels = img.load()
    assert pixels is not None

    # Gradiente de céu crepuscular
    for y in range(size):
        t = y / max(1, size - 1)
        r = int(28 + 210 * (t**0.85))
        g = int(24 + 95 * math.sin(t * math.pi * 0.9))
        b = int(85 + 90 * (1.0 - t))
        for x in range(size):
            pixels[x, y] = (min(255, r), min(255, g), min(255, b))

    draw = ImageDraw.Draw(img, "RGBA")
    # Sol dourado
    sun_r = int(size * 0.22)
    scx, scy = int(size * 0.52), int(size * 0.42)
    draw.ellipse(
        [scx - sun_r, scy - sun_r, scx + sun_r, scy + sun_r],
        fill=(255, 212, 96, 245),
    )

    # Silhuetas de montanhas em camadas
    draw.polygon(
        [
            (0, int(size * 0.78)),
            (int(size * 0.28), int(size * 0.48)),
            (int(size * 0.62), int(size * 0.72)),
            (int(size * 0.85), int(size * 0.44)),
            (size, int(size * 0.68)),
            (size, size),
            (0, size),
        ],
        fill=(52, 36, 78, 255),
    )
    draw.polygon(
        [
            (0, int(size * 0.85)),
            (int(size * 0.42), int(size * 0.58)),
            (int(size * 0.75), int(size * 0.82)),
            (size, int(size * 0.66)),
            (size, size),
            (0, size),
        ],
        fill=(24, 20, 44, 255),
    )
    return img
