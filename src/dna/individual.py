from __future__ import annotations

import random
from typing import TYPE_CHECKING
import numpy as np
from PIL import Image, ImageDraw

if TYPE_CHECKING:
    from src.engine.fitness import FitnessEvaluator


class Individual:

    def __init__(self, genes: list):
        self.genes = genes
        self.fitness: float | None = None

    @property
    def num_active_genes(self) -> int:
        return sum(1 for gene in self.genes if getattr(gene, "active", True))

    def render_pil(
        self,
        width: int,
        height: int,
        bg_color: tuple[int, int, int] = (255, 255, 255),
    ) -> Image.Image:
        """Renderiza os genes ativos sobre um fundo RGB opaco com composição RGBA."""
        canvas = Image.new("RGB", (width, height), bg_color)
        draw = ImageDraw.Draw(canvas, "RGBA")

        for gene in self.genes:
            gene.draw(draw)

        return canvas

    def render(
        self,
        width: int,
        height: int,
        bg_color: tuple[int, int, int] = (255, 255, 255),
    ) -> np.ndarray:
        canvas = self.render_pil(width, height, bg_color=bg_color)
        return np.asarray(canvas, dtype=np.float32)

    def evaluate(
        self,
        evaluator: FitnessEvaluator,
        force: bool = False,
    ) -> float:
        """Avalia o indivíduo usando o FitnessEvaluator (menor valor = melhor)."""
        if self.fitness is None or force:
            rendered_arr = self.render(
                evaluator.width,
                evaluator.height,
                bg_color=evaluator.mean_bg_color,
            )
            self.fitness = evaluator.evaluate(
                rendered_arr,
                num_active_genes=self.num_active_genes,
            )
        return self.fitness

    def get_metrics(self, evaluator: FitnessEvaluator) -> dict[str, float]:
        """Retorna todas as métricas (incluindo Relative Fitness % para comparar com o artigo)."""
        rendered_arr = self.render(
            evaluator.width,
            evaluator.height,
            bg_color=evaluator.mean_bg_color,
        )
        metrics = evaluator.compute_benchmark_metrics(
            rendered_arr,
            num_active_genes=self.num_active_genes,
        )
        self.fitness = metrics["loss"]
        return metrics

    def mutate(self, mutation_rate: float) -> None:
        mutated_any = False
        for gene in self.genes:
            if random.random() <= mutation_rate:
                gene.mutate()
                mutated_any = True

        if mutated_any:
            self.fitness = None

    def clone(self) -> Individual:
        cloned = Individual([gene.clone() for gene in self.genes])
        cloned.fitness = self.fitness
        return cloned
