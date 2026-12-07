from __future__ import annotations

import random
from typing import TYPE_CHECKING, Sequence
import numpy as np
from PIL import Image, ImageDraw

from src.dna.gene import Gene, create_random_gene

if TYPE_CHECKING:
    from src.engine.fitness import FitnessEvaluator


class Individual:

    def __init__(self, genes: list[Gene]):
        self.genes = genes
        self.fitness: float | None = None

    @classmethod
    def create_random(
        cls,
        num_genes: int,
        width: int,
        height: int,
        shape_types: Sequence[str] = ("triangle", "circle", "rectangle"),
    ) -> Individual:
        genes = [
            create_random_gene(width, height, shape_types=shape_types)
            for _ in range(num_genes)
        ]
        return cls(genes)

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

    def mutate(
        self,
        mutation_rate: float,
        strength: float = 1.0,
        medium_rate: float = 0.15,
        reorder_rate: float = 0.05,
    ) -> None:
        mutated_any = False
        for gene in self.genes:
            if random.random() <= mutation_rate:
                gene.mutate(strength=strength, medium_rate=medium_rate)
                mutated_any = True

        # Troca de camada (z-order): muda qual forma fica na frente de qual
        if len(self.genes) >= 2 and random.random() <= reorder_rate:
            i, j = random.sample(range(len(self.genes)), 2)
            self.genes[i], self.genes[j] = self.genes[j], self.genes[i]
            mutated_any = True

        if mutated_any:
            self.fitness = None

    def clone(self) -> Individual:
        cloned = Individual([gene.clone() for gene in self.genes])
        cloned.fitness = self.fitness
        return cloned
