from __future__ import annotations

import random
from typing import TYPE_CHECKING, Sequence
import numpy as np
from PIL import Image, ImageDraw

from src.dna.gene import Gene, create_random_gene

if TYPE_CHECKING:
    from src.engine.fitness import FitnessEvaluator


class Individual:

    def __init__(
        self,
        genes: list[Gene],
        mut_rate: float = 0.04,
        mut_strength: float = 0.80,
        med_rate: float = 0.15,
        reorder_prob: float = 0.04,
        respawn_prob: float = 0.08,
    ):
        self.genes = genes
        self.fitness: float | None = None
        # Parâmetros de controle endógenos para auto-adaptação estilo jDE (Brest et al., 2006)
        self.mut_rate: float = float(mut_rate)
        self.mut_strength: float = float(mut_strength)
        self.med_rate: float = float(med_rate)
        self.reorder_prob: float = float(reorder_prob)
        self.respawn_prob: float = float(respawn_prob)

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
        base_image: Image.Image | None = None,
    ) -> Image.Image:
        """Renderiza os genes ativos sobre um fundo RGB opaco (ou canvas base contextual) com composição RGBA."""
        if base_image is not None:
            canvas = base_image.copy()
        else:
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
        base_image: Image.Image | None = None,
    ) -> np.ndarray:
        canvas = self.render_pil(
            width, height, bg_color=bg_color, base_image=base_image
        )
        return np.asarray(canvas, dtype=np.float32)

    def evaluate(
        self,
        evaluator: FitnessEvaluator,
        force: bool = False,
    ) -> float:
        """Avalia o indivíduo usando o FitnessEvaluator (menor valor = melhor)."""
        if self.fitness is None or force:
            if evaluator.internal_edges is not None:
                evaluator.constrain_genes_to_tile(self.genes)
            rendered_arr = self.render(
                evaluator.width,
                evaluator.height,
                bg_color=evaluator.mean_bg_color,
                base_image=evaluator.base_canvas,
            )
            self.fitness = evaluator.evaluate(
                rendered_arr,
                num_active_genes=self.num_active_genes,
            )
        return self.fitness

    def get_metrics(self, evaluator: FitnessEvaluator) -> dict[str, float]:
        """Retorna todas as métricas (incluindo Relative Fitness % para comparar com o artigo)."""
        if evaluator.internal_edges is not None:
            evaluator.constrain_genes_to_tile(self.genes)
        rendered_arr = self.render(
            evaluator.width,
            evaluator.height,
            bg_color=evaluator.mean_bg_color,
            base_image=evaluator.base_canvas,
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

    def adapt_mutation_params(
        self,
        tau: float = 0.10,
        min_strength: float = 0.08,
        max_strength: float = 1.0,
        min_mut_rate: float = 0.004,
        max_mut_rate: float = 0.20,
    ) -> None:
        """Auto-adapta taxas e força de mutação no estilo jDE (Brest et al., 2006):
        com probabilidade `tau`, reamostra o hiperparâmetro no seu domínio válido
        (log-uniforme para `mut_rate` a fim de explorar taxas cirúrgicas e amplas com igual chance);
        somente candidatos que sobrevivem à seleção propagam as novas taxas.
        """
        if random.random() < tau:
            ratio = max(1.0001, max_mut_rate / max(1e-5, min_mut_rate))
            self.mut_rate = min_mut_rate * (ratio ** random.random())

        if random.random() < tau:
            span_s = max(1e-6, max_strength - min_strength)
            self.mut_strength = min_strength + random.random() * span_s

        if random.random() < tau:
            self.med_rate = 0.02 + random.random() * 0.43

        if random.random() < tau:
            self.reorder_prob = random.random() * 0.15

        if random.random() < tau:
            self.respawn_prob = 0.01 + random.random() * 0.21

    def clone(self) -> Individual:
        cloned = Individual(
            [gene.clone() for gene in self.genes],
            mut_rate=self.mut_rate,
            mut_strength=self.mut_strength,
            med_rate=self.med_rate,
            reorder_prob=self.reorder_prob,
            respawn_prob=self.respawn_prob,
        )
        cloned.fitness = self.fitness
        return cloned
