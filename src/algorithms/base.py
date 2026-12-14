from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable, Sequence

from src.dna.individual import Individual
from src.engine.fitness import FitnessEvaluator


@dataclass
class GenerationStats:
    """Registro de métricas de uma geração para gráficos e relatórios."""

    generation: int
    loss: float
    absolute_fitness: float
    relative_fitness: float
    mse: float
    psnr_db: float
    mutation_strength: float
    elapsed_sec: float
    ssim: float = 0.0
    delta_e_lab: float = 0.0


class EvolutionaryAlgorithm:
    """Classe base abstrata para todos os algoritmos evolucionários do projeto."""

    def __init__(
        self,
        evaluator: FitnessEvaluator,
        num_genes: int = 120,
        shape_types: Sequence[str] = ("triangle", "circle", "rectangle"),
        max_generations: int = 10000,
        initial_strength: float = 1.0,
        min_strength: float = 0.12,
    ) -> None:
        self.evaluator = evaluator
        self.num_genes = int(num_genes)
        self.shape_types = tuple(shape_types)
        self.max_generations = max(1, int(max_generations))
        self.initial_strength = float(initial_strength)
        self.min_strength = float(min_strength)

        self.generation: int = 0
        self.stagnant_steps: int = 0
        self.start_time: float = time.perf_counter()
        self.history: list[GenerationStats] = []

        self.best_individual: Individual = Individual.create_random(
            num_genes=self.num_genes,
            width=self.evaluator.width,
            height=self.evaluator.height,
            shape_types=self.shape_types,
        )
        self.best_individual.evaluate(self.evaluator)

    @property
    def current_strength(self) -> float:
        """Decaimento adaptativo da força de mutação (exploração no início -> ajuste fino no fim),
        com leve reaquecimento caso estagne por muitas gerações seguidas.
        """
        progress = min(1.0, self.generation / self.max_generations)
        # Curva exponencial suave de initial_strength até min_strength
        base = self.min_strength + (self.initial_strength - self.min_strength) * (
            (1.0 - progress) ** 1.8
        )
        if self.stagnant_steps > 250:
            return min(self.initial_strength, base * 1.6)
        return base

    def step(self) -> bool:
        """Executa 1 geração. Retorna True se o melhor indivíduo global melhorou."""
        raise NotImplementedError("Subclasses devem implementar step().")

    def record_metrics(self) -> GenerationStats:
        """Calcula e armazena todas as métricas científicas do melhor indivíduo atual."""
        metrics = self.best_individual.get_metrics(self.evaluator)
        stats = GenerationStats(
            generation=self.generation,
            loss=metrics["loss"],
            absolute_fitness=metrics["absolute_fitness"],
            relative_fitness=metrics["relative_fitness"],
            mse=metrics["mse"],
            psnr_db=metrics["psnr_db"],
            mutation_strength=self.current_strength,
            elapsed_sec=time.perf_counter() - self.start_time,
            ssim=metrics["ssim"],
            delta_e_lab=metrics["delta_e_lab"],
        )
        self.history.append(stats)
        return stats

    def run(
        self,
        generations: int | None = None,
        log_interval: int = 250,
        on_step: Callable[[EvolutionaryAlgorithm, bool], bool | None] | None = None,
    ) -> Individual:
        """Executa o loop evolucionário por `generations` passos.

        Se `on_step(algo, improved)` retornar `False`, interrompe a execução antecipadamente
        (útil para botões de Pausar/Parar na interface gráfica).
        """
        total = generations if generations is not None else self.max_generations
        if not self.history:
            self.record_metrics()

        for _ in range(total):
            improved = self.step()

            if self.generation % log_interval == 0 or self.generation == total:
                self.record_metrics()

            if on_step is not None:
                keep_going = on_step(self, improved)
                if keep_going is False:
                    break

        return self.best_individual
