from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable, Sequence

from src.dna.individual import Individual
from src.engine.fitness import FitnessEvaluator


@dataclass
class GenerationStats:
    """Registro de métricas científicas em um ponto de avaliação (FES) para gráficos e CSVs."""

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
    seam_delta_e_lab: float = 0.0
    fes: int = 0


class EvolutionaryAlgorithm:
    """Classe base abstrata para todos os algoritmos evolucionários do projeto.

    Todos os algoritmos são estritamente contabilizados e limitados por `max_fes`
    (Function Evaluations — número real de avaliações de aptidão), garantindo
    comparação científica justa entre métodos (1+1), populacionais e em blocos.
    """

    def __init__(
        self,
        evaluator: FitnessEvaluator,
        num_genes: int = 120,
        shape_types: Sequence[str] = ("triangle", "circle", "rectangle"),
        max_fes: int | None = None,
        max_generations: int = 100000,
        initial_strength: float = 1.0,
        min_strength: float = 0.12,
        init_random_best: bool = True,
        eval_observer: Callable[[Individual | None], None] | None = None,
    ) -> None:
        self.evaluator = evaluator
        self.num_genes = int(num_genes)
        self.shape_types = tuple(shape_types)
        self.max_generations = max(1, int(max_generations))
        self.max_fes: int = max(
            1, int(max_fes if max_fes is not None else max_generations)
        )
        self.initial_strength = float(initial_strength)
        self.min_strength = float(min_strength)

        self.generation: int = 0
        self.fes: int = 0
        self.stagnant_steps: int = 0
        self.start_time: float = time.perf_counter()
        self.history: list[GenerationStats] = []

        self._eval_observer: Callable[[Individual | None], None] | None = eval_observer
        self._checkpoint_targets: list[int] = []
        self._next_cp_idx: int = 0
        self._on_checkpoint: (
            Callable[[EvolutionaryAlgorithm, GenerationStats], None] | None
        ) = None

        if init_random_best:
            self.best_individual = Individual.create_random(
                num_genes=self.num_genes,
                width=self.evaluator.width,
                height=self.evaluator.height,
                shape_types=self.shape_types,
            )
            self.best_individual.evaluate(self.evaluator)
            self._notify_evaluation(self.best_individual)
        else:
            self.best_individual = Individual([])

    def set_checkpoints(
        self,
        checkpoints: Sequence[int],
        on_checkpoint: (
            Callable[[EvolutionaryAlgorithm, GenerationStats], None] | None
        ) = None,
    ) -> None:
        """Configura checkpoints exatos de FES (ex: 1e3, 3e3, 1e4, 3e4, 1e5).

        As medições nos checkpoints são puramente observacionais (não consomem FES nem RNG).
        """
        self._checkpoint_targets = sorted({int(c) for c in checkpoints if int(c) > 0})
        self._next_cp_idx = 0
        self._on_checkpoint = on_checkpoint
        self._check_pending_checkpoints()

    def _prepare_before_checkpoint(self) -> None:
        """Hook opcional para subclasses (ex: TiledEvolution) sincronizarem fenótipo antes de medir."""

    def _check_pending_checkpoints(self) -> None:
        while (
            self._next_cp_idx < len(self._checkpoint_targets)
            and self.fes >= self._checkpoint_targets[self._next_cp_idx]
        ):
            target_cp = self._checkpoint_targets[self._next_cp_idx]
            self._next_cp_idx += 1
            if not self.best_individual.genes:
                continue
            self._prepare_before_checkpoint()
            stats = self.record_metrics(fes_override=target_cp)
            if self._on_checkpoint is not None:
                self._on_checkpoint(self, stats)

    def _notify_evaluation(self, candidate: Individual | None = None) -> bool:
        """Contabiliza +1 FES, atualiza `best_individual` online e dispara checkpoints pendentes."""
        self.fes += 1
        improved = False
        if (
            candidate is not None
            and candidate.genes
            and candidate.fitness is not None
        ):
            cur_best = (
                self.best_individual.fitness
                if (self.best_individual.genes and self.best_individual.fitness is not None)
                else float("inf")
            )
            if candidate.fitness < cur_best:
                self.best_individual = candidate.clone()
                improved = True

        if self._eval_observer is not None:
            self._eval_observer(candidate)

        self._check_pending_checkpoints()
        return improved

    @property
    def current_strength(self) -> float:
        """Decaimento adaptativo da força de mutação baseado no progresso real de FES."""
        progress = min(1.0, self.fes / max(1, self.max_fes))
        base = self.min_strength + (self.initial_strength - self.min_strength) * (
            (1.0 - progress) ** 1.8
        )
        if self.stagnant_steps > 250:
            return min(self.initial_strength, base * 1.6)
        return base

    def step(self) -> bool:
        """Executa 1 passo/geração (respeitando `self.max_fes`). Retorna True se melhorou."""
        raise NotImplementedError("Subclasses devem implementar step().")

    def record_metrics(self, fes_override: int | None = None) -> GenerationStats:
        """Calcula e armazena métricas científicas do melhor indivíduo atual sem consumir FES."""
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
            seam_delta_e_lab=metrics["seam_delta_e_lab"],
            fes=self.fes if fes_override is None else int(fes_override),
        )
        self.history.append(stats)
        return stats

    def run(
        self,
        max_fes: int | None = None,
        generations: int | None = None,
        log_interval: int = 2500,
        on_step: Callable[[EvolutionaryAlgorithm, bool], bool | None] | None = None,
    ) -> Individual:
        """Executa o loop evolucionário estritamente até atingir o orçamento `max_fes`."""
        if max_fes is not None:
            target_fes = int(max_fes)
        elif generations is not None:
            target_fes = int(generations)
        else:
            target_fes = self.max_fes

        self.max_fes = max(self.fes, target_fes)
        log_step_fes = max(1, int(log_interval))
        next_log_fes = ((self.fes // log_step_fes) + 1) * log_step_fes

        if not self.history and self.best_individual.genes:
            self.record_metrics()

        self._check_pending_checkpoints()

        while self.fes < target_fes:
            prev_fes = self.fes
            improved = self.step()
            if self.fes <= prev_fes:
                break

            if self.fes >= next_log_fes or self.fes >= target_fes:
                if not self._checkpoint_targets:
                    self.record_metrics()
                next_log_fes = ((self.fes // log_step_fes) + 1) * log_step_fes

            if on_step is not None:
                keep_going = on_step(self, improved)
                if keep_going is False:
                    break

        return self.best_individual
