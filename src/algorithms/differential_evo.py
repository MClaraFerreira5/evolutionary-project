from __future__ import annotations

import random
from typing import Callable, Literal, Sequence
import numpy as np

from src.algorithms.base import EvolutionaryAlgorithm
from src.dna.codec import GENES_PER_SHAPE, MultiShapeCodec
from src.dna.individual import Individual
from src.engine.fitness import FitnessEvaluator

DEStrategy = Literal["rand/1", "current-to-best/1", "best/1"]
DECrossoverScope = Literal["bin", "gene"]

VALID_DE_STRATEGIES: tuple[str, ...] = ("rand/1", "current-to-best/1", "best/1")
VALID_DE_CROSSOVER_SCOPES: tuple[str, ...] = ("bin", "gene")


def _sample_distinct(pop_size: int, exclude: int, count: int) -> list[int]:
    """Sorteia `count` índices distintos em `[0, pop_size)` diferentes de `exclude`."""
    picked: list[int] = []
    while len(picked) < count:
        cand = random.randrange(pop_size)
        if cand != exclude and cand not in picked:
            picked.append(cand)
    return picked


class DifferentialEvolution(EvolutionaryAlgorithm):
    """Evolução Diferencial (DE — Storn & Price, 1997) e Evolução Diferencial
    Auto-Adaptativa (jDE — Brest et al., 2006) operando sobre o Genoma Multiforma
    contínuo homólogo (`Triangle`, `Circle`, `Rectangle`, `Line`), com limite estrito de FES.
    """

    def __init__(
        self,
        evaluator: FitnessEvaluator,
        population_size: int = 30,
        self_adaptive: bool = True,
        strategy: DEStrategy = "current-to-best/1",
        crossover_scope: DECrossoverScope = "bin",
        f_init: float = 0.50,
        cr_init: float = 0.90,
        f_lower: float = 0.10,
        f_upper: float = 0.90,
        tau_f: float = 0.10,
        tau_cr: float = 0.10,
        reorder_rate: float = 0.02,
        num_genes: int = 150,
        shape_types: Sequence[str] = ("triangle", "circle", "rectangle"),
        max_fes: int | None = None,
        max_generations: int = 100000,
        initial_strength: float = 1.0,
        min_strength: float = 0.10,
        skip_init_eval: bool = False,
        eval_observer: Callable[[Individual | None], None] | None = None,
    ) -> None:
        if strategy not in VALID_DE_STRATEGIES:
            raise ValueError(
                f"Estratégia DE '{strategy}' inválida. Opções: {VALID_DE_STRATEGIES}"
            )
        if crossover_scope not in VALID_DE_CROSSOVER_SCOPES:
            raise ValueError(
                f"Escopo de crossover DE '{crossover_scope}' inválido. Opções: {VALID_DE_CROSSOVER_SCOPES}"
            )

        super().__init__(
            evaluator=evaluator,
            num_genes=num_genes,
            shape_types=shape_types,
            max_fes=max_fes,
            max_generations=max_generations,
            initial_strength=initial_strength,
            min_strength=min_strength,
            init_random_best=False,
            eval_observer=eval_observer,
        )

        self.population_size = max(4, int(population_size))
        self.self_adaptive = bool(self_adaptive)
        self.strategy: DEStrategy = strategy
        self.crossover_scope: DECrossoverScope = crossover_scope

        self.f_init = float(f_init)
        self.cr_init = float(cr_init)
        self.f_lower = float(f_lower)
        self.f_upper = float(f_upper)
        self.tau_f = float(tau_f)
        self.tau_cr = float(tau_cr)
        self.reorder_rate = float(reorder_rate)

        self.codec = MultiShapeCodec(
            width=self.evaluator.width,
            height=self.evaluator.height,
            shape_types=self.shape_types,
        )

        self.vectors: list[np.ndarray] = []
        self.population: list[Individual] = []
        self.f_values: list[float] = [self.f_init for _ in range(self.population_size)]
        self.cr_values: list[float] = [
            self.cr_init for _ in range(self.population_size)
        ]
        self.best_idx: int = 0

        if not skip_init_eval:
            init_count = max(4, min(self.population_size, self.max_fes))
            self.population_size = init_count
            self.f_values = [self.f_init for _ in range(self.population_size)]
            self.cr_values = [self.cr_init for _ in range(self.population_size)]

            for _ in range(self.population_size):
                seed_ind = Individual.create_random(
                    num_genes=self.num_genes,
                    width=self.evaluator.width,
                    height=self.evaluator.height,
                    shape_types=self.shape_types,
                )
                vec = self.codec.encode_individual(seed_ind, randomize_latent=True)
                ind = self.codec.decode_individual(vec)
                ind.evaluate(self.evaluator)
                self._notify_evaluation(ind)
                self.vectors.append(vec)
                self.population.append(ind)

            self.best_idx = min(
                range(self.population_size),
                key=lambda idx: self.population[idx].fitness
                if self.population[idx].fitness is not None
                else float("inf"),
            )
            self.best_individual = self.population[self.best_idx].clone()

    @property
    def mean_f(self) -> float:
        return sum(self.f_values) / max(1, len(self.f_values))

    @property
    def mean_cr(self) -> float:
        return sum(self.cr_values) / max(1, len(self.cr_values))

    @property
    def current_strength(self) -> float:
        return self.mean_f

    def _mutate_donor(self, target_idx: int, f_scale: float, best_vec: np.ndarray) -> np.ndarray:
        if self.strategy == "rand/1":
            r1, r2, r3 = _sample_distinct(self.population_size, target_idx, 3)
            donor = self.vectors[r1] + f_scale * (self.vectors[r2] - self.vectors[r3])
        elif self.strategy == "best/1":
            r1, r2 = _sample_distinct(self.population_size, target_idx, 2)
            donor = best_vec + f_scale * (self.vectors[r1] - self.vectors[r2])
        else:  # "current-to-best/1"
            r1, r2 = _sample_distinct(self.population_size, target_idx, 2)
            x_i = self.vectors[target_idx]
            donor = (
                x_i
                + f_scale * (best_vec - x_i)
                + f_scale * (self.vectors[r1] - self.vectors[r2])
            )

        return MultiShapeCodec.repair_bounds(donor, self.vectors[target_idx])

    def _crossover_binomial(
        self,
        target_vec: np.ndarray,
        donor_vec: np.ndarray,
        cr_rate: float,
    ) -> np.ndarray:
        if self.crossover_scope == "gene":
            row_mask = np.random.random((self.num_genes, 1)) < cr_rate
            g_rand = random.randrange(self.num_genes)
            row_mask[g_rand, 0] = True
            trial_vec = np.where(row_mask, donor_vec, target_vec)
        else:
            mask = np.random.random(donor_vec.shape) < cr_rate
            j_rand = random.randrange(donor_vec.size)
            r_idx, c_idx = divmod(j_rand, GENES_PER_SHAPE)
            mask[r_idx, c_idx] = True
            trial_vec = np.where(mask, donor_vec, target_vec)

        if (
            self.reorder_rate > 0.0
            and self.num_genes >= 2
            and random.random() < self.reorder_rate
        ):
            z1, z2 = random.sample(range(self.num_genes), 2)
            trial_vec = trial_vec.copy()
            trial_vec[[z1, z2]] = trial_vec[[z2, z1]]

        return trial_vec

    def step(self) -> bool:
        """Executa 1 geração síncrona do jDE / DE respeitando estritamente `self.max_fes`."""
        if self.fes >= self.max_fes or not self.population:
            return False

        self.generation += 1

        best_vec = self.vectors[self.best_idx]
        prev_best_loss = (
            self.best_individual.fitness
            if self.best_individual.fitness is not None
            else float("inf")
        )

        next_vectors: list[np.ndarray] = []
        next_pop: list[Individual] = []
        next_f: list[float] = []
        next_cr: list[float] = []

        for i in range(self.population_size):
            if self.fes >= self.max_fes:
                next_vectors.append(self.vectors[i])
                next_pop.append(self.population[i])
                next_f.append(self.f_values[i])
                next_cr.append(self.cr_values[i])
                continue

            if self.self_adaptive:
                f_trial = (
                    self.f_lower + random.random() * self.f_upper
                    if random.random() < self.tau_f
                    else self.f_values[i]
                )
                cr_trial = (
                    random.random()
                    if random.random() < self.tau_cr
                    else self.cr_values[i]
                )
            else:
                f_trial = self.f_values[i]
                cr_trial = self.cr_values[i]

            donor_vec = self._mutate_donor(i, f_trial, best_vec)
            trial_vec = self._crossover_binomial(self.vectors[i], donor_vec, cr_trial)

            trial_ind = self.codec.decode_individual(trial_vec)
            trial_loss = trial_ind.evaluate(self.evaluator)

            target_loss = self.population[i].fitness
            if target_loss is None:
                target_loss = float("inf")

            if trial_loss <= target_loss:
                next_vectors.append(trial_vec)
                next_pop.append(trial_ind)
                next_f.append(f_trial)
                next_cr.append(cr_trial)
            else:
                next_vectors.append(self.vectors[i])
                next_pop.append(self.population[i])
                next_f.append(self.f_values[i])
                next_cr.append(self.cr_values[i])

            self._notify_evaluation(trial_ind)

        self.vectors = next_vectors
        self.population = next_pop
        self.f_values = next_f
        self.cr_values = next_cr

        self.best_idx = min(
            range(self.population_size),
            key=lambda idx: self.population[idx].fitness
            if self.population[idx].fitness is not None
            else float("inf"),
        )
        new_best_loss = (
            self.best_individual.fitness
            if self.best_individual.fitness is not None
            else float("inf")
        )

        if new_best_loss < prev_best_loss:
            self.stagnant_steps = 0
            return True

        self.stagnant_steps += 1
        return False
