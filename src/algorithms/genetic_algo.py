from __future__ import annotations

import random
from typing import Callable, Literal, Sequence

from src.algorithms.base import EvolutionaryAlgorithm
from src.dna.individual import Individual
from src.engine.fitness import FitnessEvaluator
from src.engine.operators import CROSSOVER_REGISTRY, tournament_selection

CrossoverType = Literal["blend", "spatial"]


class GeneticAlgorithm(EvolutionaryAlgorithm):
    """Algoritmo Genético populacional com Seleção por Torneio, Crossover em Espaço Real
    (BLX-alpha ou Espacial 2D), Elitismo, Auto-Adaptação de Taxas e orçamento estrito de FES.
    """

    def __init__(
        self,
        evaluator: FitnessEvaluator,
        population_size: int = 30,
        elite_size: int = 2,
        crossover_rate: float = 0.80,
        crossover_type: CrossoverType = "blend",
        tournament_k: int = 3,
        mutation_rate: float = 0.04,
        medium_rate: float = 0.15,
        reorder_rate: float = 0.05,
        self_adaptive_mutation: bool = True,
        tau_mutation: float = 0.10,
        num_genes: int = 120,
        shape_types: Sequence[str] = ("triangle", "circle", "rectangle"),
        max_fes: int | None = None,
        max_generations: int = 100000,
        initial_strength: float = 1.0,
        min_strength: float = 0.12,
        skip_init_eval: bool = False,
        eval_observer: Callable[[Individual | None], None] | None = None,
    ) -> None:
        if crossover_type not in CROSSOVER_REGISTRY:
            raise ValueError(
                f"Crossover '{crossover_type}' desconhecido. Opções: {list(CROSSOVER_REGISTRY)}"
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
        self.elite_size = max(1, min(int(elite_size), self.population_size // 2))
        self.crossover_rate = float(crossover_rate)
        self.crossover_type: CrossoverType = crossover_type
        self.tournament_k = int(tournament_k)
        self.mutation_rate = float(mutation_rate)
        self.medium_rate = float(medium_rate)
        self.reorder_rate = float(reorder_rate)
        self.self_adaptive_mutation = bool(self_adaptive_mutation)
        self.tau_mutation = float(tau_mutation)

        self.population: list[Individual] = []
        if not skip_init_eval:
            init_count = min(self.population_size, self.max_fes)
            for _ in range(init_count):
                ind = Individual.create_random(
                    num_genes=self.num_genes,
                    width=self.evaluator.width,
                    height=self.evaluator.height,
                    shape_types=self.shape_types,
                )
                self._init_strategy_genes(ind)
                ind.evaluate(self.evaluator)
                self._notify_evaluation(ind)
                self.population.append(ind)

            self.population.sort(key=lambda ind: ind.fitness or float("inf"))
            if self.population:
                self.best_individual = self.population[0].clone()

    def _init_strategy_genes(self, ind: Individual) -> None:
        ind.mut_rate = self.mutation_rate
        ind.mut_strength = self.initial_strength
        ind.med_rate = self.medium_rate
        ind.reorder_prob = self.reorder_rate

    @property
    def mean_mutation_rate(self) -> float:
        if not self.self_adaptive_mutation or not self.population:
            return self.mutation_rate
        return sum(ind.mut_rate for ind in self.population) / len(self.population)

    @property
    def mean_medium_rate(self) -> float:
        if not self.self_adaptive_mutation or not self.population:
            return self.medium_rate
        return sum(ind.med_rate for ind in self.population) / len(self.population)

    @property
    def current_strength(self) -> float:
        if self.self_adaptive_mutation and hasattr(self, "population") and self.population:
            return sum(ind.mut_strength for ind in self.population) / len(self.population)
        return super().current_strength

    def _mutate_offspring(self, child: Individual, scheduled_strength: float) -> None:
        if self.self_adaptive_mutation:
            min_mr = max(0.002, 0.5 / max(1, self.num_genes))
            child.adapt_mutation_params(
                tau=self.tau_mutation,
                min_strength=self.min_strength,
                max_strength=self.initial_strength,
                min_mut_rate=min_mr,
                max_mut_rate=0.20,
            )
            child.mutate(
                mutation_rate=child.mut_rate,
                strength=child.mut_strength,
                medium_rate=child.med_rate,
                reorder_rate=child.reorder_prob,
            )
        else:
            child.mutate(
                mutation_rate=self.mutation_rate,
                strength=scheduled_strength,
                medium_rate=self.medium_rate,
                reorder_rate=self.reorder_rate,
            )

    def step(self) -> bool:
        """Avança 1 geração populacional respeitando estritamente o limite `self.max_fes`."""
        if self.fes >= self.max_fes or not self.population:
            return False

        self.generation += 1
        prev_best_loss = (
            self.best_individual.fitness
            if self.best_individual.fitness is not None
            else float("inf")
        )
        scheduled_strength = super().current_strength
        crossover_fn = CROSSOVER_REGISTRY[self.crossover_type]

        # 1. Elitismo (0 FES adicionais: fitness já calculado)
        self.population.sort(key=lambda ind: ind.fitness or float("inf"))
        next_pop: list[Individual] = [
            ind.clone() for ind in self.population[: self.elite_size]
        ]

        # 2. Seleção, Crossover e Mutação até completar a população ou esgotar max_fes
        while len(next_pop) < self.population_size and self.fes < self.max_fes:
            parent_a = tournament_selection(self.population, k=self.tournament_k)
            parent_b = tournament_selection(self.population, k=self.tournament_k)

            if random.random() < self.crossover_rate:
                child1, child2 = crossover_fn(parent_a, parent_b)
            else:
                child1, child2 = parent_a.clone(), parent_b.clone()

            self._mutate_offspring(child1, scheduled_strength)
            child1.evaluate(self.evaluator)
            self._notify_evaluation(child1)
            next_pop.append(child1)

            if len(next_pop) < self.population_size and self.fes < self.max_fes:
                self._mutate_offspring(child2, scheduled_strength)
                child2.evaluate(self.evaluator)
                self._notify_evaluation(child2)
                next_pop.append(child2)

        # Se max_fes terminou no meio da geração, preenche vagas restantes com sobreviventes atuais (0 FES)
        if len(next_pop) < len(self.population):
            pad_idx = self.elite_size
            while len(next_pop) < len(self.population) and pad_idx < len(self.population):
                next_pop.append(self.population[pad_idx].clone())
                pad_idx += 1

        self.population = next_pop
        self.population.sort(key=lambda ind: ind.fitness or float("inf"))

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
