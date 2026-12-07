from __future__ import annotations

import random
from typing import Literal, Sequence

from src.algorithms.base import EvolutionaryAlgorithm
from src.dna.individual import Individual
from src.engine.fitness import FitnessEvaluator
from src.engine.operators import CROSSOVER_REGISTRY, tournament_selection

CrossoverType = Literal["blend", "spatial"]


class GeneticAlgorithm(EvolutionaryAlgorithm):
    """Algoritmo Genético populacional com Seleção por Torneio, Crossover em Espaço Real
    (BLX-alpha ou Espacial 2D), Elitismo e Mutação Adaptativa.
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
        num_genes: int = 120,
        shape_types: Sequence[str] = ("triangle", "circle", "rectangle"),
        max_generations: int = 10000,
        initial_strength: float = 1.0,
        min_strength: float = 0.12,
    ) -> None:
        if crossover_type not in CROSSOVER_REGISTRY:
            raise ValueError(
                f"Crossover '{crossover_type}' desconhecido. Opções: {list(CROSSOVER_REGISTRY)}"
            )

        super().__init__(
            evaluator=evaluator,
            num_genes=num_genes,
            shape_types=shape_types,
            max_generations=max_generations,
            initial_strength=initial_strength,
            min_strength=min_strength,
        )

        self.population_size = max(4, int(population_size))
        self.elite_size = max(1, min(int(elite_size), self.population_size // 2))
        self.crossover_rate = float(crossover_rate)
        self.crossover_type: CrossoverType = crossover_type
        self.tournament_k = int(tournament_k)
        self.mutation_rate = float(mutation_rate)
        self.medium_rate = float(medium_rate)
        self.reorder_rate = float(reorder_rate)

        # Inicializa e avalia a população inicial (incluindo o best_individual da base)
        self.population: list[Individual] = [self.best_individual]
        for _ in range(self.population_size - 1):
            ind = Individual.create_random(
                num_genes=self.num_genes,
                width=self.evaluator.width,
                height=self.evaluator.height,
                shape_types=self.shape_types,
            )
            ind.evaluate(self.evaluator)
            self.population.append(ind)

        self.population.sort(key=lambda ind: ind.fitness or float("inf"))
        self.best_individual = self.population[0].clone()

    def step(self) -> bool:
        """Avança 1 geração completa da população."""
        self.generation += 1
        strength = self.current_strength
        crossover_fn = CROSSOVER_REGISTRY[self.crossover_type]

        # 1. Elitismo: preserva os melhores indivíduos intactos
        self.population.sort(key=lambda ind: ind.fitness or float("inf"))
        next_pop: list[Individual] = [
            ind.clone() for ind in self.population[: self.elite_size]
        ]

        # 2. Seleção, Crossover e Mutação até completar a nova população
        while len(next_pop) < self.population_size:
            parent_a = tournament_selection(self.population, k=self.tournament_k)
            parent_b = tournament_selection(self.population, k=self.tournament_k)

            if random.random() < self.crossover_rate:
                child1, child2 = crossover_fn(parent_a, parent_b)
            else:
                child1, child2 = parent_a.clone(), parent_b.clone()

            child1.mutate(
                mutation_rate=self.mutation_rate,
                strength=strength,
                medium_rate=self.medium_rate,
                reorder_rate=self.reorder_rate,
            )
            child1.evaluate(self.evaluator)
            next_pop.append(child1)

            if len(next_pop) < self.population_size:
                child2.mutate(
                    mutation_rate=self.mutation_rate,
                    strength=strength,
                    medium_rate=self.medium_rate,
                    reorder_rate=self.reorder_rate,
                )
                child2.evaluate(self.evaluator)
                next_pop.append(child2)

        self.population = next_pop
        self.population.sort(key=lambda ind: ind.fitness or float("inf"))

        best_gen = self.population[0]
        if (best_gen.fitness or float("inf")) < (
            self.best_individual.fitness or float("inf")
        ):
            self.best_individual = best_gen.clone()
            self.stagnant_steps = 0
            return True

        self.stagnant_steps += 1
        return False
