from __future__ import annotations

import random
from typing import Callable, Sequence
import numpy as np

from src.algorithms.base import EvolutionaryAlgorithm
from src.dna.gene import Circle, Gene, Line, Rectangle, Triangle, create_random_gene
from src.dna.individual import Individual
from src.engine.fitness import FitnessEvaluator


class AdaptiveHillClimber(EvolutionaryAlgorithm):
    """Estratégia Evolucionária (1 + lambda) Adaptativa e Baseline (1 + 1) estilo Berg.

    Quando `progressive_unlock=False`, `use_error_guidance=False`,
    `self_adaptive_mutation=False` e `constant_strength=True` (`lambda_offspring=1`),
    opera exatamente como o Hill Climber (1+1) cego clássico estilo Berg / EvoLisa.
    """

    def __init__(
        self,
        evaluator: FitnessEvaluator,
        num_genes: int = 150,
        lambda_offspring: int = 1,
        medium_rate: float = 0.15,
        reorder_rate: float = 0.04,
        progressive_unlock: bool = True,
        use_error_guidance: bool = True,
        guided_respawn_rate: float = 0.08,
        self_adaptive_mutation: bool = True,
        tau_mutation: float = 0.12,
        constant_strength: bool = False,
        allow_gene_toggle: bool = True,
        shape_types: Sequence[str] = ("triangle", "circle", "rectangle"),
        max_fes: int | None = None,
        max_generations: int = 100000,
        initial_strength: float = 1.0,
        min_strength: float = 0.10,
        skip_init_eval: bool = False,
        eval_observer: Callable[[Individual | None], None] | None = None,
    ) -> None:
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
        self.lambda_offspring = max(1, int(lambda_offspring))
        self.medium_rate = float(medium_rate)
        self.reorder_rate = float(reorder_rate)
        self.progressive_unlock = bool(progressive_unlock)
        self.use_error_guidance = bool(use_error_guidance)
        self.guided_respawn_rate = float(guided_respawn_rate)
        self.self_adaptive_mutation = bool(self_adaptive_mutation)
        self.tau_mutation = float(tau_mutation)
        self.constant_strength = bool(constant_strength)
        self.allow_gene_toggle = bool(allow_gene_toggle)

        self._cached_best_render: np.ndarray | None = None

        if not skip_init_eval:
            init_ind = Individual.create_random(
                num_genes=self.num_genes,
                width=self.evaluator.width,
                height=self.evaluator.height,
                shape_types=self.shape_types,
            )
            init_ind.mut_strength = self.initial_strength
            init_ind.med_rate = self.medium_rate
            init_ind.reorder_prob = self.reorder_rate
            init_ind.respawn_prob = self.guided_respawn_rate

            if self.progressive_unlock and self.num_genes > 15:
                initial_unlocked = max(12, int(self.num_genes * 0.15))
                for idx, gene in enumerate(init_ind.genes):
                    gene.active = idx < initial_unlocked

            init_ind.evaluate(self.evaluator)
            self.best_individual = init_ind
            self._notify_evaluation(init_ind)
            self._refresh_best_cache()

    def _refresh_best_cache(self) -> None:
        if not self.use_error_guidance or not self.best_individual.genes:
            self._cached_best_render = None
            return
        self._cached_best_render = self.best_individual.render(
            self.evaluator.width,
            self.evaluator.height,
            bg_color=self.evaluator.mean_bg_color,
            base_image=self.evaluator.base_canvas,
        )

    def _unlocked_limit(self) -> int:
        if not self.progressive_unlock:
            return self.num_genes
        # Desbloqueia 100% dos genes ao atingir 50% do orçamento total de FES
        unlock_progress = min(1.0, self.fes / max(1.0, 0.50 * self.max_fes))
        min_genes = min(self.num_genes, max(12, int(self.num_genes * 0.15)))
        return min(
            self.num_genes,
            min_genes + int(round((self.num_genes - min_genes) * unlock_progress)),
        )

    def _create_error_guided_gene(self, strength: float) -> Gene:
        """Cria um novo gene focado em um ponto de alto erro residual na tela."""
        w, h = self.evaluator.width, self.evaluator.height
        if self._cached_best_render is None:
            self._refresh_best_cache()
        assert self._cached_best_render is not None

        diff = np.mean(np.abs(self._cached_best_render - self.evaluator.target_rgb), axis=2)
        prob = (diff * self.evaluator.weight_map).ravel().astype(np.float64)
        total = float(np.sum(prob))
        if total > 1e-8:
            prob /= total
            flat_idx = int(np.random.choice(prob.size, p=prob))
            py, px = divmod(flat_idx, w)
        else:
            px, py = random.randint(0, w - 1), random.randint(0, h - 1)

        tr, tg, tb = self.evaluator.target_rgb[py, px]
        color = (
            int(np.clip(tr + random.gauss(0, 12), 0, 255)),
            int(np.clip(tg + random.gauss(0, 12), 0, 255)),
            int(np.clip(tb + random.gauss(0, 12), 0, 255)),
            random.randint(45, 175),
        )

        gene = create_random_gene(w, h, shape_types=self.shape_types)
        gene.color = color
        gene.active = True

        spread_x = max(3, int(w * (0.04 + 0.22 * strength)))
        spread_y = max(3, int(h * (0.04 + 0.22 * strength)))

        if isinstance(gene, Triangle):
            gene.vertices = [
                (
                    max(0, min(w, px + random.randint(-spread_x, spread_x))),
                    max(0, min(h, py + random.randint(-spread_y, spread_y))),
                )
                for _ in range(3)
            ]
        elif isinstance(gene, Circle):
            gene.cx, gene.cy = px, py
            gene.rx = random.randint(2, spread_x)
            gene.ry = random.randint(2, spread_y)
        elif isinstance(gene, Rectangle):
            gene.cx, gene.cy = px, py
            gene.half_w = random.randint(2, spread_x)
            gene.half_h = random.randint(2, spread_y)
        elif isinstance(gene, Line):
            gene.p1 = (px, py)
            gene.p2 = (
                max(0, min(w, px + random.randint(-spread_x, spread_x))),
                max(0, min(h, py + random.randint(-spread_y, spread_y))),
            )

        return gene

    @property
    def current_strength(self) -> float:
        if self.constant_strength:
            return self.initial_strength
        if self.self_adaptive_mutation and hasattr(self, "best_individual") and self.best_individual.genes:
            return self.best_individual.mut_strength
        return super().current_strength

    @property
    def active_medium_rate(self) -> float:
        if self.self_adaptive_mutation and self.best_individual.genes:
            return self.best_individual.med_rate
        return self.medium_rate

    @property
    def active_respawn_rate(self) -> float:
        if self.self_adaptive_mutation and self.best_individual.genes:
            return self.best_individual.respawn_prob
        return self.guided_respawn_rate

    def _generate_candidate(self, scheduled_strength: float, unlocked: int) -> Individual:
        candidate = self.best_individual.clone()
        candidate.fitness = None

        if self.constant_strength:
            eff_strength = self.initial_strength
            eff_med = self.medium_rate
            eff_reorder = self.reorder_rate
            eff_respawn = 0.0
        elif self.self_adaptive_mutation:
            candidate.adapt_mutation_params(
                tau=self.tau_mutation,
                min_strength=self.min_strength,
                max_strength=self.initial_strength,
            )
            eff_strength = candidate.mut_strength
            eff_med = candidate.med_rate
            eff_reorder = candidate.reorder_prob
            eff_respawn = candidate.respawn_prob
        else:
            eff_strength = scheduled_strength
            eff_med = self.medium_rate
            eff_reorder = self.reorder_rate
            eff_respawn = self.guided_respawn_rate

        idx = random.randint(0, unlocked - 1)

        if self.use_error_guidance and (
            not candidate.genes[idx].active
            or random.random() < eff_respawn
        ):
            candidate.genes[idx] = self._create_error_guided_gene(eff_strength)
        else:
            candidate.genes[idx].active = True
            candidate.genes[idx].mutate(
                strength=eff_strength,
                medium_rate=eff_med,
                allow_toggle=self.allow_gene_toggle,
            )
            if (
                not self.constant_strength
                and eff_strength > 0.5
                and unlocked > 2
                and random.random() < 0.25
            ):
                idx2 = random.randint(0, unlocked - 1)
                candidate.genes[idx2].mutate(
                    strength=eff_strength,
                    medium_rate=eff_med,
                    allow_toggle=self.allow_gene_toggle,
                )

        if unlocked >= 2 and random.random() < eff_reorder:
            i, j = random.sample(range(unlocked), 2)
            candidate.genes[i], candidate.genes[j] = (
                candidate.genes[j],
                candidate.genes[i],
            )

        return candidate

    def step(self) -> bool:
        """Gera até `lambda_offspring` candidatos respeitando `max_fes` e aceita se `<= current_loss`."""
        if self.fes >= self.max_fes:
            return False

        self.generation += 1
        scheduled_strength = (
            self.initial_strength if self.constant_strength else super().current_strength
        )
        unlocked = self._unlocked_limit()

        current_loss = (
            self.best_individual.fitness
            if self.best_individual.fitness is not None
            else float("inf")
        )
        prev_ind = self.best_individual

        best_candidate: Individual | None = None
        best_cand_loss = float("inf")

        for _ in range(self.lambda_offspring):
            if self.fes >= self.max_fes:
                break
            cand = self._generate_candidate(
                scheduled_strength=scheduled_strength, unlocked=unlocked
            )
            loss = cand.evaluate(self.evaluator)
            if loss < best_cand_loss:
                best_cand_loss = loss
                best_candidate = cand
            self._notify_evaluation(cand)

        if best_candidate is not None and best_cand_loss <= current_loss:
            strictly_better = best_cand_loss < current_loss
            if self.self_adaptive_mutation and strictly_better:
                best_candidate.mut_strength = (
                    0.65 * best_candidate.mut_strength + 0.35 * prev_ind.mut_strength
                )
                best_candidate.med_rate = (
                    0.65 * best_candidate.med_rate + 0.35 * prev_ind.med_rate
                )
                best_candidate.reorder_prob = (
                    0.65 * best_candidate.reorder_prob + 0.35 * prev_ind.reorder_prob
                )
                best_candidate.respawn_prob = (
                    0.65 * best_candidate.respawn_prob + 0.35 * prev_ind.respawn_prob
                )
            elif self.self_adaptive_mutation:
                best_candidate.mut_strength = prev_ind.mut_strength
                best_candidate.med_rate = prev_ind.med_rate
                best_candidate.reorder_prob = prev_ind.reorder_prob
                best_candidate.respawn_prob = prev_ind.respawn_prob

            self.best_individual = best_candidate
            if strictly_better:
                self._refresh_best_cache()
                self.stagnant_steps = 0
                return True

        self.stagnant_steps += 1
        return False
