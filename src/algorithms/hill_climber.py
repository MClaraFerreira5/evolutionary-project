from __future__ import annotations

import random
from typing import Sequence
import numpy as np

from src.algorithms.base import EvolutionaryAlgorithm
from src.dna.gene import Circle, Gene, Line, Rectangle, Triangle, create_random_gene
from src.dna.individual import Individual
from src.engine.fitness import FitnessEvaluator


class AdaptiveHillClimber(EvolutionaryAlgorithm):
    """Estratégia Evolucionária (1 + lambda) Adaptativa projetada para alta convergência.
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
        shape_types: Sequence[str] = ("triangle", "circle", "rectangle"),
        max_generations: int = 10000,
        initial_strength: float = 1.0,
        min_strength: float = 0.10,
    ) -> None:
        super().__init__(
            evaluator=evaluator,
            num_genes=num_genes,
            shape_types=shape_types,
            max_generations=max_generations,
            initial_strength=initial_strength,
            min_strength=min_strength,
        )
        self.lambda_offspring = max(1, int(lambda_offspring))
        self.medium_rate = float(medium_rate)
        self.reorder_rate = float(reorder_rate)
        self.progressive_unlock = bool(progressive_unlock)
        self.use_error_guidance = bool(use_error_guidance)
        self.guided_respawn_rate = float(guided_respawn_rate)
        self.self_adaptive_mutation = bool(self_adaptive_mutation)
        self.tau_mutation = float(tau_mutation)

        self.best_individual.mut_strength = self.initial_strength
        self.best_individual.med_rate = self.medium_rate
        self.best_individual.reorder_prob = self.reorder_rate
        self.best_individual.respawn_prob = self.guided_respawn_rate

        self._cached_best_render: np.ndarray | None = None

        if self.progressive_unlock and self.num_genes > 15:
            initial_unlocked = max(12, int(self.num_genes * 0.15))
            for idx, gene in enumerate(self.best_individual.genes):
                gene.active = idx < initial_unlocked
            self.best_individual.evaluate(self.evaluator, force=True)

        self._refresh_best_cache()

    def _refresh_best_cache(self) -> None:
        self._cached_best_render = self.best_individual.render(
            self.evaluator.width,
            self.evaluator.height,
            bg_color=self.evaluator.mean_bg_color,
            base_image=self.evaluator.base_canvas,
        )

    def _unlocked_limit(self) -> int:
        if not self.progressive_unlock:
            return self.num_genes
        # Desbloqueia 100% dos genes até atingir 50% do total de gerações
        unlock_progress = min(1.0, self.generation / max(1.0, 0.50 * self.max_generations))
        min_genes = min(self.num_genes, max(12, int(self.num_genes * 0.15)))
        return min(
            self.num_genes,
            min_genes + int(round((self.num_genes - min_genes) * unlock_progress)),
        )

    def _create_error_guided_gene(self, strength: float) -> Gene:
        """Cria um novo gene focado em um ponto de alto erro residual na tela."""
        w, h = self.evaluator.width, self.evaluator.height
        assert self._cached_best_render is not None

        # Mapa de erro por pixel ponderado pelas bordas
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

        # Ajusta escala da nova forma proporcional ao estágio da evolução (grande no início, fina no fim)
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
        if self.self_adaptive_mutation and hasattr(self, "best_individual"):
            return self.best_individual.mut_strength
        return super().current_strength

    @property
    def active_medium_rate(self) -> float:
        if self.self_adaptive_mutation:
            return self.best_individual.med_rate
        return self.medium_rate

    @property
    def active_respawn_rate(self) -> float:
        if self.self_adaptive_mutation:
            return self.best_individual.respawn_prob
        return self.guided_respawn_rate

    def _generate_candidate(self, scheduled_strength: float, unlocked: int) -> Individual:
        candidate = self.best_individual.clone()
        candidate.fitness = None

        if self.self_adaptive_mutation:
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

        # Ativa novo gene recém-desbloqueado, se houver
        idx = random.randint(0, unlocked - 1)

        if self.use_error_guidance and (
            not candidate.genes[idx].active
            or random.random() < eff_respawn
        ):
            candidate.genes[idx] = self._create_error_guided_gene(eff_strength)
        else:
            candidate.genes[idx].active = True
            candidate.genes[idx].mutate(strength=eff_strength, medium_rate=eff_med)
            # Pequena chance de mutar um segundo gene em conjunto quando a força é alta
            if eff_strength > 0.5 and unlocked > 2 and random.random() < 0.25:
                idx2 = random.randint(0, unlocked - 1)
                candidate.genes[idx2].mutate(
                    strength=eff_strength, medium_rate=eff_med
                )

        # Troca ocasional de ordem entre camadas desbloqueadas
        if unlocked >= 2 and random.random() < eff_reorder:
            i, j = random.sample(range(unlocked), 2)
            candidate.genes[i], candidate.genes[j] = (
                candidate.genes[j],
                candidate.genes[i],
            )

        return candidate

    def step(self) -> bool:
        """Gera `lambda_offspring` candidatos mutados e aceita caso supere (ou empate) o melhor atual."""
        self.generation += 1
        scheduled_strength = super().current_strength
        unlocked = self._unlocked_limit()

        best_candidate: Individual | None = None
        best_cand_loss = float("inf")

        for _ in range(self.lambda_offspring):
            cand = self._generate_candidate(
                scheduled_strength=scheduled_strength, unlocked=unlocked
            )
            loss = cand.evaluate(self.evaluator)
            if loss < best_cand_loss:
                best_cand_loss = loss
                best_candidate = cand

        current_loss = (
            self.best_individual.fitness
            if self.best_individual.fitness is not None
            else float("inf")
        )

        # Aceita se melhorar estritamente (<= permite drift neutro seguro em platôs)
        if best_candidate is not None and best_cand_loss <= current_loss:
            strictly_better = best_cand_loss < current_loss
            prev_ind = self.best_individual
            if self.self_adaptive_mutation and strictly_better:
                # Suaviza a adoção das taxas vencedoras estilo jDE para evitar travamento prematuro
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
                # Em empate neutro preserva as taxas atuais do campeão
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
