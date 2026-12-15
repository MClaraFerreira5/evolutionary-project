from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Callable, Literal, Sequence
import numpy as np

from src.algorithms.base import EvolutionaryAlgorithm
from src.dna.codec import (
    ACTIVE_THRESHOLD,
    GENES_PER_SHAPE,
    IDX_ACTIVE,
    MultiShapeCodec,
)
from src.dna.gene import Circle, Gene, Line, Rectangle, Triangle, create_random_gene
from src.dna.individual import Individual
from src.engine.compression import measure_individual_bytes
from src.engine.fitness import FitnessEvaluator

ComplexityMetric = Literal["bytes", "shapes"]
VALID_COMPLEXITY_METRICS: tuple[str, ...] = ("bytes", "shapes")


@dataclass
class ParetoEntry:
    """Solução avaliada nos dois objetivos: Qualidade (erro f1) x Complexidade (bytes ou formas f2)."""

    individual: Individual
    vector: np.ndarray
    f1_loss: float
    f2_complexity: int
    active_shapes: int
    evg_bytes: int
    raw_bytes: int
    psnr_db: float
    relative_fitness: float
    f_scale: float = 0.50
    cr_rate: float = 0.30
    rank: int = 0
    crowding_distance: float = 0.0


def dominates(a: ParetoEntry, b: ParetoEntry) -> bool:
    """Retorna True se `a` Pareto-domina `b` (minimização simultânea de `f1_loss` e `f2_complexity`)."""
    return (
        a.f1_loss <= b.f1_loss
        and a.f2_complexity <= b.f2_complexity
        and (a.f1_loss < b.f1_loss - 1e-12 or a.f2_complexity < b.f2_complexity)
    )


def fast_non_dominated_sort(entries: list[ParetoEntry]) -> list[list[ParetoEntry]]:
    """Ordenação não-dominada rápida do NSGA-II (Deb et al., 2002)."""
    n = len(entries)
    if n == 0:
        return []

    dominated_sets: list[list[int]] = [[] for _ in range(n)]
    dom_counts = [0] * n
    first_front_idxs: list[int] = []

    for p in range(n):
        ep = entries[p]
        for q in range(n):
            if p == q:
                continue
            eq = entries[q]
            if dominates(ep, eq):
                dominated_sets[p].append(q)
            elif dominates(eq, ep):
                dom_counts[p] += 1
        if dom_counts[p] == 0:
            ep.rank = 0
            first_front_idxs.append(p)

    fronts_idxs: list[list[int]] = [first_front_idxs]
    curr = 0
    while curr < len(fronts_idxs) and fronts_idxs[curr]:
        next_front: list[int] = []
        for p in fronts_idxs[curr]:
            for q in dominated_sets[p]:
                dom_counts[q] -= 1
                if dom_counts[q] == 0:
                    entries[q].rank = curr + 1
                    next_front.append(q)
        if next_front:
            fronts_idxs.append(next_front)
        curr += 1

    return [[entries[idx] for idx in front] for front in fronts_idxs if front]


def assign_crowding_distance(front: list[ParetoEntry]) -> None:
    """Calcula a distância de aglomeração (Crowding Distance) preservando extremos da fronteira."""
    k = len(front)
    if k == 0:
        return
    for entry in front:
        entry.crowding_distance = 0.0
    if k <= 2:
        for entry in front:
            entry.crowding_distance = float("inf")
        return

    # Objetivo 1: f1_loss
    front.sort(key=lambda e: e.f1_loss)
    front[0].crowding_distance = float("inf")
    front[-1].crowding_distance = float("inf")
    span_f1 = front[-1].f1_loss - front[0].f1_loss
    if span_f1 > 1e-12:
        for i in range(1, k - 1):
            if front[i].crowding_distance != float("inf"):
                front[i].crowding_distance += (
                    front[i + 1].f1_loss - front[i - 1].f1_loss
                ) / span_f1

    # Objetivo 2: f2_complexity
    front.sort(key=lambda e: e.f2_complexity)
    front[0].crowding_distance = float("inf")
    front[-1].crowding_distance = float("inf")
    span_f2 = float(front[-1].f2_complexity - front[0].f2_complexity)
    if span_f2 > 1e-12:
        for i in range(1, k - 1):
            if front[i].crowding_distance != float("inf"):
                front[i].crowding_distance += (
                    front[i + 1].f2_complexity - front[i - 1].f2_complexity
                ) / span_f2


class MultiObjectiveEvolution(EvolutionaryAlgorithm):
    """Algoritmo Evolucionário Multiobjetivo (NSGA-II + jDE no Genoma Multiforma)
    otimizando simultaneamente:
      - Objetivo 1 (Minimizar): Erro perceptual/pixel da reconstrução (`f1_loss`)
      - Objetivo 2 (Minimizar): Complexidade da representação (`bytes` do vetor `.evg` ou `shapes` ativas)

    Mantém um arquivo externo exato de soluções Pareto-ótimas para comparação direta
    de Taxa-Distorção contra codecs clássicos (JPEG e WebP) no mesmo orçamento de bytes.
    """

    def __init__(
        self,
        evaluator: FitnessEvaluator,
        population_size: int = 36,
        complexity_metric: ComplexityMetric = "bytes",
        archive_limit: int = 120,
        use_zlib: bool = True,
        use_error_guidance: bool = True,
        medium_rate: float = 0.15,
        reorder_rate: float = 0.04,
        self_adaptive_mutation: bool = True,
        tau_mutation: float = 0.10,
        f_init: float = 0.50,
        cr_init: float = 0.25,
        f_lower: float = 0.10,
        f_upper: float = 0.90,
        tau_f: float = 0.10,
        tau_cr: float = 0.10,
        num_genes: int = 150,
        shape_types: Sequence[str] = ("triangle", "circle", "rectangle"),
        max_fes: int | None = None,
        max_generations: int = 100000,
        initial_strength: float = 1.0,
        min_strength: float = 0.10,
        seed_individual: Individual | None = None,
        skip_init_eval: bool = False,
        eval_observer: Callable[[Individual | None], None] | None = None,
    ) -> None:
        if complexity_metric not in VALID_COMPLEXITY_METRICS:
            raise ValueError(
                f"Métrica de complexidade '{complexity_metric}' inválida. Opções: {VALID_COMPLEXITY_METRICS}"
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

        self.population_size = max(8, int(population_size))
        self.complexity_metric: ComplexityMetric = complexity_metric
        self.archive_limit = max(16, int(archive_limit))
        self.use_zlib = bool(use_zlib)
        self.use_error_guidance = bool(use_error_guidance)
        self.medium_rate = float(medium_rate)
        self.reorder_rate = float(reorder_rate)
        self.self_adaptive_mutation = bool(self_adaptive_mutation)
        self.tau_mutation = float(tau_mutation)

        self.f_init = float(f_init)
        self.cr_init = float(cr_init)
        self.f_lower = float(f_lower)
        self.f_upper = float(f_upper)
        self.tau_f = float(tau_f)
        self.tau_cr = float(tau_cr)

        self.codec = MultiShapeCodec(
            width=self.evaluator.width,
            height=self.evaluator.height,
            shape_types=self.shape_types,
        )

        self.entries: list[ParetoEntry] = []
        self.archive: list[ParetoEntry] = []

        if not skip_init_eval:
            self._initialize_stratified_population(seed_individual=seed_individual)

    def _evaluate_entry(
        self,
        ind: Individual,
        vec: np.ndarray | None = None,
        f_scale: float | None = None,
        cr_rate: float | None = None,
    ) -> ParetoEntry:
        """Avalia qualidade e tamanho em bytes/formas em uma única passagem de renderização."""
        if ind.num_active_genes == 0 and ind.genes:
            ind.genes[0].active = True

        if self.evaluator.internal_edges is not None:
            self.evaluator.constrain_genes_to_tile(ind.genes)

        rendered = ind.render(
            self.evaluator.width,
            self.evaluator.height,
            bg_color=self.evaluator.mean_bg_color,
            base_image=self.evaluator.base_canvas,
        )
        n_active = ind.num_active_genes
        # Calcula erro puro da imagem (sem parsimony_weight escalar, pois complexidade já é o 2º objetivo!)
        saved_parsimony = self.evaluator.parsimony_weight
        self.evaluator.parsimony_weight = 0.0
        try:
            metrics = self.evaluator.compute_benchmark_metrics(
                rendered, num_active_genes=n_active
            )
        finally:
            self.evaluator.parsimony_weight = saved_parsimony

        ind.fitness = metrics["loss"]
        evg_bytes, raw_bytes = measure_individual_bytes(
            ind, self.evaluator, use_zlib=self.use_zlib
        )
        f2 = evg_bytes if self.complexity_metric == "bytes" else n_active

        if vec is None:
            vec = self.codec.encode_individual(ind, randomize_latent=True)

        entry = ParetoEntry(
            individual=ind,
            vector=vec,
            f1_loss=metrics["loss"],
            f2_complexity=int(f2),
            active_shapes=n_active,
            evg_bytes=evg_bytes,
            raw_bytes=raw_bytes,
            psnr_db=metrics["psnr_db"],
            relative_fitness=metrics["relative_fitness"],
            f_scale=self.f_init if f_scale is None else f_scale,
            cr_rate=self.cr_init if cr_rate is None else cr_rate,
        )
        self._update_archive([entry])
        self._notify_evaluation(ind)
        return entry

    def _initialize_stratified_population(
        self,
        seed_individual: Individual | None = None,
    ) -> None:
        """Inicializa a população cobrindo todo o espectro de complexidade [2 .. num_genes] formas."""
        min_k = min(self.num_genes, max(2, self.num_genes // 25))
        initial_entries: list[ParetoEntry] = []
        init_count = max(2, min(self.population_size, self.max_fes))

        for idx in range(init_count):
            if self.fes >= self.max_fes:
                break
            frac = idx / max(1, init_count - 1)
            active_budget = max(
                1,
                min(
                    self.num_genes,
                    int(round(min_k + frac * (self.num_genes - min_k))),
                ),
            )

            if seed_individual is not None and idx % 2 == 0:
                ind = seed_individual.clone()
                for g_i, g in enumerate(ind.genes):
                    g.active = g_i < active_budget
            else:
                ind = Individual.create_random(
                    num_genes=self.num_genes,
                    width=self.evaluator.width,
                    height=self.evaluator.height,
                    shape_types=self.shape_types,
                )
                for g_i, g in enumerate(ind.genes):
                    g.active = g_i < active_budget

            vec = self.codec.encode_individual(ind, randomize_latent=True)
            dec = self.codec.decode_individual(vec)
            initial_entries.append(self._evaluate_entry(dec, vec=vec))

        fronts = fast_non_dominated_sort(initial_entries)
        for front in fronts:
            assign_crowding_distance(front)

        self.entries = initial_entries
        self._sync_best_individual()

    def _update_archive(self, candidates: Sequence[ParetoEntry]) -> None:
        """Atualiza o arquivo externo 2D exato de soluções Pareto não-dominadas em O(M log M)."""
        merged = list(self.archive) + list(candidates)
        if not merged:
            return

        # Ordena por complexidade crescente e menor erro como desempate
        merged.sort(key=lambda e: (e.f2_complexity, e.f1_loss))

        non_dominated: list[ParetoEntry] = []
        best_f1_so_far = float("inf")
        last_f2 = -1

        for entry in merged:
            if entry.f2_complexity == last_f2:
                continue
            if entry.f1_loss < best_f1_so_far - 1e-12:
                cloned_entry = ParetoEntry(
                    individual=entry.individual.clone(),
                    vector=entry.vector.copy(),
                    f1_loss=entry.f1_loss,
                    f2_complexity=entry.f2_complexity,
                    active_shapes=entry.active_shapes,
                    evg_bytes=entry.evg_bytes,
                    raw_bytes=entry.raw_bytes,
                    psnr_db=entry.psnr_db,
                    relative_fitness=entry.relative_fitness,
                    f_scale=entry.f_scale,
                    cr_rate=entry.cr_rate,
                    rank=0,
                )
                non_dominated.append(cloned_entry)
                best_f1_so_far = entry.f1_loss
                last_f2 = entry.f2_complexity

        assign_crowding_distance(non_dominated)
        if len(non_dominated) > self.archive_limit:
            # Preserva sempre os dois extremos e seleciona os pontos mais bem espaçados
            non_dominated.sort(key=lambda e: e.f2_complexity)
            extremes = [non_dominated[0], non_dominated[-1]]
            interior = sorted(
                non_dominated[1:-1],
                key=lambda e: e.crowding_distance,
                reverse=True,
            )[: self.archive_limit - 2]
            non_dominated = sorted(extremes + interior, key=lambda e: e.f2_complexity)
            assign_crowding_distance(non_dominated)
        else:
            non_dominated.sort(key=lambda e: e.f2_complexity)

        self.archive = non_dominated

    def _sync_best_individual(self) -> bool:
        """Sincroniza `self.best_individual` com o ponto de maior fidelidade visual do arquivo Pareto."""
        if not self.archive:
            return False
        top_quality = min(self.archive, key=lambda e: e.f1_loss)
        prev_loss = (
            self.best_individual.fitness
            if self.best_individual.fitness is not None
            else float("inf")
        )
        if top_quality.f1_loss < prev_loss - 1e-12:
            self.best_individual = top_quality.individual.clone()
            return True
        return False

    def get_pareto_front(self) -> list[ParetoEntry]:
        """Retorna a fronteira de Pareto ordenada da solução mais compacta à mais detalhada."""
        return sorted(self.archive, key=lambda e: (e.evg_bytes, e.active_shapes))

    def get_knee_solution(self) -> ParetoEntry:
        """Identifica o Ponto de Joelho (Knee Point) da fronteira maximizando a distância à corda extremo-a-extremo."""
        front = self.get_pareto_front()
        if len(front) <= 2:
            return front[-1]

        min_b = float(front[0].f2_complexity)
        max_b = float(front[-1].f2_complexity)
        psnrs = [e.psnr_db for e in front]
        min_p = min(psnrs)
        max_p = max(psnrs)

        span_b = max(1e-9, max_b - min_b)
        span_p = max(1e-9, max_p - min_p)

        best_entry = front[len(front) // 2]
        best_score = -float("inf")
        for entry in front:
            b_norm = (entry.f2_complexity - min_b) / span_b
            p_norm = (entry.psnr_db - min_p) / span_p
            score = p_norm - b_norm
            if score > best_score:
                best_score = score
                best_entry = entry
        return best_entry

    def get_representative_solutions(self) -> list[tuple[str, ParetoEntry]]:
        """Seleciona até 3 soluções representativas (Compacta, Joelho e Alta Fidelidade)."""
        front = self.get_pareto_front()
        if not front:
            return []
        if len(front) == 1:
            return [("Solução Única", front[0])]

        knee = self.get_knee_solution()
        high = front[-1]

        # Escolhe uma solução compacta com ao menos algumas formas para estrutura reconhecível
        compact_candidates = [
            e
            for e in front
            if e.f2_complexity < knee.f2_complexity and e.active_shapes >= min(4, high.active_shapes)
        ]
        compact = (
            compact_candidates[len(compact_candidates) // 3]
            if compact_candidates
            else front[0]
        )

        reps: list[tuple[str, ParetoEntry]] = [("Compacto", compact)]
        if knee.f2_complexity != compact.f2_complexity:
            reps.append(("Joelho (Equilíbrio)", knee))
        if high.f2_complexity != reps[-1][1].f2_complexity:
            reps.append(("Alta Fidelidade", high))
        return reps

    @property
    def pareto_summary_text(self) -> str:
        front = self.get_pareto_front()
        if not front:
            return "Fronteira de Pareto vazia"
        knee = self.get_knee_solution()
        low, high = front[0], front[-1]
        return (
            f"Pareto: {len(front)} sols | "
            f"{low.active_shapes}–{high.active_shapes} formas ({low.evg_bytes}B–{high.evg_bytes}B) | "
            f"Joelho: {knee.relative_fitness:.1f}% @ {knee.evg_bytes}B"
        )

    def _tournament_select(self) -> ParetoEntry:
        if len(self.entries) < 2:
            return self.entries[0]
        a, b = random.sample(self.entries, 2)
        if a.rank != b.rank:
            return a if a.rank < b.rank else b
        if a.crowding_distance != b.crowding_distance:
            return a if a.crowding_distance > b.crowding_distance else b
        return a if random.random() < 0.5 else b

    def _create_error_guided_gene_for(
        self,
        parent_ind: Individual,
        strength: float,
    ) -> Gene:
        """Gera uma nova primitiva focada em região de alto erro residual x Sobel do pai."""
        w, h = self.evaluator.width, self.evaluator.height
        rendered = parent_ind.render(
            w,
            h,
            bg_color=self.evaluator.mean_bg_color,
            base_image=self.evaluator.base_canvas,
        )
        diff = np.mean(np.abs(rendered - self.evaluator.target_rgb), axis=2)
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

    def _produce_offspring(
        self,
        sorted_by_f2: list[ParetoEntry],
        pos_map: dict[int, int],
        strength: float,
    ) -> ParetoEntry:
        parent = self._tournament_select()

        # Auto-adaptação jDE dos parâmetros F e CR por indivíduo
        f_trial = (
            self.f_lower + random.random() * self.f_upper
            if random.random() < self.tau_f
            else parent.f_scale
        )
        cr_trial = (
            random.uniform(0.02, 0.65)
            if random.random() < self.tau_cr
            else parent.cr_rate
        )

        op_roll = random.random()

        # Operador 1 (40%): Mutação Diferencial jDE Assortativa por vizinhança de complexidade
        if op_roll < 0.40 and len(sorted_by_f2) >= 4:
            p_pos = pos_map.get(id(parent), len(sorted_by_f2) // 2)
            radius = max(2, len(sorted_by_f2) // 4)
            if random.random() < 0.75:
                lo = max(0, p_pos - radius)
                hi = min(len(sorted_by_f2), p_pos + radius + 1)
                pool = [e for e in sorted_by_f2[lo:hi] if e is not parent]
            else:
                pool = [e for e in sorted_by_f2 if e is not parent]

            if len(pool) < 3:
                pool = [e for e in sorted_by_f2 if e is not parent]

            mates = random.sample(pool, 3)
            best_mate = min(mates, key=lambda e: e.f1_loss)
            others = [m for m in mates if m is not best_mate]
            r1, r2 = others[0], others[1]

            x_i = parent.vector
            donor = (
                x_i
                + f_trial * (best_mate.vector - x_i)
                + f_trial * (r1.vector - r2.vector)
            )
            MultiShapeCodec.repair_bounds(donor, x_i)

            mask = np.random.random(donor.shape) < cr_trial
            j_rand = random.randrange(donor.size)
            r_idx, c_idx = divmod(j_rand, GENES_PER_SHAPE)
            mask[r_idx, c_idx] = True

            trial_vec = np.where(mask, donor, x_i)
            # Preserva majoritariamente a máscara de ativação do pai para não descaracterizar seu nicho f2
            keep_act = np.random.random(self.num_genes) < 0.85
            trial_vec[keep_act, IDX_ACTIVE] = x_i[keep_act, IDX_ACTIVE]

            child_ind = self.codec.decode_individual(trial_vec)
            return self._evaluate_entry(
                child_ind, vec=trial_vec, f_scale=f_trial, cr_rate=cr_trial
            )

        # Para os demais operadores, trabalha diretamente sobre o clone fenotípico e recodifica
        child_ind = parent.individual.clone()
        if self.self_adaptive_mutation:
            child_ind.adapt_mutation_params(
                tau=self.tau_mutation,
                min_strength=self.min_strength,
                max_strength=self.initial_strength,
            )
            eff_strength = child_ind.mut_strength
            eff_med = child_ind.med_rate
            eff_reorder = child_ind.reorder_prob
        else:
            eff_strength = strength
            eff_med = self.medium_rate
            eff_reorder = self.reorder_rate

        active_idxs = [idx for idx, g in enumerate(child_ind.genes) if g.active]
        inactive_idxs = [idx for idx, g in enumerate(child_ind.genes) if not g.active]

        # Operador 2 (36%): Refinamento Cirúrgico de Formas Ativas (sobe PSNR no mesmo tamanho!)
        if op_roll < 0.76 and active_idxs:
            idx1 = random.choice(active_idxs)
            child_ind.genes[idx1].mutate(strength=eff_strength, medium_rate=eff_med)
            child_ind.genes[idx1].active = True
            if eff_strength > 0.45 and len(active_idxs) > 2 and random.random() < 0.25:
                idx2 = random.choice(active_idxs)
                child_ind.genes[idx2].mutate(
                    strength=eff_strength, medium_rate=eff_med
                )
                child_ind.genes[idx2].active = True

            if len(active_idxs) >= 2 and random.random() < eff_reorder:
                i1, i2 = random.sample(active_idxs, 2)
                child_ind.genes[i1], child_ind.genes[i2] = (
                    child_ind.genes[i2],
                    child_ind.genes[i1],
                )

        # Operador 3 (12%): Poda Inteligente de Complexidade (reduz formas/bytes na fronteira!)
        elif op_roll < 0.88 and len(active_idxs) > 1:
            num_prune = 2 if (len(active_idxs) > 35 and random.random() < 0.35) else 1
            # Prefere podar formas mais transparentes (menor impacto visual por byte economizado)
            if random.random() < 0.70:
                ranked_by_alpha = sorted(
                    active_idxs, key=lambda idx: child_ind.genes[idx].color[3]
                )
                candidates = ranked_by_alpha[: max(2, len(ranked_by_alpha) // 3)]
                to_off = random.sample(candidates, min(num_prune, len(candidates)))
            else:
                to_off = random.sample(active_idxs, min(num_prune, len(active_idxs)))

            for idx in to_off:
                child_ind.genes[idx].active = False

            rem_active = [idx for idx, g in enumerate(child_ind.genes) if g.active]
            if rem_active:
                tweak_idx = random.choice(rem_active)
                child_ind.genes[tweak_idx].mutate(
                    strength=eff_strength * 0.7, medium_rate=eff_med
                )
                child_ind.genes[tweak_idx].active = True

        # Operador 4 (12%): Expansão Guiada por Erro Residual (explora maior fidelidade na fronteira!)
        else:
            if inactive_idxs:
                add_idx = inactive_idxs[0] if random.random() < 0.6 else random.choice(inactive_idxs)
                if self.use_error_guidance:
                    child_ind.genes[add_idx] = self._create_error_guided_gene_for(
                        child_ind, eff_strength
                    )
                else:
                    child_ind.genes[add_idx].active = True
                    child_ind.genes[add_idx].mutate(
                        strength=eff_strength, medium_rate=eff_med
                    )
                    child_ind.genes[add_idx].active = True
            elif active_idxs:
                rep_idx = random.choice(active_idxs)
                if self.use_error_guidance and random.random() < 0.5:
                    child_ind.genes[rep_idx] = self._create_error_guided_gene_for(
                        child_ind, eff_strength
                    )
                else:
                    child_ind.genes[rep_idx].mutate(
                        strength=eff_strength, medium_rate=eff_med
                    )
                    child_ind.genes[rep_idx].active = True

        vec = self.codec.encode_individual(child_ind, randomize_latent=False)
        for idx, g in enumerate(child_ind.genes):
            vec[idx, IDX_ACTIVE] = 0.80 if g.active else 0.05
        return self._evaluate_entry(
            child_ind, vec=vec, f_scale=f_trial, cr_rate=cr_trial
        )

    def _select_next_population(
        self,
        combined: list[ParetoEntry],
    ) -> list[ParetoEntry]:
        """Seleção ambiental NSGA-II (R_t = P_t U Q_t -> P_{t+1}) com remoção de clones exatos."""
        unique: list[ParetoEntry] = []
        duplicates: list[ParetoEntry] = []
        seen_keys: set[tuple[int, int]] = set()

        for entry in combined:
            key = (entry.f2_complexity, int(round(entry.f1_loss * 1e5)))
            if key not in seen_keys:
                seen_keys.add(key)
                unique.append(entry)
            else:
                duplicates.append(entry)

        fronts = fast_non_dominated_sort(unique)
        next_entries: list[ParetoEntry] = []

        for front in fronts:
            assign_crowding_distance(front)
            if len(next_entries) + len(front) <= self.population_size:
                next_entries.extend(front)
            else:
                needed = self.population_size - len(next_entries)
                front.sort(key=lambda e: e.crowding_distance, reverse=True)
                next_entries.extend(front[:needed])
                break

        if len(next_entries) < self.population_size and duplicates:
            needed = self.population_size - len(next_entries)
            duplicates.sort(key=lambda e: e.f1_loss)
            next_entries.extend(duplicates[:needed])

        return next_entries

    def step(self) -> bool:
        """Executa 1 geração do NSGA-II + jDE Multiforma respeitando estritamente `self.max_fes`."""
        if self.fes >= self.max_fes or not self.entries:
            return False

        self.generation += 1
        prev_best_loss = (
            self.best_individual.fitness
            if self.best_individual.fitness is not None
            else float("inf")
        )
        strength = self.current_strength

        sorted_by_f2 = sorted(self.entries, key=lambda e: e.f2_complexity)
        pos_map = {id(entry): idx for idx, entry in enumerate(sorted_by_f2)}

        offspring: list[ParetoEntry] = []
        reg_limit = max(0, self.population_size - (1 if self.archive else 0))

        for _ in range(reg_limit):
            if self.fes >= self.max_fes:
                break
            offspring.append(self._produce_offspring(sorted_by_f2, pos_map, strength))

        # Dedica a última vaga da geração ao refinamento direto do topo da fronteira (sem desperdiçar FES!)
        if self.archive and self.fes < self.max_fes:
            top_parent = self.archive[-1]
            top_clone = top_parent.individual.clone()
            act = [i for i, g in enumerate(top_clone.genes) if g.active]
            inact = [i for i, g in enumerate(top_clone.genes) if not g.active]
            if inact and random.random() < 0.30:
                slot = inact[0]
                top_clone.genes[slot] = (
                    self._create_error_guided_gene_for(top_clone, strength)
                    if self.use_error_guidance
                    else create_random_gene(
                        self.evaluator.width,
                        self.evaluator.height,
                        shape_types=self.shape_types,
                    )
                )
            elif act:
                slot = random.choice(act)
                top_clone.genes[slot].mutate(
                    strength=strength, medium_rate=self.medium_rate
                )
                top_clone.genes[slot].active = True
            vec_top = self.codec.encode_individual(top_clone, randomize_latent=False)
            offspring.append(
                self._evaluate_entry(
                    top_clone,
                    vec=vec_top,
                    f_scale=top_parent.f_scale,
                    cr_rate=top_parent.cr_rate,
                )
            )

        if offspring:
            self.entries = self._select_next_population(self.entries + offspring)

        new_best_loss = (
            self.best_individual.fitness
            if self.best_individual.fitness is not None
            else float("inf")
        )
        if new_best_loss < prev_best_loss - 1e-12:
            self.stagnant_steps = 0
            return True

        self.stagnant_steps += 1
        return False
