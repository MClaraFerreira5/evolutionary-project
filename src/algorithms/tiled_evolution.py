from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Callable, Literal, Sequence
import numpy as np
from PIL import Image, ImageDraw

from src.algorithms.base import EvolutionaryAlgorithm
from src.algorithms.differential_evo import DifferentialEvolution
from src.algorithms.genetic_algo import GeneticAlgorithm
from src.algorithms.hill_climber import AdaptiveHillClimber
from src.algorithms.multiobjective import MultiObjectiveEvolution
from src.dna.gene import Circle, Gene, Line, Rectangle, Triangle, _clamp_int
from src.dna.individual import Individual
from src.engine.fitness import FitnessEvaluator

if TYPE_CHECKING:
    from src.utils.config import ProjectConfig

TilingMode = Literal[
    "off",
    "overlap_and_global",
    "overlap_only",
    "initial_then_global",
    "naive",
]

VALID_TILING_MODES: tuple[str, ...] = (
    "off",
    "overlap_and_global",
    "overlap_only",
    "initial_then_global",
    "naive",
)

TileAlgoFactory = Callable[
    [
        FitnessEvaluator,
        int,
        int,
        bool,
        bool,
        Callable[[Individual | None], None] | None,
    ],
    EvolutionaryAlgorithm,
]


def shift_gene_to_global(
    gene: Gene,
    x0: int,
    y0: int,
    global_w: int,
    global_h: int,
) -> Gene:
    """Translada uma primitiva geométrica das coordenadas locais do tile `[0, w_t] x [0, h_t]`
    para as coordenadas globais do canvas `[0, global_w] x [0, global_h]`.
    """
    if isinstance(gene, Triangle):
        verts = [
            (_clamp_int(vx + x0, 0, global_w), _clamp_int(vy + y0, 0, global_h))
            for vx, vy in gene.vertices
        ]
        return Triangle(
            global_w,
            global_h,
            vertices=verts,
            color=gene.color,
            active=gene.active,
        )

    if isinstance(gene, Circle):
        return Circle(
            global_w,
            global_h,
            cx=_clamp_int(gene.cx + x0, 0, global_w),
            cy=_clamp_int(gene.cy + y0, 0, global_h),
            rx=gene.rx,
            ry=gene.ry,
            color=gene.color,
            active=gene.active,
        )

    if isinstance(gene, Rectangle):
        return Rectangle(
            global_w,
            global_h,
            cx=_clamp_int(gene.cx + x0, 0, global_w),
            cy=_clamp_int(gene.cy + y0, 0, global_h),
            half_w=gene.half_w,
            half_h=gene.half_h,
            angle=gene.angle,
            color=gene.color,
            active=gene.active,
        )

    if isinstance(gene, Line):
        return Line(
            global_w,
            global_h,
            thickness=gene.thickness,
            p1=(
                _clamp_int(gene.p1[0] + x0, 0, global_w),
                _clamp_int(gene.p1[1] + y0, 0, global_h),
            ),
            p2=(
                _clamp_int(gene.p2[0] + x0, 0, global_w),
                _clamp_int(gene.p2[1] + y0, 0, global_h),
            ),
            color=gene.color,
            active=gene.active,
        )

    raise TypeError(f"Primitiva desconhecida para translação global: {type(gene)!r}")


@dataclass
class TileContext:
    """Sub-região espacial (Tile) com avaliador local e instância evolucionária própria."""

    tile_id: int
    row: int
    col: int
    x0: int
    y0: int
    x1: int
    y1: int
    num_genes: int
    evaluator: FitnessEvaluator
    algo: EvolutionaryAlgorithm


class TiledEvolution(EvolutionaryAlgorithm):
    """Motor de Tiling Espacial (Zamuda & Brest) contabilizado estritamente por FES.

    Divide o orçamento `max_fes` entre a Fase 1 (evolução nos blocos locais em baixa
    dimensionalidade, consumindo `phase1_fes`) e a Fase 2 (refinamento global no canvas
    completo nos `max_fes - phase1_fes` restantes).
    """

    def __init__(
        self,
        evaluator: FitnessEvaluator,
        algo_factory: TileAlgoFactory,
        tiling_mode: TilingMode = "overlap_and_global",
        grid_size: int = 2,
        overlap: float = 0.20,
        global_refine_ratio: float = 0.30,
        backdrop_refresh_interval: int = 15,
        num_genes: int = 150,
        shape_types: Sequence[str] = ("triangle", "circle", "rectangle"),
        max_fes: int | None = None,
        max_generations: int = 100000,
        initial_strength: float = 1.0,
        min_strength: float = 0.10,
        eval_observer: Callable[[Individual | None], None] | None = None,
    ) -> None:
        if tiling_mode not in VALID_TILING_MODES or tiling_mode == "off":
            raise ValueError(
                f"Modo de tiling inválido para TiledEvolution: '{tiling_mode}'."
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

        self.algo_factory = algo_factory
        self.tiling_mode: TilingMode = tiling_mode
        self.backdrop_refresh_interval = max(1, int(backdrop_refresh_interval))

        max_valid_grid = max(1, int(math.isqrt(max(1, self.num_genes // 2))))
        self.grid_size = max(1, min(int(grid_size), max_valid_grid))

        if tiling_mode == "overlap_and_global":
            self.eff_overlap = min(0.45, float(overlap)) if overlap > 0.0 else 0.20
            self.eff_global_ratio = (
                min(0.90, float(global_refine_ratio))
                if global_refine_ratio > 0.0
                else 0.30
            )
        elif tiling_mode == "overlap_only":
            self.eff_overlap = min(0.45, float(overlap)) if overlap > 0.0 else 0.20
            self.eff_global_ratio = 0.0
        elif tiling_mode == "initial_then_global":
            self.eff_overlap = 0.0
            self.eff_global_ratio = (
                min(0.90, float(global_refine_ratio))
                if global_refine_ratio > 0.0
                else 0.30
            )
        else:  # "naive"
            self.eff_overlap = 0.0
            self.eff_global_ratio = 0.0

        if self.eff_global_ratio > 0.0 and self.max_fes >= 8:
            self.phase1_fes = max(
                1,
                min(
                    self.max_fes - 1,
                    int(round(self.max_fes * (1.0 - self.eff_global_ratio))),
                ),
            )
        else:
            self.phase1_fes = self.max_fes

        self._in_global_phase: bool = False
        self._global_algo: EvolutionaryAlgorithm | None = None
        self._tiles_dirty_for_backdrop: bool = False
        self._tiles_ready: bool = False
        self._tile_cursor: int = 0

        self.tiles: list[TileContext] = self._build_tiles()
        self._tiles_ready = True
        if self.eff_overlap > 0.0 and len(self.tiles) > 1:
            self._refresh_contextual_backdrops()

        self.best_individual = self._stitch_best_individual()
        self.best_individual.evaluate(self.evaluator, force=True)

    def _on_tile_eval(self, _cand: Individual | None) -> None:
        """Recebe cada avaliação individual de qualquer tile da Fase 1."""
        self.fes += 1
        if self._eval_observer is not None:
            self._eval_observer(None)
        if self._tiles_ready:
            self._check_pending_checkpoints()

    def _on_global_eval(self, cand: Individual | None) -> None:
        """Recebe cada avaliação individual da Fase 2 global."""
        self._notify_evaluation(cand)

    def _prepare_before_checkpoint(self) -> None:
        """Garante que `self.best_individual` reflita o mosaico costurado mais recente na Fase 1."""
        if not self._in_global_phase and self._tiles_ready:
            stitched = self._stitch_best_individual()
            loss = stitched.evaluate(self.evaluator)
            cur_loss = (
                self.best_individual.fitness
                if (self.best_individual.genes and self.best_individual.fitness is not None)
                else float("inf")
            )
            if loss <= cur_loss:
                self.best_individual = stitched

    @property
    def in_global_phase(self) -> bool:
        return self._in_global_phase

    @property
    def phase_label(self) -> str:
        if self._in_global_phase:
            return "Fase 2: Refinamento Global"
        return f"Fase 1: Tiling {self.grid_size}x{self.grid_size}"

    @property
    def uses_de(self) -> bool:
        if self._global_algo is not None:
            return isinstance(self._global_algo, DifferentialEvolution)
        return bool(self.tiles) and isinstance(
            self.tiles[0].algo, DifferentialEvolution
        )

    @property
    def mean_f(self) -> float:
        if isinstance(self._global_algo, DifferentialEvolution):
            return self._global_algo.mean_f
        de_tiles = [
            t.algo for t in self.tiles if isinstance(t.algo, DifferentialEvolution)
        ]
        if de_tiles:
            return sum(d.mean_f for d in de_tiles) / len(de_tiles)
        return self.current_strength

    @property
    def mean_cr(self) -> float:
        if isinstance(self._global_algo, DifferentialEvolution):
            return self._global_algo.mean_cr
        de_tiles = [
            t.algo for t in self.tiles if isinstance(t.algo, DifferentialEvolution)
        ]
        if de_tiles:
            return sum(d.mean_cr for d in de_tiles) / len(de_tiles)
        return 0.0

    @property
    def current_strength(self) -> float:
        if self._global_algo is not None:
            return self._global_algo.current_strength
        if self.tiles:
            return sum(t.algo.current_strength for t in self.tiles) / len(self.tiles)
        return super().current_strength

    def _allocate_gene_counts(
        self,
        core_boxes: list[tuple[int, int, int, int]],
    ) -> list[int]:
        m = len(core_boxes)
        if m == 1:
            return [self.num_genes]

        bg = np.array(self.evaluator.mean_bg_color, dtype=np.float32).reshape(1, 1, 3)
        base_err = np.mean(np.abs(self.evaluator.target_rgb - bg), axis=2)
        importance = (base_err + 16.0) * self.evaluator.weight_map

        scores: list[float] = []
        for x0c, y0c, x1c, y1c in core_boxes:
            patch = importance[y0c:y1c, x0c:x1c]
            scores.append(max(1e-3, float(np.sum(patch))))

        floor_per_tile = max(1, self.num_genes // (2 * m))
        counts = [floor_per_tile] * m
        remaining = self.num_genes - sum(counts)
        if remaining <= 0:
            counts = [self.num_genes // m] * m
            for idx in range(self.num_genes % m):
                counts[idx] += 1
            return counts

        total_score = sum(scores)
        exact_shares = [remaining * (s / total_score) for s in scores]
        floors = [int(math.floor(val)) for val in exact_shares]
        for idx in range(m):
            counts[idx] += floors[idx]

        leftover = self.num_genes - sum(counts)
        remainders = sorted(
            range(m),
            key=lambda idx: exact_shares[idx] - floors[idx],
            reverse=True,
        )
        for idx in remainders[:leftover]:
            counts[idx] += 1

        return counts

    def _build_tiles(self) -> list[TileContext]:
        w, h = self.evaluator.width, self.evaluator.height
        g = self.grid_size
        num_tiles = g * g
        per_tile_fes = max(4, self.phase1_fes // max(1, num_tiles))

        core_boxes: list[tuple[int, int, int, int]] = []
        expanded_boxes: list[tuple[int, int, int, int]] = []
        coords: list[tuple[int, int]] = []

        for r in range(g):
            y0c = int(round(r * h / g))
            y1c = int(round((r + 1) * h / g))
            hc = max(1, y1c - y0c)
            dy = int(round(self.eff_overlap * hc))

            for c in range(g):
                x0c = int(round(c * w / g))
                x1c = int(round((c + 1) * w / g))
                wc = max(1, x1c - x0c)
                dx = int(round(self.eff_overlap * wc))

                x0 = max(0, x0c - dx)
                x1 = min(w, x1c + dx)
                y0 = max(0, y0c - dy)
                y1 = min(h, y1c + dy)

                core_boxes.append((x0c, y0c, x1c, y1c))
                expanded_boxes.append((x0, y0, x1, y1))
                coords.append((r, c))

        gene_counts = self._allocate_gene_counts(core_boxes)
        tiles: list[TileContext] = []

        for t_id, ((r, c), (x0, y0, x1, y1), g_count) in enumerate(
            zip(coords, expanded_boxes, gene_counts)
        ):
            sub_target = self.evaluator.target_rgb[y0:y1, x0:x1].copy()
            sub_weights = self.evaluator.weight_map[y0:y1, x0:x1].copy()
            w_mean = float(np.mean(sub_weights))
            if w_mean > 1e-6:
                sub_weights /= w_mean

            internal_edges = (x0 > 0, x1 < w, y0 > 0, y1 < h)

            sub_eval = FitnessEvaluator(
                sub_target,
                mode=self.evaluator.mode,
                edge_weight=self.evaluator.edge_weight,
                parsimony_weight=self.evaluator.parsimony_weight,
                bg_color=self.evaluator.mean_bg_color,
                weight_map_override=sub_weights,
                internal_edges=internal_edges,
            )
            rem_init = max(1, self.max_fes - self.fes)
            sub_algo = self.algo_factory(
                sub_eval,
                g_count,
                min(per_tile_fes, rem_init),
                False,
                False,
                self._on_tile_eval,
            )

            tiles.append(
                TileContext(
                    tile_id=t_id,
                    row=r,
                    col=c,
                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,
                    num_genes=g_count,
                    evaluator=sub_eval,
                    algo=sub_algo,
                )
            )

        return tiles

    def _refresh_contextual_backdrops(self) -> None:
        w, h = self.evaluator.width, self.evaluator.height
        cum_canvas = Image.new("RGB", (w, h), self.evaluator.mean_bg_color)
        draw = ImageDraw.Draw(cum_canvas, "RGBA")

        for idx, tile in enumerate(self.tiles):
            if idx > 0 and tile.algo.best_individual.genes:
                tile.evaluator.base_canvas = cum_canvas.crop(
                    (tile.x0, tile.y0, tile.x1, tile.y1)
                )
                tile.algo.best_individual.evaluate(tile.evaluator, force=True)

                if isinstance(tile.algo, AdaptiveHillClimber):
                    tile.algo._refresh_best_cache()
                elif isinstance(tile.algo, DifferentialEvolution) and tile.algo.population:
                    for ind in tile.algo.population:
                        ind.evaluate(tile.evaluator, force=True)
                    tile.algo.best_idx = min(
                        range(len(tile.algo.population)),
                        key=lambda k: tile.algo.population[k].fitness
                        if tile.algo.population[k].fitness is not None
                        else float("inf"),
                    )
                    tile.algo.best_individual = tile.algo.population[
                        tile.algo.best_idx
                    ].clone()
                elif isinstance(tile.algo, GeneticAlgorithm) and tile.algo.population:
                    for ind in tile.algo.population:
                        ind.evaluate(tile.evaluator, force=True)
                    tile.algo.population.sort(
                        key=lambda ind: ind.fitness
                        if ind.fitness is not None
                        else float("inf")
                    )
                    tile.algo.best_individual = tile.algo.population[0].clone()

            for gene in tile.algo.best_individual.genes:
                shift_gene_to_global(gene, tile.x0, tile.y0, w, h).draw(draw)

        self._tiles_dirty_for_backdrop = False

    def _stitch_best_individual(self) -> Individual:
        w, h = self.evaluator.width, self.evaluator.height
        global_genes: list[Gene] = []
        for tile in self.tiles:
            if tile.algo.best_individual.genes:
                for gene in tile.algo.best_individual.genes:
                    global_genes.append(
                        shift_gene_to_global(gene, tile.x0, tile.y0, w, h)
                    )
            else:
                fallback = Individual.create_random(
                    tile.num_genes,
                    tile.evaluator.width,
                    tile.evaluator.height,
                    shape_types=self.shape_types,
                )
                for gene in fallback.genes:
                    global_genes.append(
                        shift_gene_to_global(gene, tile.x0, tile.y0, w, h)
                    )
        return Individual(global_genes)

    def _stitch_population_member(self, rank_idx: int) -> Individual:
        w, h = self.evaluator.width, self.evaluator.height
        stitched_genes: list[Gene] = []
        for tile in self.tiles:
            if hasattr(tile.algo, "population") and tile.algo.population:
                sorted_pop = sorted(
                    tile.algo.population,
                    key=lambda ind: ind.fitness
                    if ind.fitness is not None
                    else float("inf"),
                )
                chosen = sorted_pop[min(rank_idx, len(sorted_pop) - 1)]
            else:
                chosen = tile.algo.best_individual

            for gene in chosen.genes:
                stitched_genes.append(
                    shift_gene_to_global(gene, tile.x0, tile.y0, w, h)
                )
        return Individual(stitched_genes)

    def _transition_to_global_phase(self) -> None:
        """Costura o estado evoluído nos blocos locais para a Fase 2 global sem desperdiçar FES."""
        self._prepare_before_checkpoint()
        self._in_global_phase = True
        rem_fes = max(1, self.max_fes - self.fes)

        global_algo = self.algo_factory(
            self.evaluator,
            self.num_genes,
            rem_fes,
            True,
            True,  # skip_init_eval=True -> zero FES gastos com população aleatória descartável
            None,
        )
        global_algo.generation = self.generation
        global_algo._eval_observer = self._on_global_eval

        champion = self.best_individual.clone()
        champion.evaluate(self.evaluator, force=True)

        if isinstance(global_algo, AdaptiveHillClimber):
            global_algo.progressive_unlock = False
            global_algo.best_individual = champion
            global_algo._refresh_best_cache()

        elif isinstance(global_algo, DifferentialEvolution):
            target_np = max(4, min(global_algo.population_size, max(4, rem_fes)))
            global_algo.population_size = target_np
            new_vectors: list[np.ndarray] = []
            new_pop: list[Individual] = []
            new_f: list[float] = []
            new_cr: list[float] = []

            de_tiles = [
                t.algo for t in self.tiles if isinstance(t.algo, DifferentialEvolution)
            ]

            for k in range(target_np):
                if k > 0 and self.fes >= self.max_fes:
                    # Completa sem gastar FES extra clonando o campeão já avaliado
                    vec_c = global_algo.codec.encode_individual(
                        champion, randomize_latent=False
                    )
                    new_vectors.append(vec_c)
                    new_pop.append(champion.clone())
                    new_f.append(global_algo.f_init)
                    new_cr.append(global_algo.cr_init)
                    continue

                if k == 0:
                    vec = global_algo.codec.encode_individual(
                        champion, randomize_latent=True
                    )
                    dec = global_algo.codec.decode_individual(vec)
                    dec.evaluate(self.evaluator)
                    global_algo._notify_evaluation(dec)
                else:
                    cand = self._stitch_population_member(k)
                    if k >= target_np // 2:
                        cand.mutate(
                            mutation_rate=0.08,
                            strength=0.18,
                            medium_rate=0.10,
                            reorder_rate=0.02,
                        )
                    vec = global_algo.codec.encode_individual(
                        cand, randomize_latent=True
                    )
                    dec = global_algo.codec.decode_individual(vec)
                    dec.evaluate(self.evaluator)
                    global_algo._notify_evaluation(dec)

                new_vectors.append(vec)
                new_pop.append(dec)

                if de_tiles:
                    avg_f = sum(
                        d.f_values[min(k, len(d.f_values) - 1)] for d in de_tiles
                    ) / len(de_tiles)
                    avg_cr = sum(
                        d.cr_values[min(k, len(d.cr_values) - 1)] for d in de_tiles
                    ) / len(de_tiles)
                    new_f.append(avg_f)
                    new_cr.append(avg_cr)
                else:
                    new_f.append(global_algo.f_init)
                    new_cr.append(global_algo.cr_init)

            global_algo.vectors = new_vectors
            global_algo.population = new_pop
            global_algo.f_values = new_f
            global_algo.cr_values = new_cr
            global_algo.best_idx = min(
                range(len(new_pop)),
                key=lambda idx: new_pop[idx].fitness
                if new_pop[idx].fitness is not None
                else float("inf"),
            )
            best_dec = new_pop[global_algo.best_idx]
            if (best_dec.fitness or float("inf")) <= (champion.fitness or float("inf")):
                global_algo.best_individual = best_dec.clone()
            else:
                global_algo.best_individual = champion

        elif isinstance(global_algo, GeneticAlgorithm):
            np_size = global_algo.population_size
            seeded_pop: list[Individual] = [champion.clone()]
            for k in range(1, np_size):
                if self.fes >= self.max_fes:
                    seeded_pop.append(champion.clone())
                    continue
                member = self._stitch_population_member(k)
                global_algo._init_strategy_genes(member)
                if k >= np_size // 2:
                    member.mutate(
                        mutation_rate=0.06,
                        strength=0.18,
                        medium_rate=0.10,
                        reorder_rate=0.02,
                    )
                member.evaluate(self.evaluator)
                global_algo._notify_evaluation(member)
                seeded_pop.append(member)

            seeded_pop.sort(
                key=lambda ind: ind.fitness if ind.fitness is not None else float("inf")
            )
            global_algo.population = seeded_pop
            global_algo.best_individual = seeded_pop[0].clone()

        elif isinstance(global_algo, MultiObjectiveEvolution):
            global_algo.max_fes = max(2, self.max_fes - self.fes)
            global_algo._initialize_stratified_population(seed_individual=champion)

        else:
            global_algo.best_individual = champion

        self._global_algo = global_algo

    def step(self) -> bool:
        """Executa 1 passo evolucionário respeitando estritamente `self.max_fes`."""
        if self.fes >= self.max_fes:
            return False

        # Reavalia limite da Fase 1 caso max_fes tenha sido expandido (ex: botão Continuar na GUI)
        if not self._in_global_phase and self.eff_global_ratio <= 0.0:
            self.phase1_fes = self.max_fes

        if (
            not self._in_global_phase
            and self.eff_global_ratio > 0.0
            and self.fes >= self.phase1_fes
        ):
            self._transition_to_global_phase()
            if self.fes >= self.max_fes:
                return False

        self.generation += 1

        # Fase 2: Refinamento Global no canvas completo
        if self._in_global_phase and self._global_algo is not None:
            rem = self.max_fes - self.fes
            if rem <= 0:
                return False
            prev_loss = (
                self.best_individual.fitness
                if self.best_individual.fitness is not None
                else float("inf")
            )
            self._global_algo.max_fes = self._global_algo.fes + rem
            self._global_algo.step()
            cand_best = self._global_algo.best_individual
            cand_loss = (
                cand_best.fitness if cand_best.fitness is not None else float("inf")
            )
            if cand_loss < prev_loss:
                self.best_individual = cand_best.clone()
                self.stagnant_steps = 0
                return True
            self.stagnant_steps += 1
            return False

        # Fase 1: Evolução round-robin nos blocos locais até atingir phase1_fes / max_fes
        phase1_cap = min(self.max_fes, self.phase1_fes)
        any_tile_improved = False
        n_tiles = len(self.tiles)

        for offset in range(n_tiles):
            rem = phase1_cap - self.fes
            if rem <= 0:
                break
            t_idx = (self._tile_cursor + offset) % n_tiles
            tile = self.tiles[t_idx]
            tile.algo.max_fes = tile.algo.fes + rem
            if tile.algo.step():
                any_tile_improved = True
                self._tiles_dirty_for_backdrop = True

        self._tile_cursor = (self._tile_cursor + 1) % max(1, n_tiles)

        if (
            self.eff_overlap > 0.0
            and len(self.tiles) > 1
            and self._tiles_dirty_for_backdrop
            and self.generation % self.backdrop_refresh_interval == 0
        ):
            self._refresh_contextual_backdrops()

        if any_tile_improved:
            stitched = self._stitch_best_individual()
            new_loss = stitched.evaluate(self.evaluator)
            cur_loss = (
                self.best_individual.fitness
                if self.best_individual.fitness is not None
                else float("inf")
            )
            if new_loss <= cur_loss:
                strictly_better = new_loss < cur_loss
                self.best_individual = stitched
                if strictly_better:
                    self.stagnant_steps = 0
                    return True

        self.stagnant_steps += 1
        return False


def unwrap_moea(
    algo: EvolutionaryAlgorithm | None,
) -> MultiObjectiveEvolution | None:
    """Retorna a instância `MultiObjectiveEvolution` ativa (direta ou na Fase 2 do Tiling)."""
    if isinstance(algo, MultiObjectiveEvolution):
        return algo
    if isinstance(algo, TiledEvolution) and isinstance(
        algo._global_algo, MultiObjectiveEvolution
    ):
        return algo._global_algo
    return None


def create_evolution_engine(
    cfg: ProjectConfig,
    evaluator: FitnessEvaluator,
) -> EvolutionaryAlgorithm:
    """Fábrica unificada que instancia qualquer combinação de algoritmo base
    (`berg_1plus1`, `adaptive_es`, `genetic_algo`, `jde`, `de`, `moea`) com ou sem Tiling,
    todos regidos pelo orçamento estrito `cfg.max_fes`.
    """
    budget_fes = max(1, int(cfg.max_fes))

    def _build_base(
        sub_eval: FitnessEvaluator,
        sub_genes: int,
        sub_max_fes: int,
        is_global_refinement: bool,
        skip_init_eval: bool = False,
        eval_observer: Callable[[Individual | None], None] | None = None,
    ) -> EvolutionaryAlgorithm:
        init_str = (
            min(cfg.initial_strength, max(cfg.min_strength * 2.0, 0.45))
            if is_global_refinement
            else cfg.initial_strength
        )

        # Baseline (1+1) simples estilo Berg: AdaptiveHillClimber com todas as extensões desligadas e 100% formas ativas
        if cfg.algorithm == "berg_1plus1":
            return AdaptiveHillClimber(
                evaluator=sub_eval,
                num_genes=sub_genes,
                lambda_offspring=1,
                medium_rate=cfg.medium_rate,
                reorder_rate=cfg.reorder_rate,
                progressive_unlock=False,
                use_error_guidance=False,
                guided_respawn_rate=0.0,
                self_adaptive_mutation=False,
                constant_strength=True,
                allow_gene_toggle=False,
                shape_types=cfg.shape_types,
                max_fes=sub_max_fes,
                initial_strength=cfg.berg_strength,
                min_strength=cfg.berg_strength,
                skip_init_eval=skip_init_eval,
                eval_observer=eval_observer,
            )

        if cfg.algorithm == "moea":
            if (
                not is_global_refinement
                and cfg.tiling_mode.lower() != "off"
                and cfg.tile_grid > 1
            ):
                return DifferentialEvolution(
                    evaluator=sub_eval,
                    population_size=max(8, cfg.de_population_size // 2),
                    self_adaptive=True,
                    strategy="current-to-best/1",
                    crossover_scope="bin",
                    f_init=cfg.de_f_init,
                    cr_init=cfg.de_cr_init,
                    f_lower=cfg.de_f_lower,
                    f_upper=cfg.de_f_upper,
                    tau_f=cfg.de_tau_f,
                    tau_cr=cfg.de_tau_cr,
                    reorder_rate=cfg.reorder_rate,
                    num_genes=sub_genes,
                    shape_types=cfg.shape_types,
                    max_fes=sub_max_fes,
                    initial_strength=init_str,
                    min_strength=cfg.min_strength,
                    skip_init_eval=skip_init_eval,
                    eval_observer=eval_observer,
                )
            return MultiObjectiveEvolution(
                evaluator=sub_eval,
                population_size=cfg.mo_population_size,
                complexity_metric=cfg.mo_complexity_metric,  # type: ignore[arg-type]
                archive_limit=cfg.mo_archive_limit,
                use_zlib=cfg.mo_use_zlib,
                use_error_guidance=cfg.use_error_guidance,
                medium_rate=cfg.medium_rate,
                reorder_rate=cfg.reorder_rate,
                self_adaptive_mutation=cfg.self_adaptive_mutation,
                tau_mutation=cfg.tau_mutation,
                f_init=cfg.de_f_init,
                f_lower=cfg.de_f_lower,
                f_upper=cfg.de_f_upper,
                tau_f=cfg.de_tau_f,
                tau_cr=cfg.de_tau_cr,
                num_genes=sub_genes,
                shape_types=cfg.shape_types,
                max_fes=sub_max_fes,
                initial_strength=init_str,
                min_strength=cfg.min_strength,
                skip_init_eval=skip_init_eval,
                eval_observer=eval_observer,
            )

        if cfg.algorithm == "adaptive_es":
            eff_init_s = cfg.berg_strength if cfg.constant_strength else init_str
            eff_min_s = (
                cfg.berg_strength if cfg.constant_strength else cfg.min_strength
            )
            return AdaptiveHillClimber(
                evaluator=sub_eval,
                num_genes=sub_genes,
                lambda_offspring=cfg.lambda_offspring,
                medium_rate=cfg.medium_rate,
                reorder_rate=cfg.reorder_rate,
                progressive_unlock=(cfg.progressive_unlock and not is_global_refinement),
                use_error_guidance=cfg.use_error_guidance,
                guided_respawn_rate=(
                    cfg.guided_respawn_rate * 0.5
                    if is_global_refinement
                    else cfg.guided_respawn_rate
                ),
                self_adaptive_mutation=cfg.self_adaptive_mutation,
                tau_mutation=cfg.tau_mutation,
                constant_strength=cfg.constant_strength,
                allow_gene_toggle=cfg.allow_gene_toggle,
                shape_types=cfg.shape_types,
                max_fes=sub_max_fes,
                initial_strength=eff_init_s,
                min_strength=eff_min_s,
                skip_init_eval=skip_init_eval,
                eval_observer=eval_observer,
            )

        if cfg.algorithm in ("jde", "de"):
            use_self_adaptive = (
                False if cfg.algorithm == "de" else cfg.de_self_adaptive
            )
            return DifferentialEvolution(
                evaluator=sub_eval,
                population_size=cfg.de_population_size,
                self_adaptive=use_self_adaptive,
                strategy=cfg.de_strategy,  # type: ignore[arg-type]
                crossover_scope=cfg.de_crossover_scope,  # type: ignore[arg-type]
                f_init=cfg.de_f_init,
                cr_init=cfg.de_cr_init,
                f_lower=cfg.de_f_lower,
                f_upper=cfg.de_f_upper,
                tau_f=cfg.de_tau_f,
                tau_cr=cfg.de_tau_cr,
                reorder_rate=cfg.reorder_rate,
                num_genes=sub_genes,
                shape_types=cfg.shape_types,
                max_fes=sub_max_fes,
                initial_strength=init_str,
                min_strength=cfg.min_strength,
                skip_init_eval=skip_init_eval,
                eval_observer=eval_observer,
            )

        return GeneticAlgorithm(
            evaluator=sub_eval,
            population_size=cfg.population_size,
            elite_size=cfg.elite_size,
            crossover_rate=cfg.crossover_rate,
            crossover_type=cfg.crossover_type,  # type: ignore[arg-type]
            tournament_k=cfg.tournament_k,
            mutation_rate=cfg.mutation_rate,
            medium_rate=cfg.medium_rate,
            reorder_rate=cfg.reorder_rate,
            self_adaptive_mutation=cfg.self_adaptive_mutation,
            tau_mutation=cfg.tau_mutation,
            num_genes=sub_genes,
            shape_types=cfg.shape_types,
            max_fes=sub_max_fes,
            initial_strength=init_str,
            min_strength=cfg.min_strength,
            skip_init_eval=skip_init_eval,
            eval_observer=eval_observer,
        )

    t_mode = cfg.tiling_mode.lower()
    if t_mode == "off" or cfg.tile_grid <= 1 or cfg.algorithm == "berg_1plus1":
        return _build_base(evaluator, cfg.num_genes, budget_fes, False, False, None)

    eff_t_mode = t_mode
    eff_g_ratio = cfg.tile_global_ratio
    if cfg.algorithm == "moea":
        if eff_t_mode == "overlap_only":
            eff_t_mode = "overlap_and_global"
        elif eff_t_mode == "naive":
            eff_t_mode = "initial_then_global"
        eff_g_ratio = max(0.40, eff_g_ratio)

    return TiledEvolution(
        evaluator=evaluator,
        algo_factory=_build_base,
        tiling_mode=eff_t_mode,  # type: ignore[arg-type]
        grid_size=cfg.tile_grid,
        overlap=cfg.tile_overlap,
        global_refine_ratio=eff_g_ratio,
        num_genes=cfg.num_genes,
        shape_types=cfg.shape_types,
        max_fes=budget_fes,
        initial_strength=cfg.initial_strength,
        min_strength=cfg.min_strength,
    )
