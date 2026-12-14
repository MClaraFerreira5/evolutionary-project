from __future__ import annotations
import random
import math
from src.dna.gene import Circle, Gene, Line, Rectangle, Triangle
from src.dna.individual import Individual

def tournament_selection(population: list[Individual], k: int = 3) -> Individual:
    """Seleciona o melhor indivíduo dentre k competidores sorteados aleatoriamente."""
    if not population:
        raise ValueError("A população não pode estar vazia.")

    sample_size = min(k, len(population))
    competitors = random.sample(population, sample_size)

    winner = min(
        competitors,
        key=lambda ind: ind.fitness if ind.fitness is not None else float("inf"),
    )
    return winner

def _blx_float(v1: float, v2: float, alpha: float, low: float, high: float) -> float:
    """Aplica o Blend Crossover (BLX-alpha) em dois valores reais dentro de [low, high]."""
    c_min, c_max = (v1, v2) if v1 <= v2 else (v2, v1)
    diff = c_max - c_min
    sampled = random.uniform(c_min - alpha * diff, c_max + alpha * diff)
    return max(low, min(high, sampled))


def _blx_int(v1: int, v2: int, alpha: float, low: int, high: int) -> int:
    return int(round(_blx_float(float(v1), float(v2), alpha, float(low), float(high))))


def gene_center(gene: Gene) -> tuple[float, float]:
    """Retorna o ponto central (x, y) aproximado de qualquer primitiva geométrica."""
    if isinstance(gene, (Circle, Rectangle)):
        return float(gene.cx), float(gene.cy)
    if isinstance(gene, Triangle):
        xs = [v[0] for v in gene.vertices]
        ys = [v[1] for v in gene.vertices]
        return sum(xs) / 3.0, sum(ys) / 3.0
    if isinstance(gene, Line):
        return (gene.p1[0] + gene.p2[0]) / 2.0, (gene.p1[1] + gene.p2[1]) / 2.0
    return gene.width / 2.0, gene.height / 2.0


def _blend_two_genes(ga: Gene, gb: Gene, alpha: float) -> Gene:
    """Combina dois genes do MESMO tipo usando BLX-alpha em coordenadas e cores."""
    w, h = ga.width, ga.height
    color = (
        _blx_int(ga.color[0], gb.color[0], alpha, 0, 255),
        _blx_int(ga.color[1], gb.color[1], alpha, 0, 255),
        _blx_int(ga.color[2], gb.color[2], alpha, 0, 255),
        _blx_int(ga.color[3], gb.color[3], alpha, 15, 220),
    )
    active = ga.active if random.random() < 0.5 else gb.active

    if isinstance(ga, Triangle) and isinstance(gb, Triangle):
        verts = [
            (
                _blx_int(va[0], vb[0], alpha, 0, w),
                _blx_int(va[1], vb[1], alpha, 0, h),
            )
            for va, vb in zip(ga.vertices, gb.vertices)
        ]
        return Triangle(w, h, vertices=verts, color=color, active=active)

    if isinstance(ga, Circle) and isinstance(gb, Circle):
        return Circle(
            w,
            h,
            cx=_blx_int(ga.cx, gb.cx, alpha, 0, w),
            cy=_blx_int(ga.cy, gb.cy, alpha, 0, h),
            rx=_blx_int(ga.rx, gb.rx, alpha, 1, max(4, w // 2)),
            ry=_blx_int(ga.ry, gb.ry, alpha, 1, max(4, h // 2)),
            color=color,
            active=active,
        )

    if isinstance(ga, Rectangle) and isinstance(gb, Rectangle):
        return Rectangle(
            w,
            h,
            cx=_blx_int(ga.cx, gb.cx, alpha, 0, w),
            cy=_blx_int(ga.cy, gb.cy, alpha, 0, h),
            half_w=_blx_int(ga.half_w, gb.half_w, alpha, 1, max(4, w // 2)),
            half_h=_blx_int(ga.half_h, gb.half_h, alpha, 1, max(4, h // 2)),
            angle=_blx_float(ga.angle, gb.angle, alpha, 0.0, math.pi),
            color=color,
            active=active,
        )

    if isinstance(ga, Line) and isinstance(gb, Line):
        p1 = (
            _blx_int(ga.p1[0], gb.p1[0], alpha, 0, w),
            _blx_int(ga.p1[1], gb.p1[1], alpha, 0, h),
        )
        p2 = (
            _blx_int(ga.p2[0], gb.p2[0], alpha, 0, w),
            _blx_int(ga.p2[1], gb.p2[1], alpha, 0, h),
        )
        thickness = _blx_int(ga.thickness, gb.thickness, alpha, 1, 16)
        return Line(w, h, thickness=thickness, p1=p1, p2=p2, color=color, active=active)

    return ga.clone()


def _inherit_strategy_params(
    child1: Individual,
    child2: Individual,
    parent_a: Individual,
    parent_b: Individual,
) -> None:
    """Propaga/interpola parâmetros endógenos de mutação (estilo jDE) dos pais para os filhos."""
    w = random.random()
    child1.mut_rate = w * parent_a.mut_rate + (1.0 - w) * parent_b.mut_rate
    child2.mut_rate = (1.0 - w) * parent_a.mut_rate + w * parent_b.mut_rate

    child1.mut_strength = w * parent_a.mut_strength + (1.0 - w) * parent_b.mut_strength
    child2.mut_strength = (1.0 - w) * parent_a.mut_strength + w * parent_b.mut_strength

    child1.med_rate = parent_a.med_rate if random.random() < 0.5 else parent_b.med_rate
    child2.med_rate = parent_b.med_rate if random.random() < 0.5 else parent_a.med_rate

    child1.reorder_prob = (
        parent_a.reorder_prob if random.random() < 0.5 else parent_b.reorder_prob
    )
    child2.reorder_prob = (
        parent_b.reorder_prob if random.random() < 0.5 else parent_a.reorder_prob
    )


def blend_crossover(
    parent_a: Individual,
    parent_b: Individual,
    alpha: float = 0.2,
    max_dist_ratio: float = 0.25,
) -> tuple[Individual, Individual]:
    """Crossover em espaço real (BLX-alpha) para genes compatíveis e próximos."""
    child1_genes: list[Gene] = []
    child2_genes: list[Gene] = []

    for ga, gb in zip(parent_a.genes, parent_b.genes):
        diagonal = math.hypot(ga.width, ga.height)
        cxa, cya = gene_center(ga)
        cxb, cyb = gene_center(gb)
        dist = math.hypot(cxa - cxb, cya - cyb)

        if type(ga) is type(gb) and dist <= max_dist_ratio * diagonal:
            child1_genes.append(_blend_two_genes(ga, gb, alpha))
            child2_genes.append(_blend_two_genes(ga, gb, alpha))
        else:
            if random.random() < 0.5:
                child1_genes.append(ga.clone())
                child2_genes.append(gb.clone())
            else:
                child1_genes.append(gb.clone())
                child2_genes.append(ga.clone())

    c1, c2 = Individual(child1_genes), Individual(child2_genes)
    _inherit_strategy_params(c1, c2, parent_a, parent_b)
    return c1, c2

def _normalize_gene_count(
    genes: list[Gene],
    target_len: int,
    fallback_pool: list[Gene],
) -> list[Gene]:
    """Garante que o filho mantenha exatamente `target_len` genes preservando a ordem das camadas."""
    if len(genes) == target_len:
        return genes
    if len(genes) > target_len:
        kept_indices = sorted(random.sample(range(len(genes)), target_len))
        return [genes[i] for i in kept_indices]

    # Se faltarem genes, completa clonando do pool de reserva
    needed = target_len - len(genes)
    extras = [random.choice(fallback_pool).clone() for _ in range(needed)]
    return genes + extras


def spatial_crossover(
    parent_a: Individual,
    parent_b: Individual,
) -> tuple[Individual, Individual]:
    """Crossover espacial 2D: divide o canvas por uma reta vertical ou horizontal."""
    if not parent_a.genes or not parent_b.genes:
        return parent_a.clone(), parent_b.clone()

    target_len = len(parent_a.genes)
    w, h = parent_a.genes[0].width, parent_a.genes[0].height

    vertical_cut = random.random() < 0.5
    cut_pos = (
        random.uniform(0.2 * w, 0.8 * w)
        if vertical_cut
        else random.uniform(0.2 * h, 0.8 * h)
    )

    def is_first_half(gene: Gene) -> bool:
        cx, cy = gene_center(gene)
        return (cx <= cut_pos) if vertical_cut else (cy <= cut_pos)

    a_first = [g.clone() for g in parent_a.genes if is_first_half(g)]
    a_second = [g.clone() for g in parent_a.genes if not is_first_half(g)]
    b_first = [g.clone() for g in parent_b.genes if is_first_half(g)]
    b_second = [g.clone() for g in parent_b.genes if not is_first_half(g)]

    pool = parent_a.genes + parent_b.genes
    child1_genes = _normalize_gene_count(a_first + b_second, target_len, pool)
    child2_genes = _normalize_gene_count(b_first + a_second, target_len, pool)

    c1, c2 = Individual(child1_genes), Individual(child2_genes)
    _inherit_strategy_params(c1, c2, parent_a, parent_b)
    return c1, c2


CROSSOVER_REGISTRY = {
    "blend": blend_crossover,
    "spatial": spatial_crossover,
}
