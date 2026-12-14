from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from src.algorithms.differential_evo import DifferentialEvolution
from src.algorithms.genetic_algo import GeneticAlgorithm
from src.algorithms.hill_climber import AdaptiveHillClimber
from src.algorithms.multiobjective import VALID_COMPLEXITY_METRICS
from src.algorithms.tiled_evolution import (
    VALID_TILING_MODES,
    TiledEvolution,
    create_evolution_engine,
    unwrap_moea,
)
from src.engine.compression import serialize_individual
from src.engine.fitness import FitnessEvaluator
from src.engine.renderer import render_upscaled, save_comparison_panel
from src.utils.config import (
    ProjectConfig,
    create_demo_target_image,
    load_and_prepare_image,
)
from src.utils.pareto_plots import export_pareto_suite
from src.utils.visualizer import (
    launch_gui,
    save_convergence_plot,
    save_metrics_report,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Projeto de Algoritmos Evolucionários — Reconstrução Geométrica de Imagens"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Caminho para o arquivo YAML de configuração.",
    )
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Executa direto no terminal (sem interface gráfica), ideal para experimentos em lote.",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Caminho da imagem-alvo (modo --cli). Se omitido, usa a imagem demo.",
    )
    parser.add_argument(
        "--algo",
        choices=["adaptive_es", "genetic_algo", "jde", "de", "moea"],
        default=None,
        help="Sobrescreve o algoritmo (adaptive_es, genetic_algo, jde, de ou moea multiobjetivo).",
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=None,
        help="Sobrescreve o número de gerações.",
    )
    parser.add_argument(
        "--genes",
        type=int,
        default=None,
        help="Sobrescreve o número de primitivas geométricas.",
    )
    parser.add_argument(
        "--fitness",
        choices=list(FitnessEvaluator.VALID_MODES),
        default=None,
        help="Sobrescreve a função fitness guia (perceptual_edge, ssim_lab, ssim, lab, redmean, mse, l1).",
    )
    parser.add_argument(
        "--crossover",
        choices=["blend", "spatial"],
        default=None,
        help="Tipo de crossover para o Algoritmo Genético.",
    )
    parser.add_argument(
        "--de-strategy",
        choices=["rand/1", "current-to-best/1", "best/1"],
        default=None,
        help="Estratégia de mutação diferencial para jDE / DE.",
    )
    parser.add_argument(
        "--de-crossover",
        choices=["bin", "gene"],
        default=None,
        help="Escopo do crossover binomial para jDE / DE ('bin' escalar ou 'gene' por forma).",
    )
    parser.add_argument(
        "--de-f",
        type=float,
        default=None,
        help="Fator de escala diferencial inicial/fixo F para jDE / DE.",
    )
    parser.add_argument(
        "--de-cr",
        type=float,
        default=None,
        help="Taxa de crossover binomial inicial/fixa CR para jDE / DE.",
    )
    parser.add_argument(
        "--tiling",
        choices=list(VALID_TILING_MODES),
        default=None,
        help=(
            "Modo de Tiling Espacial (Zamuda): 'off', 'overlap_and_global', "
            "'overlap_only', 'initial_then_global' ou 'naive'."
        ),
    )
    parser.add_argument(
        "--tile-grid",
        type=int,
        default=None,
        help="Tamanho G da grade G x G de tiles (ex: 2 para 2x2, 3 para 3x3).",
    )
    parser.add_argument(
        "--tile-overlap",
        type=float,
        default=None,
        help="Margem de sobreposição nas bordas internas dos tiles (ex: 0.20 = 20%%).",
    )
    parser.add_argument(
        "--tile-global-ratio",
        type=float,
        default=None,
        help="Fração final das gerações dedicada ao refinamento global (ex: 0.30 = 30%%).",
    )
    parser.add_argument(
        "--mo-metric",
        choices=list(VALID_COMPLEXITY_METRICS),
        default=None,
        help="2º objetivo do modo multiobjetivo ('bytes' do vetor .evg ou 'shapes' ativas).",
    )
    parser.add_argument(
        "--adaptive-mut",
        choices=["true", "false"],
        default=None,
        help="Ativa/desativa a auto-adaptação de taxas de mutação estilo jDE ('true' ou 'false').",
    )
    return parser.parse_args()


def run_cli(cfg: ProjectConfig, image_path: str | None) -> None:
    if image_path is not None:
        target_pil = load_and_prepare_image(image_path, max_dimension=cfg.max_dimension)
        print(f"[EvoArt] Imagem carregada: {image_path} -> {target_pil.size}")
    else:
        target_pil = create_demo_target_image(cfg.max_dimension)
        print(f"[EvoArt] Usando imagem artística de demonstração ({target_pil.size}).")

    evaluator = FitnessEvaluator(
        target_pil,
        mode=cfg.fitness_mode,  # type: ignore[arg-type]
        edge_weight=cfg.edge_weight,
        parsimony_weight=cfg.parsimony_weight,
    )

    algo = create_evolution_engine(cfg, evaluator)

    log_every = max(1, cfg.generations // 20)
    tile_banner = (
        f" | Tiling: '{cfg.tiling_mode}' ({cfg.tile_grid}x{cfg.tile_grid})"
        if cfg.tiling_mode != "off" and cfg.tile_grid > 1
        else ""
    )
    print(
        f"[EvoArt] Iniciando '{cfg.algorithm}'{tile_banner} | Fitness: '{cfg.fitness_mode}' | "
        f"Formas: {cfg.num_genes} ({', '.join(cfg.shape_types)}) | Gerações: {cfg.generations}"
    )

    def _progress_hook(engine, _improved: bool) -> bool:
        if engine.generation % log_every == 0 or engine.generation == cfg.generations:
            last = engine.history[-1]
            flag = " [META BATIDA!]" if last.relative_fitness >= cfg.paper_baseline_pct else ""
            de_info = ""
            if isinstance(engine, DifferentialEvolution) or (
                isinstance(engine, TiledEvolution) and engine.uses_de
            ):
                de_info = f" | F={engine.mean_f:.2f} CR={engine.mean_cr:.2f}"
            elif isinstance(engine, GeneticAlgorithm) and engine.self_adaptive_mutation:
                de_info = (
                    f" | pm={engine.mean_mutation_rate:.3f} "
                    f"σ={engine.current_strength:.2f}"
                )
            elif isinstance(engine, AdaptiveHillClimber) and engine.self_adaptive_mutation:
                de_info = (
                    f" | σ={engine.current_strength:.2f} "
                    f"pmed={engine.active_medium_rate:.2f}"
                )
            phase_info = (
                f" | {engine.phase_label}"
                if isinstance(engine, TiledEvolution)
                else ""
            )
            active_moea = unwrap_moea(engine)
            mo_info = (
                f" | {active_moea.pareto_summary_text}"
                if active_moea is not None
                else ""
            )
            print(
                f"  Ger {last.generation:6d}/{cfg.generations} | "
                f"Sim: {last.relative_fitness:6.2f}% | "
                f"PSNR: {last.psnr_db:5.2f} dB | "
                f"SSIM: {last.ssim:6.4f}{de_info}{phase_info}{mo_info} | "
                f"Tempo: {last.elapsed_sec:5.1f}s{flag}"
            )
        return True

    algo.run(generations=cfg.generations, log_interval=log_every, on_step=_progress_hook)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path("data/output") / f"cli_{cfg.algorithm}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    evg_blob = serialize_individual(
        algo.best_individual,
        evaluator.width,
        evaluator.height,
        bg_color=evaluator.mean_bg_color,
        use_zlib=cfg.mo_use_zlib,
    )
    (out_dir / "reconstrucao_vetorial.evg").write_bytes(evg_blob)

    hd_img = render_upscaled(
        algo.best_individual,
        evaluator.width,
        evaluator.height,
        scale=3,
        bg_color=evaluator.mean_bg_color,
    )
    hd_img.save(out_dir / "reconstrucao_hd.png")
    save_comparison_panel(target_pil, hd_img, out_dir / "comparacao_lado_a_lado.png")
    save_convergence_plot(
        algo.history,
        out_dir / "curva_convergencia.png",
        baseline_pct=cfg.paper_baseline_pct,
    )
    final_stats = algo.history[-1]
    save_metrics_report(final_stats, cfg, out_dir / "metrics_result.txt", algo=algo)

    moea_inst = unwrap_moea(algo)
    if moea_inst is not None:
        export_pareto_suite(
            moea_inst, out_dir, baseline_pct=cfg.paper_baseline_pct
        )
        print(f"         {moea_inst.pareto_summary_text}")

    print(f"\n[EvoArt] Concluído! Resultados salvos em: {out_dir}")
    print(
        f"         Relative Fitness Final: {final_stats.relative_fitness:.2f}% | "
        f"Arquivo Vetorial .evg: {len(evg_blob)} bytes ({algo.best_individual.num_active_genes} formas)"
    )


def main() -> None:
    args = parse_args()
    cfg = ProjectConfig.from_yaml(args.config)

    if args.algo is not None:
        cfg.algorithm = args.algo
        if args.algo == "jde":
            cfg.de_self_adaptive = True
        elif args.algo == "de":
            cfg.de_self_adaptive = False
    if args.generations is not None:
        cfg.generations = args.generations
    if args.genes is not None:
        cfg.num_genes = args.genes
    if args.fitness is not None:
        cfg.fitness_mode = args.fitness
    if args.crossover is not None:
        cfg.crossover_type = args.crossover
    if args.de_strategy is not None:
        cfg.de_strategy = args.de_strategy
    if args.de_crossover is not None:
        cfg.de_crossover_scope = args.de_crossover
    if args.de_f is not None:
        cfg.de_f_init = args.de_f
    if args.de_cr is not None:
        cfg.de_cr_init = args.de_cr
    if args.tiling is not None:
        cfg.tiling_mode = args.tiling
    if args.tile_grid is not None:
        cfg.tile_grid = args.tile_grid
    if args.tile_overlap is not None:
        cfg.tile_overlap = args.tile_overlap
    if args.tile_global_ratio is not None:
        cfg.tile_global_ratio = args.tile_global_ratio
    if args.mo_metric is not None:
        cfg.mo_complexity_metric = args.mo_metric
    if args.adaptive_mut is not None:
        cfg.self_adaptive_mutation = args.adaptive_mut.lower() == "true"

    if args.cli:
        run_cli(cfg, args.image)
    else:
        launch_gui(cfg)


if __name__ == "__main__":
    main()
