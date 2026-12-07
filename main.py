from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from src.algorithms.genetic_algo import GeneticAlgorithm
from src.algorithms.hill_climber import AdaptiveHillClimber
from src.engine.fitness import FitnessEvaluator
from src.engine.renderer import render_upscaled, save_comparison_panel
from src.utils.config import (
    ProjectConfig,
    create_demo_target_image,
    load_and_prepare_image,
)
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
        choices=["adaptive_es", "genetic_algo"],
        default=None,
        help="Sobrescreve o algoritmo definido no YAML.",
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
        choices=["perceptual_edge", "redmean", "mse", "l1"],
        default=None,
        help="Sobrescreve a função fitness guia.",
    )
    parser.add_argument(
        "--crossover",
        choices=["blend", "spatial"],
        default=None,
        help="Tipo de crossover para o Algoritmo Genético.",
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

    if cfg.algorithm == "adaptive_es":
        algo = AdaptiveHillClimber(
            evaluator=evaluator,
            num_genes=cfg.num_genes,
            lambda_offspring=cfg.lambda_offspring,
            medium_rate=cfg.medium_rate,
            reorder_rate=cfg.reorder_rate,
            progressive_unlock=cfg.progressive_unlock,
            use_error_guidance=cfg.use_error_guidance,
            guided_respawn_rate=cfg.guided_respawn_rate,
            shape_types=cfg.shape_types,
            max_generations=cfg.generations,
            initial_strength=cfg.initial_strength,
            min_strength=cfg.min_strength,
        )
    else:
        algo = GeneticAlgorithm(
            evaluator=evaluator,
            population_size=cfg.population_size,
            elite_size=cfg.elite_size,
            crossover_rate=cfg.crossover_rate,
            crossover_type=cfg.crossover_type,  # type: ignore[arg-type]
            tournament_k=cfg.tournament_k,
            mutation_rate=cfg.mutation_rate,
            medium_rate=cfg.medium_rate,
            reorder_rate=cfg.reorder_rate,
            num_genes=cfg.num_genes,
            shape_types=cfg.shape_types,
            max_generations=cfg.generations,
            initial_strength=cfg.initial_strength,
            min_strength=cfg.min_strength,
        )

    log_every = max(1, cfg.generations // 20)
    print(
        f"[EvoArt] Iniciando '{cfg.algorithm}' | Fitness: '{cfg.fitness_mode}' | "
        f"Formas: {cfg.num_genes} ({', '.join(cfg.shape_types)}) | Gerações: {cfg.generations}"
    )

    def _progress_hook(engine, _improved: bool) -> bool:
        if engine.generation % log_every == 0 or engine.generation == cfg.generations:
            last = engine.history[-1]
            flag = " [META BATIDA!]" if last.relative_fitness >= cfg.paper_baseline_pct else ""
            print(
                f"  Ger {last.generation:6d}/{cfg.generations} | "
                f"Similaridade: {last.relative_fitness:6.2f}% | "
                f"PSNR: {last.psnr_db:5.2f} dB | "
                f"Tempo: {last.elapsed_sec:5.1f}s{flag}"
            )
        return True

    algo.run(generations=cfg.generations, log_interval=log_every, on_step=_progress_hook)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path("data/output") / f"cli_{cfg.algorithm}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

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
    save_metrics_report(final_stats, cfg, out_dir / "metrics_result.txt")

    print(f"\n[EvoArt] Concluído! Resultados salvos em: {out_dir}")
    print(f"         Relative Fitness Final: {final_stats.relative_fitness:.2f}%")


def main() -> None:
    args = parse_args()
    cfg = ProjectConfig.from_yaml(args.config)

    if args.algo is not None:
        cfg.algorithm = args.algo
    if args.generations is not None:
        cfg.generations = args.generations
    if args.genes is not None:
        cfg.num_genes = args.genes
    if args.fitness is not None:
        cfg.fitness_mode = args.fitness
    if args.crossover is not None:
        cfg.crossover_type = args.crossover

    if args.cli:
        run_cli(cfg, args.image)
    else:
        launch_gui(cfg)


if __name__ == "__main__":
    main()
