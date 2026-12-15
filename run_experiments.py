from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import csv
import math
from pathlib import Path
import statistics
import time
import numpy as np
from PIL import Image, ImageDraw

from src.algorithms.base import EvolutionaryAlgorithm, GenerationStats
from src.algorithms.tiled_evolution import create_evolution_engine
from src.engine.compression import measure_individual_bytes, serialize_individual
from src.engine.fitness import FitnessEvaluator
from src.engine.renderer import render_upscaled, save_comparison_panel
from src.utils.config import (
    ProjectConfig,
    create_demo_target_image,
    load_and_prepare_image,
    parse_fixed_size,
    set_global_seed,
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

ALGO_PRESETS: dict[str, dict[str, object]] = {
    "berg_1plus1": {"algorithm": "berg_1plus1", "tiling_mode": "off"},
    "adaptive_es": {"algorithm": "adaptive_es", "tiling_mode": "off"},
    "genetic_algo": {"algorithm": "genetic_algo", "tiling_mode": "off"},
    "jde": {"algorithm": "jde", "de_self_adaptive": True, "tiling_mode": "off"},
    "de": {"algorithm": "de", "de_self_adaptive": False, "tiling_mode": "off"},
    "jde_tiled": {
        "algorithm": "jde",
        "de_self_adaptive": True,
        "tiling_mode": "overlap_and_global",
        "tile_grid": 2,
    },
    "jde_overlap": {
        "algorithm": "jde",
        "de_self_adaptive": True,
        "tiling_mode": "overlap_only",
        "tile_grid": 2,
    },
    "jde_init_global": {
        "algorithm": "jde",
        "de_self_adaptive": True,
        "tiling_mode": "initial_then_global",
        "tile_grid": 2,
    },
    "moea": {"algorithm": "moea", "tiling_mode": "off"},
}

DEFAULT_ALGOS = [
    "berg_1plus1",
    "adaptive_es",
    "genetic_algo",
    "jde",
    "jde_tiled",
]

DEFAULT_CHECKPOINTS = [1000, 3000, 10000, 30000, 100000]


def _parse_fes_int(raw: str) -> int:
    return max(1, int(float(raw)))


def _create_geometric_mosaic_image(size: int = 180) -> Image.Image:
    """Cena geométrica de alto contraste (bordas retas, diagonais e círculos sobrepostos)."""
    img = Image.new("RGB", (size, size), (242, 238, 228))
    draw = ImageDraw.Draw(img, "RGBA")

    s = float(size)
    draw.rectangle([0, 0, int(0.44 * s), int(0.56 * s)], fill=(214, 48, 49, 255))
    draw.rectangle(
        [int(0.48 * s), 0, size, int(0.36 * s)], fill=(25, 84, 166, 255)
    )
    draw.rectangle(
        [0, int(0.60 * s), int(0.34 * s), size], fill=(247, 183, 49, 255)
    )
    draw.polygon(
        [
            (int(0.38 * s), int(0.95 * s)),
            (int(0.68 * s), int(0.38 * s)),
            (int(0.96 * s), int(0.88 * s)),
        ],
        fill=(32, 148, 112, 235),
    )
    draw.ellipse(
        [int(0.24 * s), int(0.24 * s), int(0.74 * s), int(0.74 * s)],
        fill=(45, 52, 54, 210),
    )
    draw.ellipse(
        [int(0.34 * s), int(0.34 * s), int(0.64 * s), int(0.64 * s)],
        fill=(255, 234, 167, 240),
    )
    # Grade estilo Mondrian
    lw = max(2, size // 45)
    draw.line([(int(0.46 * s), 0), (int(0.46 * s), size)], fill=(20, 20, 24, 255), width=lw)
    draw.line([(0, int(0.58 * s)), (size, int(0.58 * s))], fill=(20, 20, 24, 255), width=lw)
    return img


def _create_stylized_portrait_image(size: int = 180) -> Image.Image:
    """Retrato estilizado combinando gradientes suaves de iluminação e detalhes finos (olhos/contornos)."""
    img = Image.new("RGB", (size, size))
    px = img.load()
    assert px is not None
    for y in range(size):
        ty = y / max(1, size - 1)
        for x in range(size):
            tx = x / max(1, size - 1)
            r = int(34 + 55 * (1.0 - ty) + 28 * tx)
            g = int(58 + 75 * (1.0 - ty))
            b = int(92 + 88 * ty)
            px[x, y] = (min(255, r), min(255, g), min(255, b))

    draw = ImageDraw.Draw(img, "RGBA")
    s = float(size)
    # Ombros / roupa
    draw.ellipse(
        [int(0.12 * s), int(0.68 * s), int(0.88 * s), int(1.25 * s)],
        fill=(142, 44, 68, 255),
    )
    # Cabelo de fundo
    draw.ellipse(
        [int(0.20 * s), int(0.10 * s), int(0.80 * s), int(0.76 * s)],
        fill=(38, 26, 32, 255),
    )
    # Rosto com sombreamento lateral
    draw.ellipse(
        [int(0.27 * s), int(0.18 * s), int(0.73 * s), int(0.74 * s)],
        fill=(232, 184, 154, 255),
    )
    draw.pieslice(
        [int(0.27 * s), int(0.18 * s), int(0.73 * s), int(0.74 * s)],
        start=270,
        end=90,
        fill=(206, 152, 124, 130),
    )
    # Franja / cabelo superior
    draw.pieslice(
        [int(0.23 * s), int(0.10 * s), int(0.77 * s), int(0.52 * s)],
        start=185,
        end=355,
        fill=(46, 30, 36, 255),
    )
    # Olhos e pupilas (alta frequência espacial para SSIM e Sobel)
    for ex in (0.39, 0.61):
        draw.ellipse(
            [int((ex - 0.06) * s), int(0.40 * s), int((ex + 0.06) * s), int(0.46 * s)],
            fill=(248, 248, 250, 255),
        )
        draw.ellipse(
            [int((ex - 0.028) * s), int(0.405 * s), int((ex + 0.028) * s), int(0.455 * s)],
            fill=(42, 78, 64, 255),
        )
        draw.ellipse(
            [int((ex - 0.012) * s), int(0.418 * s), int((ex + 0.012) * s), int(0.442 * s)],
            fill=(15, 15, 18, 255),
        )
    # Nariz e boca
    draw.polygon(
        [(int(0.50 * s), int(0.43 * s)), (int(0.47 * s), int(0.55 * s)), (int(0.53 * s), int(0.55 * s))],
        fill=(192, 136, 110, 210),
    )
    draw.chord(
        [int(0.41 * s), int(0.57 * s), int(0.59 * s), int(0.66 * s)],
        start=10,
        end=170,
        fill=(186, 72, 82, 245),
    )
    return img


def _try_recover_bruce_from_outputs(output_root: Path) -> Image.Image | None:
    """Recupera sem perdas a imagem-alvo real usada em execuções anteriores de `data/output/`, se existir."""
    if not output_root.exists():
        return None
    for panel_path in sorted(output_root.glob("run_*/comparacao_lado_a_lado.png")):
        try:
            panel = Image.open(panel_path).convert("RGB")
            pw, ph = panel.size
            gap = 16
            if (pw - gap) % 2 != 0:
                continue
            single_w = (pw - gap) // 2
            left_crop = panel.crop((0, 0, single_w, ph))
            if single_w % 3 == 0 and ph % 3 == 0:
                arr = np.asarray(left_crop, dtype=np.uint8)[1::3, 1::3]
                return Image.fromarray(arr, mode="RGB")
            return left_crop
        except Exception:
            continue
    return None


def ensure_input_dataset(
    input_dir: Path,
    fixed_size: tuple[int, int] | None = (180, 180),
    max_dimension: int = 180,
) -> list[Path]:
    """Garante que `data/input/` contenha imagens de benchmark prontas na mesma resolução."""
    input_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(
        p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if existing:
        return existing

    dim = fixed_size[0] if fixed_size is not None else max_dimension
    print(f"[Passo 0] Populando dataset padrão em '{input_dir}' na resolução base {fixed_size or dim}...")

    recovered = _try_recover_bruce_from_outputs(Path("data/output"))
    if recovered is not None:
        raw_tmp = input_dir / "bruce_nemo.png"
        recovered.save(raw_tmp)
        norm_bruce = load_and_prepare_image(raw_tmp, max_dimension=max_dimension, fixed_size=fixed_size)
        norm_bruce.save(raw_tmp)

    sunset = create_demo_target_image(dim)
    sunset_path = input_dir / "sunset_mountains.png"
    sunset.save(sunset_path)
    if fixed_size is not None and sunset.size != fixed_size:
        load_and_prepare_image(sunset_path, max_dimension=max_dimension, fixed_size=fixed_size).save(sunset_path)

    mosaic = _create_geometric_mosaic_image(dim)
    mosaic_path = input_dir / "geometric_mosaic.png"
    mosaic.save(mosaic_path)
    if fixed_size is not None and mosaic.size != fixed_size:
        load_and_prepare_image(mosaic_path, max_dimension=max_dimension, fixed_size=fixed_size).save(mosaic_path)

    portrait = _create_stylized_portrait_image(dim)
    portrait_path = input_dir / "stylized_portrait.png"
    portrait.save(portrait_path)
    if fixed_size is not None and portrait.size != fixed_size:
        load_and_prepare_image(portrait_path, max_dimension=max_dimension, fixed_size=fixed_size).save(portrait_path)

    return sorted(
        p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Executor Científico em Lote (algoritmo × imagem × seed) limitado por FES "
            "com checkpoints em CSV."
        )
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Arquivo YAML base de configuração.",
    )
    parser.add_argument(
        "--images",
        nargs="*",
        default=None,
        help="Lista de imagens ou pasta (padrão: todas as imagens de data/input/).",
    )
    parser.add_argument(
        "--algos",
        nargs="+",
        choices=list(ALGO_PRESETS.keys()),
        default=DEFAULT_ALGOS,
        help=f"Algoritmos a comparar (padrão: {' '.join(DEFAULT_ALGOS)}).",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0, 1, 2],
        help="Lista de seeds inteiras independentes (ex: --seeds 0 1 2 3 4).",
    )
    parser.add_argument(
        "--max-fes",
        "--fes",
        dest="max_fes",
        type=_parse_fes_int,
        default=100000,
        help="Orçamento total de Avaliações de Função (FES) por execução (ex: 100000 ou 1e5).",
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        type=_parse_fes_int,
        default=DEFAULT_CHECKPOINTS,
        help="Checkpoints exatos de FES gravados no CSV (ex: 1e3 3e3 1e4 3e4 1e5).",
    )
    parser.add_argument(
        "--resolution",
        type=str,
        default="180x180",
        help="Resolução idêntica fixada para todas as imagens e métodos (ex: '180x180').",
    )
    parser.add_argument(
        "--fitness",
        choices=list(FitnessEvaluator.VALID_MODES),
        default=None,
        help="Sobrescreve a função fitness guia para todas as execuções.",
    )
    parser.add_argument(
        "--genes",
        type=int,
        default=None,
        help="Sobrescreve o número de primitivas geométricas.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/output/experiments/benchmark_fes.csv",
        help="Caminho do arquivo CSV consolidado de saída.",
    )
    parser.add_argument(
        "--save-images",
        action="store_true",
        help="Salva também as imagens finais reconstruídas (.png e .evg) de cada run.",
    )
    return parser.parse_args()


def _resolve_image_paths(
    raw_images: list[str] | None,
    fixed_size: tuple[int, int] | None,
    max_dimension: int,
) -> list[Path]:
    if not raw_images:
        return ensure_input_dataset(
            Path("data/input"),
            fixed_size=fixed_size,
            max_dimension=max_dimension,
        )

    resolved: list[Path] = []
    for item in raw_images:
        p = Path(item)
        if p.is_dir():
            imgs = sorted(
                f for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
            )
            if not imgs and p.resolve() == Path("data/input").resolve():
                imgs = ensure_input_dataset(
                    p, fixed_size=fixed_size, max_dimension=max_dimension
                )
            resolved.extend(imgs)
        elif p.is_file():
            resolved.append(p)
        else:
            raise FileNotFoundError(f"Imagem ou diretório não encontrado: {p}")
    return resolved


def apply_preset(base_cfg: ProjectConfig, preset_name: str) -> ProjectConfig:
    cfg = copy.deepcopy(base_cfg)
    overrides = ALGO_PRESETS[preset_name]
    for key, val in overrides.items():
        setattr(cfg, key, val)
    return cfg


def main() -> None:
    args = parse_args()
    base_cfg = ProjectConfig.from_yaml(args.config)
    base_cfg.max_fes = args.max_fes
    base_cfg.generations = args.max_fes
    base_cfg.fixed_size = parse_fixed_size(args.resolution)

    if args.fitness is not None:
        base_cfg.fitness_mode = args.fitness
    if args.genes is not None:
        base_cfg.num_genes = args.genes

    checkpoints = sorted({cp for cp in args.checkpoints if 0 < cp <= args.max_fes} | {args.max_fes})
    image_paths = _resolve_image_paths(
        args.images,
        fixed_size=base_cfg.fixed_size,
        max_dimension=base_cfg.max_dimension,
    )
    if not image_paths:
        raise SystemExit("Nenhuma imagem encontrada para o experimento.")

    # Pré-carrega todas as imagens garantindo EXATAMENTE a mesma resolução em todos os algoritmos
    prepared_targets: list[tuple[str, Image.Image]] = []
    for img_path in image_paths:
        pil_img = load_and_prepare_image(
            img_path,
            max_dimension=base_cfg.max_dimension,
            fixed_size=base_cfg.fixed_size,
        )
        prepared_targets.append((img_path.stem, pil_img))

    if base_cfg.fixed_size is not None:
        for name, pil_img in prepared_targets:
            assert pil_img.size == base_cfg.fixed_size, (
                f"Falha na padronização de resolução em {name}: {pil_img.size} != {base_cfg.fixed_size}"
            )

    out_csv = Path(args.output)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    img_save_dir = out_csv.parent / "reconstructions"
    if args.save_images:
        img_save_dir.mkdir(parents=True, exist_ok=True)

    total_runs = len(prepared_targets) * len(args.algos) * len(args.seeds)
    print(
        f"=== EXPERIMENTO CIENTÍFICO EM LOTE ===\n"
        f"Imagens ({len(prepared_targets)}): {', '.join(f'{n}({im.size[0]}x{im.size[1]})' for n, im in prepared_targets)}\n"
        f"Algoritmos ({len(args.algos)}): {', '.join(args.algos)}\n"
        f"Seeds ({len(args.seeds)}): {args.seeds}\n"
        f"Orçamento: {args.max_fes} FES | Checkpoints: {checkpoints}\n"
        f"Fitness Guia: {base_cfg.fitness_mode} | Formas: {base_cfg.num_genes} | Total de Runs: {total_runs}\n"
        f"CSV de Saída: {out_csv}\n"
    )

    csv_columns = [
        "algorithm",
        "image",
        "width",
        "height",
        "seed",
        "fitness_mode",
        "num_genes",
        "active_genes",
        "generation",
        "fes",
        "rn_pct",
        "ssim",
        "psnr_db",
        "delta_e_lab",
        "guided_loss",
        "evg_bytes",
        "elapsed_sec",
    ]

    # Armazena métricas do checkpoint final para resumo estatístico no terminal
    final_summary: dict[tuple[str, str], list[dict[str, float]]] = defaultdict(list)
    run_counter = 0
    batch_t0 = time.perf_counter()

    with out_csv.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=csv_columns)
        writer.writeheader()
        fp.flush()

        for img_name, target_pil in prepared_targets:
            for algo_preset in args.algos:
                for seed in args.seeds:
                    run_counter += 1
                    run_cfg = apply_preset(base_cfg, algo_preset)
                    run_cfg.seed = seed

                    # Semente global idêntica para random e numpy antes de criar avaliador/motor
                    set_global_seed(seed)

                    evaluator = FitnessEvaluator(
                        target_pil,
                        mode=run_cfg.fitness_mode,  # type: ignore[arg-type]
                        edge_weight=run_cfg.edge_weight,
                        parsimony_weight=run_cfg.parsimony_weight,
                    )
                    engine = create_evolution_engine(run_cfg, evaluator)

                    recorded_cps: set[int] = set()

                    def _on_cp(eng: EvolutionaryAlgorithm, st: GenerationStats) -> None:
                        if st.fes in recorded_cps:
                            return
                        recorded_cps.add(st.fes)
                        evg_b, _ = measure_individual_bytes(
                            eng.best_individual,
                            evaluator,
                            use_zlib=run_cfg.mo_use_zlib,
                        )
                        row = {
                            "algorithm": algo_preset,
                            "image": img_name,
                            "width": evaluator.width,
                            "height": evaluator.height,
                            "seed": seed,
                            "fitness_mode": run_cfg.fitness_mode,
                            "num_genes": run_cfg.num_genes,
                            "active_genes": eng.best_individual.num_active_genes,
                            "generation": st.generation,
                            "fes": st.fes,
                            "rn_pct": f"{st.relative_fitness:.4f}",
                            "ssim": f"{st.ssim:.6f}",
                            "psnr_db": f"{st.psnr_db:.4f}",
                            "delta_e_lab": f"{st.delta_e_lab:.4f}",
                            "guided_loss": f"{st.loss:.6f}",
                            "evg_bytes": evg_b,
                            "elapsed_sec": f"{st.elapsed_sec:.4f}",
                        }
                        writer.writerow(row)
                        if st.fes == checkpoints[-1]:
                            final_summary[(img_name, algo_preset)].append(
                                {
                                    "rn_pct": st.relative_fitness,
                                    "ssim": st.ssim,
                                    "psnr_db": st.psnr_db,
                                    "elapsed_sec": st.elapsed_sec,
                                    "evg_bytes": float(evg_b),
                                }
                            )

                    engine.set_checkpoints(checkpoints, on_checkpoint=_on_cp)
                    engine.run(max_fes=args.max_fes, log_interval=args.max_fes + 1)

                    # Garantia extra caso o orçamento seja menor que a população inicial
                    if checkpoints[-1] not in recorded_cps:
                        st_end = engine.record_metrics(fes_override=engine.fes)
                        _on_cp(engine, st_end)

                    fp.flush()

                    last_rec = final_summary[(img_name, algo_preset)][-1]
                    print(
                        f"[{run_counter:3d}/{total_runs:3d}] {img_name:18s} | {algo_preset:14s} | "
                        f"seed={seed:3d} | FES={engine.fes:7d} | "
                        f"RN={last_rec['rn_pct']:6.2f}% | SSIM={last_rec['ssim']:.4f} | "
                        f"PSNR={last_rec['psnr_db']:5.2f} dB | t={last_rec['elapsed_sec']:5.2f}s"
                    )

                    if args.save_images:
                        tag = f"{img_name}_{algo_preset}_seed{seed}"
                        hd = render_upscaled(
                            engine.best_individual,
                            evaluator.width,
                            evaluator.height,
                            scale=3,
                            bg_color=evaluator.mean_bg_color,
                        )
                        save_comparison_panel(
                            target_pil,
                            hd,
                            img_save_dir / f"{tag}_panel.png",
                        )
                        blob = serialize_individual(
                            engine.best_individual,
                            evaluator.width,
                            evaluator.height,
                            bg_color=evaluator.mean_bg_color,
                            use_zlib=run_cfg.mo_use_zlib,
                        )
                        (img_save_dir / f"{tag}.evg").write_bytes(blob)

    total_elapsed = time.perf_counter() - batch_t0
    print(f"\n=== RESUMO ESTATÍSTICO FINAL @ {checkpoints[-1]} FES (Tempo Total: {total_elapsed:.1f}s) ===")
    for img_name, _ in prepared_targets:
        print(f"\nImagem: {img_name}")
        berg_rows = final_summary.get((img_name, "berg_1plus1"), [])
        berg_rn_mean = (
            statistics.mean(r["rn_pct"] for r in berg_rows) if berg_rows else None
        )
        for algo_preset in args.algos:
            rows = final_summary.get((img_name, algo_preset), [])
            if not rows:
                continue
            rn_m = statistics.mean(r["rn_pct"] for r in rows)
            rn_s = statistics.stdev([r["rn_pct"] for r in rows]) if len(rows) > 1 else 0.0
            ss_m = statistics.mean(r["ssim"] for r in rows)
            ps_m = statistics.mean(r["psnr_db"] for r in rows)
            tm_m = statistics.mean(r["elapsed_sec"] for r in rows)
            gain_str = (
                f" (Ganho vs Berg: {rn_m - berg_rn_mean:+.2f}%)"
                if (berg_rn_mean is not None and algo_preset != "berg_1plus1")
                else ""
            )
            print(
                f"  • {algo_preset:14s}: RN = {rn_m:6.2f}% ± {rn_s:4.2f}% | "
                f"SSIM = {ss_m:.4f} | PSNR = {ps_m:5.2f} dB | Tempo = {tm_m:5.2f}s{gain_str}"
            )

    print(f"\n[Concluído] Tabela completa de checkpoints salva em: {out_csv}")


if __name__ == "__main__":
    main()
