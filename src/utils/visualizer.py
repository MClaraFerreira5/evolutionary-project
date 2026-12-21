from __future__ import annotations

from datetime import datetime
from pathlib import Path
import threading
import time
from PIL import Image

from src.algorithms.base import EvolutionaryAlgorithm, GenerationStats
from src.algorithms.differential_evo import DifferentialEvolution
from src.algorithms.genetic_algo import GeneticAlgorithm
from src.algorithms.hill_climber import AdaptiveHillClimber
from src.algorithms.tiled_evolution import (
    TiledEvolution,
    create_evolution_engine,
    unwrap_moea,
)
from src.dna.individual import Individual
from src.engine.compression import (
    serialize_individual,
    summarize_single_codec_comparison,
)
from src.engine.fitness import FitnessEvaluator
from src.engine.renderer import render_upscaled, save_comparison_panel
from src.utils.config import (
    ProjectConfig,
    create_demo_target_image,
    load_and_prepare_image,
    set_global_seed,
)
from src.utils.pareto_plots import export_pareto_suite


def save_convergence_plot(
    history: list[GenerationStats],
    output_path: str | Path,
    baseline_pct: float = 91.54,
) -> Path | None:
    """Gera e salva o gráfico científico de convergência (Relative Fitness % e PSNR dB)."""
    if not history:
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fes_vals = [s.fes if s.fes > 0 else s.generation for s in history]
    rel_fit = [s.relative_fitness for s in history]
    psnr = [s.psnr_db for s in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)

    ax1.plot(fes_vals, rel_fit, color="#2563eb", linewidth=2.2, label="Nosso Algoritmo")
    ax1.axhline(
        baseline_pct,
        color="#dc2626",
        linestyle="--",
        linewidth=1.5,
        label=f"Artigo Base ({baseline_pct:.2f}%)",
    )
    ax1.set_title("Convergência — Relative Fitness (RN%)")
    ax1.set_xlabel("Avaliações de Função (FES)")
    ax1.set_ylabel("Similaridade (%)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower right")

    ax2.plot(fes_vals, psnr, color="#059669", linewidth=2.2)
    ax2.set_title("Qualidade de Reconstrução — PSNR (dB)")
    ax2.set_xlabel("Avaliações de Função (FES)")
    ax2.set_ylabel("PSNR (dB)")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def save_metrics_report(
    stats: GenerationStats,
    config: ProjectConfig,
    output_path: str | Path,
    algo: EvolutionaryAlgorithm | None = None,
) -> Path:
    """Salva resumo textual compatível com o formato do artigo original (configs/metrics.txt)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"FES = {stats.fes}",
        f"Generation = {stats.generation}",
        f"Seed = {config.seed}",
        f"Absolute Fitness = {int(round(stats.absolute_fitness))}",
        f"Relative Fitness = {stats.relative_fitness:.2f}",
        f"PSNR (dB) = {stats.psnr_db:.2f}",
        f"SSIM = {stats.ssim:.4f}",
        f"CIELAB Mean Delta-E = {stats.delta_e_lab:.2f}",
        f"CIELAB Seam Border Delta-E (2x2) = {stats.seam_delta_e_lab:.2f}",
        f"Guided Loss = {stats.loss:.4f}",
        f"Elapsed Seconds = {stats.elapsed_sec:.2f}",
        f"Algorithm = {config.algorithm}",
        f"Fitness Mode = {config.fitness_mode}",
        f"Num Genes = {config.num_genes}",
        f"Shapes = {', '.join(config.shape_types)}",
        f"Error Guidance = {config.use_error_guidance}",
        f"Self-Adaptive Mutation (jDE-style) = {config.self_adaptive_mutation}",
    ]
    if isinstance(algo, GeneticAlgorithm) and algo.self_adaptive_mutation:
        lines.extend(
            [
                f"GA Adapted Mean Mutation Rate = {algo.mean_mutation_rate:.4f}",
                f"GA Adapted Mean Strength = {algo.current_strength:.4f}",
                f"GA Adapted Mean Medium Rate = {algo.mean_medium_rate:.4f}",
            ]
        )
    elif isinstance(algo, AdaptiveHillClimber) and algo.self_adaptive_mutation:
        lines.extend(
            [
                f"ES Adapted Strength = {algo.current_strength:.4f}",
                f"ES Adapted Medium Rate = {algo.active_medium_rate:.4f}",
                f"ES Adapted Respawn Rate = {algo.active_respawn_rate:.4f}",
            ]
        )
    has_de = (
        config.algorithm in ("jde", "de")
        or isinstance(algo, DifferentialEvolution)
        or (isinstance(algo, TiledEvolution) and algo.uses_de)
    )
    if has_de:
        is_jde = (
            algo.self_adaptive
            if isinstance(algo, DifferentialEvolution)
            else (config.algorithm == "jde" and config.de_self_adaptive)
        )
        lines.extend(
            [
                f"DE Self-Adaptive (jDE) = {is_jde}",
                f"DE Strategy = {config.de_strategy}",
                f"DE Crossover Scope = {config.de_crossover_scope}",
            ]
        )
        if isinstance(algo, (DifferentialEvolution, TiledEvolution)):
            lines.extend(
                [
                    f"DE Mean F = {algo.mean_f:.4f}",
                    f"DE Mean CR = {algo.mean_cr:.4f}",
                ]
            )
    if config.tiling_mode != "off" or isinstance(algo, TiledEvolution):
        lines.extend(
            [
                f"Tiling Mode = {config.tiling_mode}",
                f"Tile Grid = {config.tile_grid}x{config.tile_grid}",
                f"Tile Overlap = {config.tile_overlap:.2f}",
                f"Tile Global Refine Ratio = {config.tile_global_ratio:.2f}",
            ]
        )
    if algo is not None:
        comp = summarize_single_codec_comparison(
            algo.best_individual,
            algo.evaluator,
            use_zlib=config.mo_use_zlib,
        )
        lines.extend(
            [
                f"Active Shapes = {comp['active_shapes']}",
                f"Vector .evg Size (Bytes) = {comp['evg_bytes']}",
                f"Vector Raw Size (Bytes) = {comp['raw_bytes']}",
            ]
        )
        jp = comp["jpeg"]
        if jp is not None:
            tag = "" if jp.within_budget else " [min_jpeg > budget]"
            lines.append(
                f"JPEG Same-Budget = {jp.byte_size} B (q={jp.quality}, "
                f"PSNR={jp.psnr_db:.2f} dB, RelFit={jp.relative_fitness:.2f}%){tag}"
            )
        wp = comp["webp"]
        if wp is not None:
            tag = "" if wp.within_budget else " [min_webp > budget]"
            lines.append(
                f"WebP Same-Budget = {wp.byte_size} B (q={wp.quality}, "
                f"PSNR={wp.psnr_db:.2f} dB, RelFit={wp.relative_fitness:.2f}%){tag}"
            )
    moea_inst = unwrap_moea(algo)
    if moea_inst is not None:
        knee = moea_inst.get_knee_solution()
        lines.extend(
            [
                f"MOEA Complexity Metric = {moea_inst.complexity_metric}",
                f"MOEA Pareto Solutions = {len(moea_inst.get_pareto_front())}",
                f"MOEA Knee Point = {knee.evg_bytes} B ({knee.active_shapes} shapes, "
                f"PSNR={knee.psnr_db:.2f} dB, RelFit={knee.relative_fitness:.2f}%)",
            ]
        )
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def launch_gui(config: ProjectConfig) -> None:
    """Inicializa a interface gráfica moderna em modo escuro com CustomTkinter."""
    try:
        from tkinter import filedialog, messagebox
        import customtkinter as ctk
    except ImportError as exc:
        raise SystemExit(
            "As bibliotecas gráficas ('tkinter' / 'customtkinter') não estão disponíveis neste ambiente.\n"
            "Em servidores/Colab utilize o modo headless (`--cli` ou `python run_experiments.py`).\n"
            "Localmente, ative seu ambiente Conda e execute:\n"
            "  pip install -r requirements.txt"
        ) from exc

    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")

    class EvolutionStudioApp(ctk.CTk):
        DISPLAY_BOX = 360

        def __init__(self, cfg: ProjectConfig) -> None:
            super().__init__()
            self.cfg = cfg
            self.title("Evolutionary Art Studio — Aproximação Geométrica de Imagens")
            self.geometry("1180x730")
            self.minsize(1040, 660)

            self.target_pil: Image.Image = create_demo_target_image(
                self.cfg.max_dimension
            )
            self.algo: EvolutionaryAlgorithm | None = None
            self.evaluator: FitnessEvaluator | None = None

            self._lock = threading.Lock()
            self._running = False
            self._worker: threading.Thread | None = None
            self._latest_best: Individual | None = None
            self._latest_stats: GenerationStats | None = None
            self._dirty_frame = False

            self._build_layout(ctk)
            self._reset_simulation()
            self.protocol("WM_DELETE_WINDOW", self._on_close)
            self.after(60, self._poll_ui)

        def _build_layout(self, ctk_mod) -> None:
            self.grid_columnconfigure(1, weight=1)
            self.grid_rowconfigure(0, weight=1)

            # Barra lateral de controles
            sidebar = ctk_mod.CTkScrollableFrame(self, width=300, corner_radius=0)
            sidebar.grid(row=0, column=0, sticky="nsew")

            ctk_mod.CTkLabel(
                sidebar,
                text="EvoArt Studio",
                font=ctk_mod.CTkFont(size=22, weight="bold"),
            ).pack(padx=16, pady=(14, 2), anchor="w")
            ctk_mod.CTkLabel(
                sidebar,
                text="Algoritmos Evolucionários",
                text_color="gray70",
                font=ctk_mod.CTkFont(size=12),
            ).pack(padx=16, pady=(0, 12), anchor="w")

            btn_row = ctk_mod.CTkFrame(sidebar, fg_color="transparent")
            btn_row.pack(fill="x", padx=14, pady=4)
            ctk_mod.CTkButton(
                btn_row,
                text="Carregar Imagem",
                command=self._choose_image,
                width=155,
            ).pack(side="left", padx=(0, 6))
            ctk_mod.CTkButton(
                btn_row,
                text="Demo",
                fg_color="#475569",
                hover_color="#334155",
                command=self._use_demo_image,
                width=95,
            ).pack(side="left")

            # Algoritmo
            ctk_mod.CTkLabel(sidebar, text="Estratégia Evolucionária:").pack(
                padx=16, pady=(12, 2), anchor="w"
            )
            if self.cfg.algorithm == "berg_1plus1":
                initial_algo_label = "Baseline (1+1) — Berg"
            elif self.cfg.algorithm == "adaptive_es":
                initial_algo_label = "Adaptive (1+λ)"
            elif self.cfg.algorithm in ("jde", "de"):
                initial_algo_label = "jDE / Evolução Diferencial"
            elif self.cfg.algorithm == "moea":
                initial_algo_label = "Multiobjetivo (NSGA-II + jDE)"
            else:
                initial_algo_label = "Algoritmo Genético"

            self.algo_var = ctk_mod.StringVar(value=initial_algo_label)
            ctk_mod.CTkOptionMenu(
                sidebar,
                variable=self.algo_var,
                values=[
                    "Baseline (1+1) — Berg",
                    "Adaptive (1+λ)",
                    "Algoritmo Genético",
                    "jDE / Evolução Diferencial",
                    "Multiobjetivo (NSGA-II + jDE)",
                ],
            ).pack(fill="x", padx=16, pady=2)

            # Função Fitness
            ctk_mod.CTkLabel(sidebar, text="Função Fitness Guia:").pack(
                padx=16, pady=(10, 2), anchor="w"
            )
            self.fitness_var = ctk_mod.StringVar(value=self.cfg.fitness_mode)
            ctk_mod.CTkOptionMenu(
                sidebar,
                variable=self.fitness_var,
                values=list(FitnessEvaluator.VALID_MODES),
            ).pack(fill="x", padx=16, pady=2)

            # Crossover (para o AG)
            ctk_mod.CTkLabel(sidebar, text="Crossover (para AG):").pack(
                padx=16, pady=(10, 2), anchor="w"
            )
            self.cross_var = ctk_mod.StringVar(value=self.cfg.crossover_type)
            ctk_mod.CTkOptionMenu(
                sidebar,
                variable=self.cross_var,
                values=["blend", "spatial"],
            ).pack(fill="x", padx=16, pady=2)

            # Variante (para jDE / DE)
            self._de_variants: dict[str, tuple[str, bool, str]] = {
                "jDE (current-to-best/1)": ("jde", True, "current-to-best/1"),
                "jDE (rand/1 — Brest et al.)": ("jde", True, "rand/1"),
                "jDE (best/1)": ("jde", True, "best/1"),
                "DE Clássico (current-to-best/1)": ("de", False, "current-to-best/1"),
                "DE Clássico (rand/1 — F/CR fixos)": ("de", False, "rand/1"),
            }
            default_de_label = "jDE (current-to-best/1)"
            is_cfg_jde = self.cfg.algorithm != "de" and self.cfg.de_self_adaptive
            for lbl, (_, adapt, strat) in self._de_variants.items():
                if adapt == is_cfg_jde and strat == self.cfg.de_strategy:
                    default_de_label = lbl
                    break

            ctk_mod.CTkLabel(sidebar, text="Variante (para jDE / DE):").pack(
                padx=16, pady=(10, 2), anchor="w"
            )
            self.de_variant_var = ctk_mod.StringVar(value=default_de_label)
            ctk_mod.CTkOptionMenu(
                sidebar,
                variable=self.de_variant_var,
                values=list(self._de_variants.keys()),
            ).pack(fill="x", padx=16, pady=2)

            # Tiling Espacial (Zamuda)
            self._tiling_labels: dict[str, str] = {
                "Desativado (Global)": "off",
                "Sobreposição + Global": "overlap_and_global",
                "Só Sobreposição (Zamuda)": "overlap_only",
                "Tiling Inicial + Global": "initial_then_global",
                "Tiling Simples (c/ Costura)": "naive",
            }
            default_tiling_lbl = "Desativado (Global)"
            for t_lbl, t_code in self._tiling_labels.items():
                if t_code == self.cfg.tiling_mode:
                    default_tiling_lbl = t_lbl
                    break

            ctk_mod.CTkLabel(sidebar, text="Tiling Espacial (Zamuda):").pack(
                padx=16, pady=(10, 2), anchor="w"
            )
            self.tiling_var = ctk_mod.StringVar(value=default_tiling_lbl)
            ctk_mod.CTkOptionMenu(
                sidebar,
                variable=self.tiling_var,
                values=list(self._tiling_labels.keys()),
            ).pack(fill="x", padx=16, pady=2)

            self._grid_labels: dict[str, int] = {
                "Grade 2×2 (4 blocos)": 2,
                "Grade 3×3 (9 blocos)": 3,
                "Grade 4×4 (16 blocos)": 4,
            }
            default_grid_lbl = "Grade 2×2 (4 blocos)"
            for g_lbl, g_val in self._grid_labels.items():
                if g_val == self.cfg.tile_grid:
                    default_grid_lbl = g_lbl
                    break

            self.tile_grid_var = ctk_mod.StringVar(value=default_grid_lbl)
            ctk_mod.CTkOptionMenu(
                sidebar,
                variable=self.tile_grid_var,
                values=list(self._grid_labels.keys()),
            ).pack(fill="x", padx=16, pady=(2, 2))

            # 2º Objetivo do modo Multiobjetivo (Bytes vs Nº de Formas)
            self._mo_metric_labels: dict[str, str] = {
                "Tamanho Real (.evg Bytes)": "bytes",
                "Nº de Formas Ativas": "shapes",
            }
            default_mo_lbl = (
                "Nº de Formas Ativas"
                if self.cfg.mo_complexity_metric == "shapes"
                else "Tamanho Real (.evg Bytes)"
            )
            ctk_mod.CTkLabel(sidebar, text="2º Objetivo (Multiobjetivo):").pack(
                padx=16, pady=(10, 2), anchor="w"
            )
            self.mo_metric_var = ctk_mod.StringVar(value=default_mo_lbl)
            ctk_mod.CTkOptionMenu(
                sidebar,
                variable=self.mo_metric_var,
                values=list(self._mo_metric_labels.keys()),
            ).pack(fill="x", padx=16, pady=2)

            # Formas Geométricas
            ctk_mod.CTkLabel(sidebar, text="Primitivas Geométricas (Genes):").pack(
                padx=16, pady=(12, 4), anchor="w"
            )
            shapes_frame = ctk_mod.CTkFrame(sidebar)
            shapes_frame.pack(fill="x", padx=16, pady=2)

            self.chk_tri = ctk_mod.BooleanVar(
                value="triangle" in self.cfg.shape_types
            )
            self.chk_cir = ctk_mod.BooleanVar(value="circle" in self.cfg.shape_types)
            self.chk_rec = ctk_mod.BooleanVar(
                value="rectangle" in self.cfg.shape_types
            )
            self.chk_lin = ctk_mod.BooleanVar(value="line" in self.cfg.shape_types)

            ctk_mod.CTkCheckBox(
                shapes_frame, text="Triângulos", variable=self.chk_tri
            ).pack(padx=10, pady=(8, 4), anchor="w")
            ctk_mod.CTkCheckBox(
                shapes_frame, text="Círculos / Elipses", variable=self.chk_cir
            ).pack(padx=10, pady=4, anchor="w")
            ctk_mod.CTkCheckBox(
                shapes_frame, text="Quadrados / Retângulos", variable=self.chk_rec
            ).pack(padx=10, pady=4, anchor="w")
            ctk_mod.CTkCheckBox(
                shapes_frame, text="Linhas", variable=self.chk_lin
            ).pack(padx=10, pady=(4, 8), anchor="w")

            # Parâmetros numéricos
            params_frame = ctk_mod.CTkFrame(sidebar, fg_color="transparent")
            params_frame.pack(fill="x", padx=16, pady=(10, 4))
            params_frame.grid_columnconfigure((0, 1), weight=1)

            ctk_mod.CTkLabel(params_frame, text="Nº Formas:").grid(
                row=0, column=0, sticky="w"
            )
            self.genes_entry = ctk_mod.CTkEntry(params_frame, width=105)
            self.genes_entry.insert(0, str(self.cfg.num_genes))
            self.genes_entry.grid(row=1, column=0, padx=(0, 6), pady=2, sticky="ew")

            ctk_mod.CTkLabel(params_frame, text="Orçamento (FES):").grid(
                row=0, column=1, sticky="w"
            )
            self.gens_entry = ctk_mod.CTkEntry(params_frame, width=105)
            self.gens_entry.insert(0, str(self.cfg.max_fes))
            self.gens_entry.grid(row=1, column=1, padx=(6, 0), pady=2, sticky="ew")

            self.guided_switch = ctk_mod.BooleanVar(value=self.cfg.use_error_guidance)
            ctk_mod.CTkSwitch(
                sidebar,
                text="Mutação Guiada por Erro",
                variable=self.guided_switch,
            ).pack(padx=16, pady=(10, 4), anchor="w")

            self.adaptive_mut_switch = ctk_mod.BooleanVar(
                value=self.cfg.self_adaptive_mutation
            )
            ctk_mod.CTkSwitch(
                sidebar,
                text="Auto-Adaptação Taxas (jDE)",
                variable=self.adaptive_mut_switch,
            ).pack(padx=16, pady=(4, 12), anchor="w")

            # Botões de execução
            self.start_btn = ctk_mod.CTkButton(
                sidebar,
                text="▶ Iniciar Evolução",
                fg_color="#16a34a",
                hover_color="#15803d",
                height=38,
                font=ctk_mod.CTkFont(weight="bold"),
                command=self._toggle_run,
            )
            self.start_btn.pack(fill="x", padx=16, pady=4)

            ctk_mod.CTkButton(
                sidebar,
                text="🔄 Aplicar / Reiniciar",
                fg_color="#475569",
                hover_color="#334155",
                command=self._reset_simulation,
            ).pack(fill="x", padx=16, pady=4)

            ctk_mod.CTkButton(
                sidebar,
                text="💾 Exportar Resultado + Gráfico",
                fg_color="#2563eb",
                hover_color="#1d4ed8",
                command=self._export_results,
            ).pack(fill="x", padx=16, pady=(4, 16))

            # Área principal à direita
            main_area = ctk_mod.CTkFrame(self, fg_color="transparent")
            main_area.grid(row=0, column=1, sticky="nsew", padx=20, pady=16)
            main_area.grid_columnconfigure((0, 1), weight=1)
            main_area.grid_rowconfigure(2, weight=1)

            # Painel superior de métricas
            metrics_bar = ctk_mod.CTkFrame(main_area, corner_radius=12)
            metrics_bar.grid(
                row=0, column=0, columnspan=2, sticky="ew", pady=(0, 10)
            )
            metrics_bar.grid_columnconfigure((0, 1, 2, 3, 4), weight=1)

            self.lbl_gen = ctk_mod.CTkLabel(
                metrics_bar,
                text="FES: 0",
                font=ctk_mod.CTkFont(size=15, weight="bold"),
            )
            self.lbl_gen.grid(row=0, column=0, padx=10, pady=12)

            self.lbl_rel = ctk_mod.CTkLabel(
                metrics_bar,
                text="Similaridade: 0.00%",
                font=ctk_mod.CTkFont(size=16, weight="bold"),
            )
            self.lbl_rel.grid(row=0, column=1, padx=10, pady=12)

            self.lbl_psnr = ctk_mod.CTkLabel(
                metrics_bar,
                text="PSNR: 0.00 dB",
                font=ctk_mod.CTkFont(size=15),
            )
            self.lbl_psnr.grid(row=0, column=2, padx=10, pady=12)

            self.lbl_ssim = ctk_mod.CTkLabel(
                metrics_bar,
                text="SSIM: 0.000",
                font=ctk_mod.CTkFont(size=15),
            )
            self.lbl_ssim.grid(row=0, column=3, padx=10, pady=12)

            self.lbl_time = ctk_mod.CTkLabel(
                metrics_bar,
                text="Tempo: 0.0s",
                font=ctk_mod.CTkFont(size=14),
            )
            self.lbl_time.grid(row=0, column=4, padx=10, pady=12)

            # Barra de progresso
            self.progress = ctk_mod.CTkProgressBar(main_area, height=12)
            self.progress.grid(
                row=1, column=0, columnspan=2, sticky="ew", pady=(0, 14)
            )
            self.progress.set(0.0)

            # Painéis de imagem (Alvo vs Evolução ao Vivo)
            left_card = ctk_mod.CTkFrame(main_area, corner_radius=14)
            left_card.grid(row=2, column=0, sticky="nsew", padx=(0, 8))
            ctk_mod.CTkLabel(
                left_card,
                text="Imagem Alvo (Referência)",
                font=ctk_mod.CTkFont(size=15, weight="bold"),
            ).pack(pady=(14, 8))
            self.target_img_label = ctk_mod.CTkLabel(left_card, text="")
            self.target_img_label.pack(expand=True, padx=14, pady=14)

            right_card = ctk_mod.CTkFrame(main_area, corner_radius=14)
            right_card.grid(row=2, column=1, sticky="nsew", padx=(8, 0))
            ctk_mod.CTkLabel(
                right_card,
                text="Imagem Evoluída (Ao Vivo)",
                font=ctk_mod.CTkFont(size=15, weight="bold"),
            ).pack(pady=(14, 8))
            self.gen_img_label = ctk_mod.CTkLabel(right_card, text="")
            self.gen_img_label.pack(expand=True, padx=14, pady=14)

            self.lbl_status = ctk_mod.CTkLabel(
                main_area,
                text=f"Meta do artigo base: {self.cfg.paper_baseline_pct:.2f}% | Orçamento controlado por FES",
                text_color="gray70",
            )
            self.lbl_status.grid(
                row=3, column=0, columnspan=2, pady=(10, 0), sticky="w"
            )

        def _display_size(self, w: int, h: int) -> tuple[int, int]:
            scale = self.DISPLAY_BOX / float(max(w, h))
            return max(1, int(round(w * scale))), max(1, int(round(h * scale)))

        def _read_ui_config(self) -> bool:
            shapes = []
            if self.chk_tri.get():
                shapes.append("triangle")
            if self.chk_cir.get():
                shapes.append("circle")
            if self.chk_rec.get():
                shapes.append("rectangle")
            if self.chk_lin.get():
                shapes.append("line")

            if not shapes:
                messagebox.showwarning(
                    "Formas Geométricas",
                    "Selecione pelo menos uma forma geométrica!",
                )
                self.chk_tri.set(True)
                shapes = ["triangle"]

            try:
                num_genes = max(5, int(self.genes_entry.get().strip()))
                max_fes = max(20, int(float(self.gens_entry.get().strip())))
            except ValueError:
                messagebox.showerror(
                    "Valor Inválido",
                    "Nº de Formas e Orçamento (FES) devem ser números válidos.",
                )
                return False

            self.cfg.shape_types = shapes
            self.cfg.num_genes = num_genes
            self.cfg.max_fes = max_fes
            self.cfg.generations = max_fes
            selected_algo = self.algo_var.get()
            if selected_algo.startswith("Baseline"):
                self.cfg.algorithm = "berg_1plus1"
            elif selected_algo.startswith("Adaptive"):
                self.cfg.algorithm = "adaptive_es"
            elif selected_algo.startswith("jDE"):
                algo_code, is_adaptive, strat = self._de_variants.get(
                    self.de_variant_var.get(),
                    ("jde", True, "current-to-best/1"),
                )
                self.cfg.algorithm = algo_code
                self.cfg.de_self_adaptive = is_adaptive
                self.cfg.de_strategy = strat
            elif selected_algo.startswith("Multiobjetivo"):
                self.cfg.algorithm = "moea"
            else:
                self.cfg.algorithm = "genetic_algo"

            self.cfg.fitness_mode = self.fitness_var.get()
            self.cfg.crossover_type = self.cross_var.get()
            self.cfg.tiling_mode = self._tiling_labels.get(
                self.tiling_var.get(), "off"
            )
            self.cfg.tile_grid = self._grid_labels.get(
                self.tile_grid_var.get(), 2
            )
            self.cfg.mo_complexity_metric = self._mo_metric_labels.get(
                self.mo_metric_var.get(), "bytes"
            )
            self.cfg.use_error_guidance = bool(self.guided_switch.get())
            self.cfg.self_adaptive_mutation = bool(self.adaptive_mut_switch.get())
            return True

        def _stop_worker(self) -> None:
            self._running = False
            if self._worker is not None and self._worker.is_alive():
                self._worker.join(timeout=1.5)
            self._worker = None
            self.start_btn.configure(
                text="▶ Iniciar / Continuar",
                fg_color="#16a34a",
                hover_color="#15803d",
            )

        def _reset_simulation(self) -> None:
            self._stop_worker()
            if not self._read_ui_config():
                return

            if self.cfg.seed is not None:
                set_global_seed(self.cfg.seed)

            self.evaluator = FitnessEvaluator(
                self.target_pil,
                mode=self.cfg.fitness_mode,  # type: ignore[arg-type]
                edge_weight=self.cfg.edge_weight,
                parsimony_weight=self.cfg.parsimony_weight,
            )

            self.algo = create_evolution_engine(self.cfg, self.evaluator)

            stats = self.algo.record_metrics()
            with self._lock:
                self._latest_best = self.algo.best_individual.clone()
                self._latest_stats = stats
                self._dirty_frame = True

            # Atualiza imagem alvo na tela
            disp_size = self._display_size(self.evaluator.width, self.evaluator.height)
            ctk_target = ctk.CTkImage(
                light_image=self.target_pil,
                dark_image=self.target_pil,
                size=disp_size,
            )
            self.target_img_label.configure(image=ctk_target)
            self.target_img_label.image = ctk_target  # type: ignore[attr-defined]
            self._render_latest_to_ui()

        def _choose_image(self) -> None:
            initial_dir = Path("data/input")
            path = filedialog.askopenfilename(
                title="Escolher Imagem Alvo",
                initialdir=str(initial_dir if initial_dir.exists() else Path.cwd()),
                filetypes=[
                    ("Imagens", "*.png *.jpg *.jpeg *.bmp *.webp"),
                    ("Todos os arquivos", "*.*"),
                ],
            )
            if not path:
                return
            try:
                self.target_pil = load_and_prepare_image(
                    path,
                    max_dimension=self.cfg.max_dimension,
                    fixed_size=self.cfg.fixed_size,
                )
                self._reset_simulation()
                self.lbl_status.configure(
                    text=f"Imagem carregada: {Path(path).name} ({self.target_pil.size[0]}×{self.target_pil.size[1]})"
                )
            except Exception as exc:
                messagebox.showerror("Erro ao abrir imagem", str(exc))

        def _use_demo_image(self) -> None:
            demo_dim = (
                self.cfg.fixed_size[0]
                if self.cfg.fixed_size is not None
                else self.cfg.max_dimension
            )
            self.target_pil = create_demo_target_image(demo_dim)
            if self.cfg.fixed_size is not None and self.target_pil.size != self.cfg.fixed_size:
                self.target_pil = self.target_pil.resize(self.cfg.fixed_size)
            self._reset_simulation()
            self.lbl_status.configure(text="Imagem artística de demonstração ativa.")

        def _toggle_run(self) -> None:
            if self._running:
                self._stop_worker()
                self.lbl_status.configure(text="Evolução pausada.")
                return

            if self.algo is None:
                self._reset_simulation()
            assert self.algo is not None

            if self.algo.fes >= self.cfg.max_fes:
                # Permite adicionar mais FES caso o orçamento já tenha concluído
                self.cfg.max_fes += 50000
                self.cfg.generations = self.cfg.max_fes
                self.algo.max_fes = self.cfg.max_fes
                self.gens_entry.delete(0, "end")
                self.gens_entry.insert(0, str(self.cfg.max_fes))

            self._running = True
            self.start_btn.configure(
                text="⏸ Pausar Evolução",
                fg_color="#d97706",
                hover_color="#b45309",
            )
            self.lbl_status.configure(text="Evoluindo formas geométricas (limitado por FES)...")
            self._worker = threading.Thread(target=self._evolution_loop, daemon=True)
            self._worker.start()

        def _evolution_loop(self) -> None:
            assert self.algo is not None
            last_ui_push = 0.0
            log_step_fes = max(100, self.cfg.max_fes // 200)
            next_hist_fes = ((self.algo.fes // log_step_fes) + 1) * log_step_fes

            while self._running and self.algo.fes < self.cfg.max_fes:
                prev_fes = self.algo.fes
                improved = self.algo.step()
                if self.algo.fes <= prev_fes:
                    break
                now = time.perf_counter()

                if (
                    self.algo.fes >= next_hist_fes
                    or self.algo.fes >= self.cfg.max_fes
                ):
                    stats = self.algo.record_metrics()
                    next_hist_fes = ((self.algo.fes // log_step_fes) + 1) * log_step_fes
                    with self._lock:
                        self._latest_best = self.algo.best_individual.clone()
                        self._latest_stats = stats
                        self._dirty_frame = True
                    last_ui_push = now
                elif improved and (now - last_ui_push) >= 0.06:
                    stats_dict = self.algo.best_individual.get_metrics(self.algo.evaluator)
                    quick_stats = GenerationStats(
                        generation=self.algo.generation,
                        loss=stats_dict["loss"],
                        absolute_fitness=stats_dict["absolute_fitness"],
                        relative_fitness=stats_dict["relative_fitness"],
                        mse=stats_dict["mse"],
                        psnr_db=stats_dict["psnr_db"],
                        mutation_strength=self.algo.current_strength,
                        elapsed_sec=now - self.algo.start_time,
                        ssim=stats_dict["ssim"],
                        delta_e_lab=stats_dict["delta_e_lab"],
                        seam_delta_e_lab=stats_dict["seam_delta_e_lab"],
                        fes=self.algo.fes,
                    )
                    with self._lock:
                        self._latest_best = self.algo.best_individual.clone()
                        self._latest_stats = quick_stats
                        self._dirty_frame = True
                    last_ui_push = now

            self._running = False

        def _render_latest_to_ui(self) -> None:
            with self._lock:
                if not self._dirty_frame or self._latest_best is None or self._latest_stats is None:
                    return
                best_clone = self._latest_best
                stats = self._latest_stats
                self._dirty_frame = False

            assert self.evaluator is not None
            # Renderiza com escala vetorial 2x para visualização nítida na janela
            pil_gen = render_upscaled(
                best_clone,
                self.evaluator.width,
                self.evaluator.height,
                scale=2,
                bg_color=self.evaluator.mean_bg_color,
            )
            disp_size = self._display_size(self.evaluator.width, self.evaluator.height)
            ctk_gen = ctk.CTkImage(
                light_image=pil_gen,
                dark_image=pil_gen,
                size=disp_size,
            )
            self.gen_img_label.configure(image=ctk_gen)
            self.gen_img_label.image = ctk_gen  # type: ignore[attr-defined]

            self.lbl_gen.configure(
                text=f"FES: {stats.fes} / {self.cfg.max_fes}"
            )
            beat_paper = stats.relative_fitness >= self.cfg.paper_baseline_pct
            self.lbl_rel.configure(
                text=f"Similaridade: {stats.relative_fitness:.2f}%"
                + (" 🏆" if beat_paper else ""),
                text_color="#4ade80" if beat_paper else "white",
            )
            self.lbl_psnr.configure(text=f"PSNR: {stats.psnr_db:.2f} dB")
            self.lbl_ssim.configure(text=f"SSIM: {stats.ssim:.3f}")
            self.lbl_time.configure(text=f"Tempo: {stats.elapsed_sec:.1f}s")
            self.progress.set(
                min(1.0, stats.fes / max(1, self.cfg.max_fes))
            )
            if self._running:
                moea_live = unwrap_moea(self.algo)
                if isinstance(self.algo, TiledEvolution) and moea_live is not None:
                    self.lbl_status.configure(
                        text=f"{self.algo.phase_label} | {moea_live.pareto_summary_text}"
                    )
                elif moea_live is not None:
                    self.lbl_status.configure(text=moea_live.pareto_summary_text)
                elif isinstance(self.algo, TiledEvolution):
                    self.lbl_status.configure(
                        text=f"Evoluindo ({self.algo.phase_label})..."
                    )

        def _poll_ui(self) -> None:
            self._render_latest_to_ui()
            if (
                not self._running
                and self._worker is not None
                and not self._worker.is_alive()
            ):
                self._worker = None
                self.start_btn.configure(
                    text="▶ Continuar (+50k FES)",
                    fg_color="#16a34a",
                    hover_color="#15803d",
                )
                self.lbl_status.configure(
                    text="Execução concluída! Clique em Exportar para salvar imagens e gráficos."
                )
            self.after(60, self._poll_ui)

        def _export_results(self) -> None:
            if self.algo is None or self.evaluator is None:
                return

            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_dir = Path("data/output") / f"run_{stamp}"
            out_dir.mkdir(parents=True, exist_ok=True)

            best = self.algo.best_individual.clone()
            evg_blob = serialize_individual(
                best,
                self.evaluator.width,
                self.evaluator.height,
                bg_color=self.evaluator.mean_bg_color,
                use_zlib=self.cfg.mo_use_zlib,
            )
            (out_dir / "reconstrucao_vetorial.evg").write_bytes(evg_blob)

            hd_img = render_upscaled(
                best,
                self.evaluator.width,
                self.evaluator.height,
                scale=3,
                bg_color=self.evaluator.mean_bg_color,
            )
            hd_path = out_dir / "reconstrucao_hd.png"
            hd_img.save(hd_path)

            save_comparison_panel(
                self.target_pil, hd_img, out_dir / "comparacao_lado_a_lado.png"
            )
            stats = self.algo.record_metrics()
            save_convergence_plot(
                self.algo.history,
                out_dir / "curva_convergencia.png",
                baseline_pct=self.cfg.paper_baseline_pct,
            )
            save_metrics_report(
                stats, self.cfg, out_dir / "metrics_result.txt", algo=self.algo
            )

            extra_lines = f"• reconstrucao_vetorial.evg ({len(evg_blob)} bytes)\n"
            moea_inst = unwrap_moea(self.algo)
            if moea_inst is not None:
                export_pareto_suite(
                    moea_inst,
                    out_dir,
                    baseline_pct=self.cfg.paper_baseline_pct,
                )
                extra_lines += (
                    "• pareto_vs_jpeg_webp.png\n"
                    "• comparacao_codecs_mesmo_tamanho.png\n"
                    "• pareto_front.csv & pareto_codec_report.txt\n"
                )

            messagebox.showinfo(
                "Exportação Concluída",
                f"Arquivos salvos em:\n{out_dir}\n\n"
                f"• reconstrucao_hd.png\n"
                f"• comparacao_lado_a_lado.png\n"
                f"• curva_convergencia.png\n"
                f"{extra_lines}"
                f"• metrics_result.txt ({stats.relative_fitness:.2f}%)",
            )

        def _on_close(self) -> None:
            self._stop_worker()
            self.destroy()

    app = EvolutionStudioApp(config)
    app.mainloop()
