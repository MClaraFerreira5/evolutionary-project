from __future__ import annotations

import csv
from pathlib import Path
from PIL import Image

from src.algorithms.multiobjective import MultiObjectiveEvolution, ParetoEntry
from src.engine.compression import (
    RasterCodecBenchmark,
    deserialize_individual,
    serialize_individual,
)
from src.engine.renderer import render_upscaled


def save_pareto_vs_codecs_plot(
    moea: MultiObjectiveEvolution,
    benchmark: RasterCodecBenchmark,
    output_path: str | Path,
    baseline_pct: float = 91.54,
) -> Path | None:
    """Salva o gráfico duplo científico:
      1. Taxa-Distorção (Bytes x PSNR dB): Fronteira de Pareto (.evg) vs JPEG vs WebP
      2. Trade-off Estrutural (Nº de Formas Ativas x Relative Fitness %)
    """
    front = moea.get_pareto_front()
    if not front:
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    knee = moea.get_knee_solution()

    evg_bytes = [e.evg_bytes for e in front]
    evg_psnr = [e.psnr_db for e in front]
    evg_shapes = [e.active_shapes for e in front]
    evg_rel = [e.relative_fitness for e in front]

    max_evg_b = max(evg_bytes)
    min_jpeg_b = (
        min(pt.byte_size for pt in benchmark.jpeg_curve)
        if benchmark.jpeg_curve
        else max_evg_b
    )
    x_max_view = max(max_evg_b * 1.35, min_jpeg_b * 1.30, 600.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=160)

    # Subplot 1: Rate-Distortion em Bytes vs PSNR (dB)
    ax1.plot(
        evg_bytes,
        evg_psnr,
        color="#2563eb",
        marker="o",
        markersize=4.5,
        linewidth=2.2,
        label="Fronteira Pareto Vetorial (.evg)",
        zorder=4,
    )

    if benchmark.jpeg_curve:
        j_pts = [pt for pt in benchmark.jpeg_curve if pt.byte_size <= x_max_view * 1.15]
        if not j_pts:
            j_pts = benchmark.jpeg_curve[:5]
        ax1.plot(
            [pt.byte_size for pt in j_pts],
            [pt.psnr_db for pt in j_pts],
            color="#dc2626",
            linestyle="--",
            marker="s",
            markersize=3.5,
            linewidth=1.8,
            label="JPEG (q=1..98)",
            zorder=3,
        )

    if benchmark.webp_curve:
        w_pts = [pt for pt in benchmark.webp_curve if pt.byte_size <= x_max_view * 1.15]
        if not w_pts:
            w_pts = benchmark.webp_curve[:5]
        ax1.plot(
            [pt.byte_size for pt in w_pts],
            [pt.psnr_db for pt in w_pts],
            color="#059669",
            linestyle="-.",
            marker="^",
            markersize=3.8,
            linewidth=1.8,
            label="WebP (q=1..98)",
            zorder=3,
        )

    ax1.scatter(
        [knee.evg_bytes],
        [knee.psnr_db],
        color="#f59e0b",
        edgecolors="#111827",
        s=115,
        marker="*",
        zorder=6,
        label=f"Joelho ({knee.evg_bytes}B, {knee.active_shapes} formas)",
    )

    ax1.set_xlim(0, x_max_view)
    ax1.set_title("Taxa-Distorção — Vetorial (.evg) vs. JPEG & WebP")
    ax1.set_xlabel("Tamanho do Arquivo (Bytes)")
    ax1.set_ylabel("PSNR (dB)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8.8)

    # Subplot 2: Formas Ativas vs Relative Fitness (%)
    ax2.plot(
        evg_shapes,
        evg_rel,
        color="#7c3aed",
        marker="o",
        markersize=4.5,
        linewidth=2.2,
        label="Fronteira de Pareto (Qualidade × Formas)",
    )
    ax2.scatter(
        [knee.active_shapes],
        [knee.relative_fitness],
        color="#f59e0b",
        edgecolors="#111827",
        s=115,
        marker="*",
        zorder=6,
        label=f"Joelho ({knee.relative_fitness:.2f}% @ {knee.active_shapes} formas)",
    )
    ax2.axhline(
        baseline_pct,
        color="#dc2626",
        linestyle="--",
        linewidth=1.4,
        label=f"Artigo Base ({baseline_pct:.2f}%)",
    )
    ax2.set_title("Fronteira de Pareto — Similaridade (%) × Nº de Formas")
    ax2.set_xlabel("Número de Primitivas Geométricas Ativas")
    ax2.set_ylabel("Relative Fitness / Similaridade (%)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8.8)

    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def save_same_budget_visual_panel(
    moea: MultiObjectiveEvolution,
    benchmark: RasterCodecBenchmark,
    output_path: str | Path,
) -> Path | None:
    """Gera painel visual comparando Alvo | Evolucionário Vetorial (.evg 3x) | JPEG | WebP
    exatamente nos mesmos orçamentos de bytes (Compacto, Joelho e Alta Fidelidade).
    """
    reps = moea.get_representative_solutions()
    if not reps:
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    n_rows = len(reps)
    n_cols = 4 if benchmark.has_webp else 3
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(3.5 * n_cols, 3.6 * n_rows),
        dpi=160,
        squeeze=False,
    )

    w, h = moea.evaluator.width, moea.evaluator.height
    bg = moea.evaluator.mean_bg_color
    target_disp = benchmark.target_pil.resize((w * 3, h * 3), Image.Resampling.NEAREST)

    for r_idx, (label, entry) in enumerate(reps):
        blob = serialize_individual(
            entry.individual, w, h, bg_color=bg, use_zlib=moea.use_zlib
        )
        dec_ind, _, _, _ = deserialize_individual(blob)
        vec_hd = render_upscaled(dec_ind, w, h, scale=3, bg_color=bg)

        # Coluna 0: Alvo
        ax0 = axes[r_idx][0]
        ax0.imshow(target_disp)
        ax0.set_title(
            f"[{label}]\nAlvo Original ({w}×{h})",
            fontsize=9.5,
            fontweight="bold",
        )
        ax0.axis("off")

        # Coluna 1: Vetorial Evolucionário (.evg)
        ax1 = axes[r_idx][1]
        ax1.imshow(vec_hd)
        ax1.set_title(
            f"Vetorial .evg: {len(blob)} B ({entry.active_shapes} formas)\n"
            f"PSNR: {entry.psnr_db:.2f} dB | Sim: {entry.relative_fitness:.2f}%",
            fontsize=9.2,
            color="#1d4ed8",
            fontweight="bold",
        )
        ax1.axis("off")

        # Coluna 2: JPEG no mesmo orçamento
        ax2 = axes[r_idx][2]
        j_pt = benchmark.match_budget("JPEG", len(blob))
        if j_pt is not None:
            j_img = j_pt.decode_pil().resize((w * 3, h * 3), Image.Resampling.NEAREST)
            ax2.imshow(j_img)
            tag = "" if j_pt.within_budget else " [mín>orç.]"
            ax2.set_title(
                f"JPEG (q={j_pt.quality}): {j_pt.byte_size} B{tag}\n"
                f"PSNR: {j_pt.psnr_db:.2f} dB | Sim: {j_pt.relative_fitness:.2f}%",
                fontsize=9.2,
                color="#b91c1c",
            )
        ax2.axis("off")

        # Coluna 3: WebP no mesmo orçamento
        if n_cols == 4:
            ax3 = axes[r_idx][3]
            w_pt = benchmark.match_budget("WEBP", len(blob))
            if w_pt is not None:
                w_img = w_pt.decode_pil().resize(
                    (w * 3, h * 3), Image.Resampling.NEAREST
                )
                ax3.imshow(w_img)
                tag = "" if w_pt.within_budget else " [mín>orç.]"
                ax3.set_title(
                    f"WebP (q={w_pt.quality}): {w_pt.byte_size} B{tag}\n"
                    f"PSNR: {w_pt.psnr_db:.2f} dB | Sim: {w_pt.relative_fitness:.2f}%",
                    fontsize=9.2,
                    color="#047857",
                )
            ax3.axis("off")

    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def export_pareto_suite(
    moea: MultiObjectiveEvolution,
    output_dir: str | Path,
    baseline_pct: float = 91.54,
) -> dict[str, Path]:
    """Exporta todos os artefatos científicos do estudo Multiobjetivo vs. JPEG/WebP."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    front = moea.get_pareto_front()
    if not front:
        return saved

    benchmark = RasterCodecBenchmark(moea.evaluator)

    plot_path = save_pareto_vs_codecs_plot(
        moea,
        benchmark,
        out_dir / "pareto_vs_jpeg_webp.png",
        baseline_pct=baseline_pct,
    )
    if plot_path is not None:
        saved["pareto_plot"] = plot_path

    panel_path = save_same_budget_visual_panel(
        moea,
        benchmark,
        out_dir / "comparacao_codecs_mesmo_tamanho.png",
    )
    if panel_path is not None:
        saved["codec_panel"] = panel_path

    # Exporta CSV completo da Fronteira de Pareto
    csv_path = out_dir / "pareto_front.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "active_shapes",
                "evg_bytes",
                "raw_bytes",
                "evg_psnr_db",
                "evg_relative_fitness_pct",
                "guided_loss",
                "jpeg_bytes",
                "jpeg_quality",
                "jpeg_within_budget",
                "jpeg_psnr_db",
                "jpeg_relative_fitness_pct",
                "delta_psnr_vs_jpeg",
                "webp_bytes",
                "webp_quality",
                "webp_within_budget",
                "webp_psnr_db",
                "webp_relative_fitness_pct",
                "delta_psnr_vs_webp",
            ]
        )
        for entry in front:
            j_pt = benchmark.match_budget("JPEG", entry.evg_bytes)
            w_pt = benchmark.match_budget("WEBP", entry.evg_bytes)
            writer.writerow(
                [
                    entry.active_shapes,
                    entry.evg_bytes,
                    entry.raw_bytes,
                    f"{entry.psnr_db:.4f}",
                    f"{entry.relative_fitness:.4f}",
                    f"{entry.f1_loss:.4f}",
                    j_pt.byte_size if j_pt else "",
                    j_pt.quality if j_pt else "",
                    j_pt.within_budget if j_pt else "",
                    f"{j_pt.psnr_db:.4f}" if j_pt else "",
                    f"{j_pt.relative_fitness:.4f}" if j_pt else "",
                    f"{(entry.psnr_db - j_pt.psnr_db):+.4f}" if j_pt else "",
                    w_pt.byte_size if w_pt else "",
                    w_pt.quality if w_pt else "",
                    w_pt.within_budget if w_pt else "",
                    f"{w_pt.psnr_db:.4f}" if w_pt else "",
                    f"{w_pt.relative_fitness:.4f}" if w_pt else "",
                    f"{(entry.psnr_db - w_pt.psnr_db):+.4f}" if w_pt else "",
                ]
            )
    saved["pareto_csv"] = csv_path

    # Salva binários reais em disco (.evg, .jpg, .webp) para o Ponto de Joelho
    knee = moea.get_knee_solution()
    knee_blob = serialize_individual(
        knee.individual,
        moea.evaluator.width,
        moea.evaluator.height,
        bg_color=moea.evaluator.mean_bg_color,
        use_zlib=moea.use_zlib,
    )
    knee_evg_path = out_dir / "solucao_joelho.evg"
    knee_evg_path.write_bytes(knee_blob)
    saved["knee_evg"] = knee_evg_path

    j_knee = benchmark.match_budget("JPEG", len(knee_blob))
    if j_knee is not None:
        j_path = out_dir / "jpeg_orcamento_joelho.jpg"
        j_path.write_bytes(j_knee.encoded_bytes)
        saved["knee_jpg"] = j_path

    w_knee = benchmark.match_budget("WEBP", len(knee_blob))
    if w_knee is not None:
        w_path = out_dir / "webp_orcamento_joelho.webp"
        w_path.write_bytes(w_knee.encoded_bytes)
        saved["knee_webp"] = w_path

    # Relatório textual resumido
    report_path = out_dir / "pareto_codec_report.txt"
    lines = [
        "=== ESTUDO MULTIOBJETIVO (QUALIDADE x BYTES/FORMAS) vs. JPEG & WEBP ===",
        f"Objetivo de Complexidade (f2) = {moea.complexity_metric}",
        f"Total de Soluções Não-Dominadas = {len(front)}",
        f"Faixa de Formas Ativas = {front[0].active_shapes} .. {front[-1].active_shapes}",
        f"Faixa de Bytes (.evg) = {front[0].evg_bytes} B .. {front[-1].evg_bytes} B",
        (
            f"Menor JPEG Possível (q=1) = {benchmark.jpeg_curve[0].byte_size} B "
            f"(PSNR: {benchmark.jpeg_curve[0].psnr_db:.2f} dB)"
            if benchmark.jpeg_curve
            else "JPEG indisponível"
        ),
        (
            f"Menor WebP Possível (q=1) = {benchmark.webp_curve[0].byte_size} B "
            f"(PSNR: {benchmark.webp_curve[0].psnr_db:.2f} dB)"
            if benchmark.webp_curve
            else "WebP indisponível"
        ),
        "",
        "--- Pontos Representativos da Fronteira ---",
    ]
    for label, entry in moea.get_representative_solutions():
        jp = benchmark.match_budget("JPEG", entry.evg_bytes)
        wp = benchmark.match_budget("WEBP", entry.evg_bytes)
        j_str = (
            f"JPEG: {jp.byte_size}B (q={jp.quality}{'' if jp.within_budget else ', min>orc'}) "
            f"PSNR={jp.psnr_db:.2f}dB (Δ={entry.psnr_db - jp.psnr_db:+.2f}dB)"
            if jp
            else "JPEG: N/A"
        )
        w_str = (
            f"WebP: {wp.byte_size}B (q={wp.quality}{'' if wp.within_budget else ', min>orc'}) "
            f"PSNR={wp.psnr_db:.2f}dB (Δ={entry.psnr_db - wp.psnr_db:+.2f}dB)"
            if wp
            else "WebP: N/A"
        )
        lines.append(
            f"[{label}] .evg={entry.evg_bytes}B ({entry.active_shapes} formas) | "
            f"PSNR={entry.psnr_db:.2f}dB | Sim={entry.relative_fitness:.2f}% || {j_str} || {w_str}"
        )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    saved["pareto_report"] = report_path
    return saved
