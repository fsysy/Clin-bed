"""
Output MANE Transcript coverage report to HTML and TSV.
"""

import base64
import datetime
import gzip
import io
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl
from jinja2 import Environment, FileSystemLoader


_TEMPLATE_DIR = Path(__file__).resolve().parent / "template"


_TRUNCATE_COLS = {"ncbi_tr"}
_TRUNCATE_MAX_LEN = 30


def _df_to_html_table(df: pl.DataFrame) -> str:
    """Convert polars DataFrame to HTML <table> string.

    Columns in _TRUNCATE_COLS are truncated with full content shown in tooltip on hover.
    """
    if df.is_empty():
        return "<p>No data</p>"

    truncate_idx = {
        i for i, col in enumerate(df.columns) if col in _TRUNCATE_COLS
    }

    header = "".join(f"<th>{col}</th>" for col in df.columns)
    rows_html = ""
    for row in df.iter_rows():
        cells = ""
        for i, val in enumerate(row):
            text = str(val) if val is not None else ""
            if i in truncate_idx and len(text) > _TRUNCATE_MAX_LEN:
                escaped = text.replace('"', '&quot;')
                cells += (
                    f'<td class="truncate-cell" title="{escaped}">'
                    f"{text[:_TRUNCATE_MAX_LEN]}...</td>"
                )
            else:
                cells += f"<td>{val}</td>"
        rows_html += f"<tr>{cells}</tr>\n"

    return f"<table><thead><tr>{header}</tr></thead><tbody>{rows_html}</tbody></table>"


def _make_gene_coverage_chart(gene_df: pl.DataFrame) -> str:
    """
    Return gene-level CDS coverage distribution histogram as base64 PNG.

    Args:
        gene_df: Per-gene stats DataFrame with coverage_pct column.

    Returns:
        Base64-encoded PNG string.
    """
    if gene_df.is_empty():
        return ""

    pcts = gene_df["coverage_pct"].to_list()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(pcts, bins=20, color="#0056b3", edgecolor="white", range=(0, 100))
    ax.set_xlabel("Gene CDS Coverage (%)")
    ax.set_ylabel("Number of Genes")
    ax.set_title("Distribution of Gene-level CDS Coverage")
    ax.set_xlim(0, 105)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def _make_tag_distribution_chart(tag_df: pl.DataFrame) -> str:
    """
    Return transcript selection tag gene-count pie chart as base64 PNG.

    Excludes 0% items; pie slices show percent only; tag names in separate legend.

    Args:
        tag_df: DataFrame with top_tag, gene_count columns.

    Returns:
        Base64-encoded PNG string.
    """
    if tag_df.is_empty():
        return ""

    nonzero = tag_df.filter(pl.col("gene_count") > 0)
    if nonzero.is_empty():
        return ""

    labels = nonzero["top_tag"].to_list()
    counts = nonzero["gene_count"].to_list()
    pcts = nonzero["pct"].to_list()

    color_map = {
        "MANE_Select": "#28a745",
        "MANE_Plus_Clinical": "#17a2b8",
        "Ensembl_canonical": "#ffc107",
        "appris_principal_1": "#fd7e14",
    }
    colors = [color_map.get(label, "#6c757d") for label in labels]

    legend_labels = [f"{lab} ({cnt:,}, {pct:.1f}%)" for lab, cnt, pct in zip(labels, counts, pcts)]

    fig, ax = plt.subplots(figsize=(8, 5))
    wedges, texts, autotexts = ax.pie(
        counts,
        labels=None,
        autopct="%1.1f%%",
        colors=colors,
        startangle=90,
        pctdistance=0.75,
    )
    for text in autotexts:
        text.set_fontsize(9)
    ax.legend(
        wedges,
        legend_labels,
        title="Tag",
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        fontsize=9,
    )
    ax.set_title("Representative Transcript Tag Distribution")

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def _make_chromosome_chart(chrom_df: pl.DataFrame) -> str:
    """
    Return chromosome-level CDS coverage bar chart as base64 PNG.

    Args:
        chrom_df: DataFrame with chrom, coverage_pct columns.

    Returns:
        Base64-encoded PNG string.
    """
    if chrom_df.is_empty():
        return ""

    chroms = chrom_df["chrom"].to_list()
    pcts = chrom_df["coverage_pct"].to_list()

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(range(len(chroms)), pcts, color="#0056b3", edgecolor="white")
    ax.set_xticks(range(len(chroms)))
    ax.set_xticklabels(chroms, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("CDS Coverage (%)")
    ax.set_title("Chromosome-level MANE CDS Coverage")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)

    for bar, pct in zip(bars, pcts):
        if pct > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1,
                f"{pct:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def _make_repeat_types_chart(gap_analysis_df: pl.DataFrame) -> str:
    """
    Return repeat sequence type distribution pie chart for gap overlaps as base64 PNG.

    Parses repeat_types column (comma-separated) and aggregates by category. Excludes "-" rows.

    Args:
        gap_analysis_df: Gap analysis DataFrame with repeat_types column.

    Returns:
        Base64-encoded PNG string; empty string if no data.
    """
    if "repeat_types" not in gap_analysis_df.columns or gap_analysis_df.is_empty():
        return ""

    type_counts: dict[str, int] = {}
    for val in gap_analysis_df["repeat_types"].to_list():
        if not val or val == "-":
            continue
        for t in str(val).split(","):
            t = t.strip()
            if t:
                type_counts[t] = type_counts.get(t, 0) + 1

    if not type_counts:
        return ""

    labels = list(type_counts.keys())
    counts = list(type_counts.values())

    color_map = {
        "SINE": "#28a745",
        "LINE": "#0056b3",
        "LTR/DNA": "#fd7e14",
        "Simple_repeat/Low_complexity": "#ffc107",
        "Other": "#6c757d",
    }
    colors = [color_map.get(label, "#adb5bd") for label in labels]
    legend_labels = [f"{lab} ({cnt:,})" for lab, cnt in zip(labels, counts)]

    fig, ax = plt.subplots(figsize=(8, 5))
    wedges, _, autotexts = ax.pie(
        counts,
        labels=None,
        autopct="%1.1f%%",
        colors=colors,
        startangle=90,
        pctdistance=0.75,
    )
    for text in autotexts:
        text.set_fontsize(9)
    ax.legend(
        wedges,
        legend_labels,
        title="Repeat Type",
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        fontsize=9,
    )
    ax.set_title("Repeat Type Distribution in Gap Regions")

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def _make_gap_gc_histogram(gap_analysis_df: pl.DataFrame) -> str:
    """
    Return GC content distribution histogram for gap regions as base64 PNG.

    Args:
        gap_analysis_df: Gap analysis DataFrame with gc_pct column.

    Returns:
        Base64-encoded PNG string; empty string if no data.
    """
    if "gc_pct" not in gap_analysis_df.columns or gap_analysis_df.is_empty():
        return ""

    gc_values = [v for v in gap_analysis_df["gc_pct"].to_list() if v is not None]
    if not gc_values:
        return ""

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(gc_values, bins=20, color="#dc3545", edgecolor="white", range=(0, 100))
    ax.axvspan(0, 25, alpha=0.08, color="blue", label="AT-rich (<25%)")
    ax.axvspan(65, 100, alpha=0.08, color="red", label="GC-rich (>65%)")
    ax.set_xlabel("GC Content (%)")
    ax.set_ylabel("Gap CDS count")
    ax.set_title("GC Content Distribution of Gap Regions")
    ax.set_xlim(0, 100)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def _compute_gap_summary(gap_analysis_df: pl.DataFrame) -> dict[str, Any]:
    """
    Compute gap analysis summary statistics.

    Args:
        gap_analysis_df: Gap analysis DataFrame.

    Returns:
        Dict with total_gaps, repeat_gaps, repeat_gap_pct, high_gc_gaps, low_gc_gaps.
    """
    total = len(gap_analysis_df)
    if total == 0:
        return {
            "total_gaps": 0, "repeat_gaps": 0, "repeat_gap_pct": 0.0,
            "high_gc_gaps": 0, "low_gc_gaps": 0,
        }

    repeat_gaps = 0
    if "repeat_fraction" in gap_analysis_df.columns:
        repeat_gaps = gap_analysis_df.filter(
            pl.col("repeat_fraction").is_not_null() & (pl.col("repeat_fraction") > 0)
        ).height

    high_gc = 0
    low_gc = 0
    if "gc_pct" in gap_analysis_df.columns:
        high_gc = gap_analysis_df.filter(
            pl.col("gc_pct").is_not_null() & (pl.col("gc_pct") >= 65.0)
        ).height
        low_gc = gap_analysis_df.filter(
            pl.col("gc_pct").is_not_null() & (pl.col("gc_pct") < 25.0)
        ).height

    return {
        "total_gaps": total,
        "repeat_gaps": repeat_gaps,
        "repeat_gap_pct": round(repeat_gaps / total * 100, 1) if total > 0 else 0.0,
        "high_gc_gaps": high_gc,
        "low_gc_gaps": low_gc,
    }


def _extract_bed_features_for_locus(
    user_bed_path: Path, chrom: str, start: int, end: int
) -> list[dict]:
    """Return user BED intervals overlapping [start, end] on chrom as igv.js feature dicts."""
    features: list[dict] = []
    open_fn = gzip.open if str(user_bed_path).endswith(".gz") else open
    try:
        with open_fn(user_bed_path, "rt") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith(("#", "track", "browser")):
                    continue
                fields = line.split("\t")
                if len(fields) < 3:
                    continue
                fchrom = fields[0]
                if fchrom.startswith("chr") != chrom.startswith("chr"):
                    fchrom = f"chr{fchrom}" if chrom.startswith("chr") else fchrom[3:]
                if fchrom != chrom:
                    continue
                fstart, fend = int(fields[1]), int(fields[2])
                if fend < start or fstart > end:
                    continue
                name = fields[3].replace("_", " ")[:50] if len(fields) > 3 else f"{fchrom}:{fstart}-{fend}"
                features.append({"chr": chrom, "start": fstart, "end": fend, "name": name})
    except Exception:
        pass
    return features


def _prepare_igv_loci(
    gap_analysis_df: pl.DataFrame,
    representative_cds_df: pl.DataFrame,
    user_bed_path: Path,
    genome_build: str,
    flanking: int = 2000,
) -> list[dict]:
    """
    Select up to 2 representative gap loci for inline IGV.js visualization.

    Returns one partially-covered locus (0 < fraction < 1) and one fully-uncovered
    locus (fraction == 0), preferring larger CDS for cleaner visualization.
    """
    if gap_analysis_df is None or gap_analysis_df.is_empty():
        return []
    if representative_cds_df is None or representative_cds_df.is_empty():
        return []

    genome_id = "hg19" if genome_build.lower() == "grch37" else "hg38"
    loci: list[dict] = []

    candidates = [
        ("Partially covered", gap_analysis_df.filter(
            (pl.col("fraction") > 0.0) & (pl.col("fraction") < 1.0)
        )),
        ("Uncovered", gap_analysis_df.filter(pl.col("fraction") == 0.0)),
    ]

    for label_prefix, df in candidates:
        if df.is_empty():
            continue
        row = (
            df.with_columns((pl.col("end") - pl.col("start")).alias("_len"))
            .sort("_len", descending=True)
            .row(0, named=True)
        )
        chrom = row["seqname"]
        cds_start, cds_end = row["start"], row["end"]
        gene = row["gene_name"]
        gene_col = "gene_id" if "gene_id" in gap_analysis_df.columns and "gene_id" in representative_cds_df.columns else "gene_name"
        gene_key = row[gene_col]
        fraction = row["fraction"]

        win_start = max(0, cds_start - flanking)
        win_end = cds_end + flanking

        # Collect all CDS for this gene, color by coverage
        gene_cds = representative_cds_df.filter(pl.col(gene_col) == gene_key)
        cds_features = []
        for r in gene_cds.iter_rows(named=True):
            frac = r.get("fraction", 1.0)
            color = "#dc3545" if frac < 1.0 else "#0056b3"
            cds_features.append({
                "chr": r["seqname"], "start": r["start"], "end": r["end"],
                "name": f"{gene} ({frac*100:.0f}%)", "color": color,
            })

        bed_features = _extract_bed_features_for_locus(user_bed_path, chrom, win_start, win_end)

        pct_str = f"{fraction*100:.1f}%" if fraction > 0 else "0%"
        loci.append({
            "label": f"{label_prefix}: {gene}  —  CDS coverage {pct_str}",
            "locus": f"{chrom}:{win_start}-{win_end}",
            "genome_id": genome_id,
            "cds_features": cds_features,
            "bed_features": bed_features,
        })
        if len(loci) >= 2:
            break

    return loci


def render_mane_html_report(
    summary: dict[str, Any],
    gene_df: pl.DataFrame,
    tag_df: pl.DataFrame,
    chrom_df: pl.DataFrame,
    uncovered_genes_df: pl.DataFrame,
    bed_filename: str,
    genome_build: str,
    output_path: str | Path,
    gap_analysis_df: pl.DataFrame | None = None,
    padding_summary: dict[str, Any] | None = None,
    padding_interp: dict[str, str] | None = None,
    padding_chart_base64: str = "",
    clinical_plus_summary: dict[str, Any] | None = None,
    clinical_plus_gene_df: pl.DataFrame | None = None,
    clinical_plus_comparison_df: pl.DataFrame | None = None,
    representative_cds_df: pl.DataFrame | None = None,
    user_bed_path: str | Path | None = None,
    probe_detection: dict | None = None,
    metadata: dict[str, Any] | None = None,
    selection_candidates_df: pl.DataFrame | None = None,
    fallback_summary: dict[str, dict[str, Any]] | None = None,
) -> None:
    """
    Render MANE coverage HTML report and save to file.

    Args:
        summary: Result of compute_mane_summary().
        gene_df: Result of compute_gene_coverage().
        tag_df: Result of compute_tag_distribution().
        chrom_df: Result of compute_chromosome_coverage().
        uncovered_genes_df: Result of compute_uncovered_gene_list().
        bed_filename: User BED file name.
        genome_build: "grch37" or "grch38".
        output_path: HTML output path.
        gap_analysis_df: Gap CDS DataFrame with gc_pct, repeat_* columns (omit section if None).
        padding_summary: Result of summarize_padding() (omit section if None).
        padding_interp: Result of interpret_padding() (omit section if None).
        padding_chart_base64: Padding histogram base64 PNG.
        clinical_plus_summary: Clinical Plus summary stats (omit section if None).
        clinical_plus_gene_df: Per-gene Clinical Plus coverage table.
        clinical_plus_comparison_df: Select vs Plus comparison table.
        metadata: Reproducibility metadata for the reference and metric.
        selection_candidates_df: Candidate transcript table.
        fallback_summary: Summary for canonical and unresolved classes.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    import json as _json
    env = Environment(loader=FileSystemLoader(str(_TEMPLATE_DIR)))
    env.filters["tojson"] = lambda v, **kw: _json.dumps(v, **kw)
    template = env.get_template("mane_report.html")

    display_gene_df = gene_df.select([
        c for c in [
            "gene_name", "transcript_id", "ncbi_tr", "top_tag",
            "total_cds", "covered_cds", "uncovered_cds", "coverage_pct",
            "total_bp", "covered_bp", "bp_coverage_pct",
        ]
        if c in gene_df.columns
    ])

    gap_df = gap_analysis_df if gap_analysis_df is not None else pl.DataFrame()
    gap_summary = _compute_gap_summary(gap_df)
    gap_gc_chart_base64 = _make_gap_gc_histogram(gap_df)
    repeat_chart_base64 = _make_repeat_types_chart(gap_df)

    gap_display_cols = [
        "seqname", "start", "end", "gene_name", "fraction",
        "gc_pct", "gc_label", "repeat_overlap_bp", "repeat_fraction", "repeat_types",
    ]
    gap_display_df = gap_df.select([c for c in gap_display_cols if c in gap_df.columns]) \
        if not gap_df.is_empty() else pl.DataFrame()

    igv_loci: list[dict] = []
    if representative_cds_df is not None and user_bed_path is not None and not gap_df.is_empty():
        igv_loci = _prepare_igv_loci(
            gap_df, representative_cds_df, Path(user_bed_path), genome_build
        )

    html = template.render(
        date=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        bed_filename=bed_filename,
        genome_build=genome_build.upper(),
        feature_label=(metadata or {}).get("feature", "CDS"),
        total_genes=f"{summary['total_genes']:,}",
        covered_genes=f"{summary['covered_genes']:,}",
        uncovered_genes=f"{summary['uncovered_genes']:,}",
        gene_coverage_pct=f"{summary['gene_coverage_pct']:.2f}",
        genes_with_any_cds_covered=f"{summary.get('genes_with_any_cds_covered', summary['covered_genes']):,}",
        genes_with_all_cds_complete=f"{summary.get('genes_with_all_cds_complete', 0):,}",
        transcripts_with_all_cds_complete=f"{summary.get('transcripts_with_all_cds_complete', 0):,}",
        partially_covered_genes=f"{summary.get('partially_covered_genes', 0):,}",
        completely_uncovered_genes=f"{summary.get('completely_uncovered_genes', summary['uncovered_genes']):,}",
        total_cds=f"{summary['total_cds']:,}",
        covered_cds=f"{summary['covered_cds']:,}",
        uncovered_cds=f"{summary['uncovered_cds']:,}",
        cds_coverage_pct=f"{summary['cds_coverage_pct']:.2f}",
        total_bp=f"{summary.get('total_bp', 0):,}",
        covered_bp=f"{summary.get('covered_bp', 0):,}",
        bp_coverage_pct=f"{summary.get('bp_coverage_pct', 0.0):.2f}",
        gene_chart_base64=_make_gene_coverage_chart(gene_df),
        tag_chart_base64=_make_tag_distribution_chart(tag_df),
        chrom_chart_base64=_make_chromosome_chart(chrom_df),
        tag_table_html=_df_to_html_table(tag_df),
        gene_table_html=_df_to_html_table(display_gene_df),
        uncovered_table_html=_df_to_html_table(uncovered_genes_df),
        gap_summary=gap_summary,
        gap_gc_chart_base64=gap_gc_chart_base64,
        repeat_chart_base64=repeat_chart_base64,
        gap_table_html=_df_to_html_table(gap_display_df),
        padding_summary=padding_summary or {},
        padding_interp=padding_interp or {},
        padding_chart_base64=padding_chart_base64,
        clinical_plus_summary=clinical_plus_summary or {},
        clinical_plus_gene_table_html=_df_to_html_table(clinical_plus_gene_df) if clinical_plus_gene_df is not None and not clinical_plus_gene_df.is_empty() else "",
        clinical_plus_comparison_table_html=_df_to_html_table(clinical_plus_comparison_df) if clinical_plus_comparison_df is not None and not clinical_plus_comparison_df.is_empty() else "",
        igv_loci=igv_loci,
        probe_detection=probe_detection or {"level": "none", "gap_pct": 0.0, "is_probe": False},
        metadata=metadata or {},
        selection_candidates_table_html=_df_to_html_table(selection_candidates_df) if selection_candidates_df is not None else "",
        fallback_summary=fallback_summary or {},
    )

    output_path.write_text(html, encoding="utf-8")


def export_mane_tsv(
    representative_cds_df: pl.DataFrame,
    output_path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    """
    Export representative transcript CDS-level coverage detail to TSV.

    Args:
        representative_cds_df: Representative transcript CDS DataFrame.
        output_path: TSV output path.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    export_cols = [
        c for c in [
            "seqname", "start", "end", "gene_name", "gene_id",
            "transcript_id", "ncbi_tr", "top_tag", "top_rank",
            "covered_bp", "total_len", "fraction", "covered",
        ]
        if c in representative_cds_df.columns
    ]
    export_df = representative_cds_df.select(export_cols)

    if "ncbi_tr" in export_df.columns:
        export_df = export_df.with_columns(
            pl.col("ncbi_tr").list.join(",").alias("ncbi_tr")
        )

    if metadata:
        export_df = export_df.with_columns([
            pl.lit(str(value)).alias(f"metadata_{key}")
            for key, value in metadata.items()
            if not isinstance(value, (dict, list))
        ])

    export_df.write_csv(output_path, separator="\t")
