# Clin-bed

Clin-bed compares genomic intervals in a panel BED file with reference transcript
features and clinically annotated variant coordinates. It reports missing regions
at the gene, transcript, exon/CDS, and variant levels through a command-line
interface and a browser dashboard.

The software supports MANE Select and MANE Plus Clinical transcripts, ClinVar
pathogenic/likely pathogenic variants, ACMG secondary findings gene sets, and
comparisons between panels. Integrated reports include an Excel summary and BED
downloads for reviewing or reconstructing target regions.

## Installation

Requirements:

- Python 3.12 or later.
- [uv](https://docs.astral.sh/uv/) for the locked installation below, or pip.
- [bedtools](https://bedtools.readthedocs.io/) available on `PATH`.
- Sufficient disk space for the selected reference annotations and, if used,
  reference FASTA files. The complete set of references can occupy tens of GB.

```bash
git clone https://github.com/fsysy/Clin-bed.git
cd Clin-bed
uv sync --frozen
bedtools --version
```

For a pip installation:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

The uv installation uses `uv.lock`; pip resolves compatible dependency versions
from `pyproject.toml`. The optional `legacy-convert` extra provides `gffutils` for
older annotation-conversion utilities and is not required for the main reports.

## Reference data

Run commands from the project root. `config.toml` defines the reference files,
download URLs, filter settings, and relative output paths.

```bash
uv run download
```

This command checks all configured datasets and downloads those with a URL.
Files without a URL are reported for manual preparation. Existing files with a
configured SHA-256 are checked before reuse; files without a configured checksum
are reused if present. Reference datasets are not included in this repository.

For an analysis of one genome assembly, obtain the corresponding files listed in
`config.toml`:

| Reference | Purpose |
| --- | --- |
| GENCODE GTF | Transcript nomination and exon/CDS intervals |
| GENCODE RefSeq metadata | Mapping Ensembl and RefSeq transcript accessions |
| HGNC complete set | Resolving unambiguous previous gene symbols and aliases |
| ClinVar VCF | Pathogenic/likely pathogenic variant records |
| Reference FASTA and index | Sequence-based analysis and chromosome lengths for reference padding |
| RepeatMasker BED | Repeat annotations for missing regions |

The supplied configuration uses GENCODE release 48, MANE release 1.5 resources,
and the February 1, 2026 ClinVar snapshot, with GRCh38 and GRCh37 entries. Use a
BED file and references from the same genome assembly. The GRCh37 GENCODE entry
is the corresponding mapped annotation, not a request to lift over the input BED.

RepeatMasker BED files can be exported from the UCSC Table Browser using the
`rmsk` track for the relevant assembly. Save them at the paths in `config.toml`.
Panel BEDs can be supplied directly; `uv run fetch_panels` also retrieves the
configured UCSC panel tracks. The tracked source/terms index is in
[DATA_SOURCES.md](DATA_SOURCES.md).

## Quick start

Create an integrated report with a 50% primary-transcript gene-selection
threshold and 20-bp ClinVar reference flanks:

```bash
uv run integrated_report \
  --bed /path/to/panel.GRCh38.bed \
  --genome-build grch38 \
  --feature CDS \
  --exon-cover-pct 0.5 \
  --padding 20 \
  --output-dir output/panel_integrated
```

Open `output/panel_integrated/integrated_coverage_report.html` in a browser.
Use a new output directory when changing inputs or analysis parameters; report
metadata records the conditions used to create the outputs.

## Analysis definitions

**Gene selection.** The primary transcript is nominated using annotation
priority: MANE Select, then MANE Plus Clinical, Ensembl canonical, and APPRIS
principal 1. Unresolved nominations are not used to define a primary denominator.
A gene is selected when its original BED overlap reaches the requested fraction
of the primary transcript's feature-union length. The default threshold is 0.5;
`--exon-cover-pct` takes a fraction from 0 to 1. CDS and full-exon analyses apply
this selection to their respective features.

**Transcript completeness.** Original BED intervals are compared with unpadded
reference features. A complete feature has every reference base included. CDS
references include the annotation's stop-codon bases. Full-exon analysis includes
UTRs. Additional MANE Plus Clinical transcripts are evaluated within the selected
genes, without changing primary-transcript gene selection.

**ClinVar inclusion.** The evaluation reference contains selected primary CDS
features and additional MANE Plus Clinical CDS features from the same selected
genes. `--padding` extends the reference boundaries on both sides; it does not
extend the original BED. The command-line default is 0 bp; specify `--padding 20`
for 20-bp flanks. Combined regions are the union of the original BED and this
reference. Eligible records are restricted to selected genes and counted once
per parsed ALT record. A record is included when at least one base of its VCF
reference span overlaps an evaluated interval.

When an integrated report uses `--feature exon`, the corresponding full-exon
features define its evaluation reference instead. The study's main ClinVar
analysis uses CDS mode.

The Broad set includes the accepted single-submitter, concordant
multiple-submitter, expert-panel, and practice-guideline review statuses. The
Strict set excludes single-submitter records. The default maximum literal
REF/ALT length is 20 bp. The accepted clinical-significance values are explicitly
listed in `config.toml`, including the listed low-penetrance pathogenic terms;
conflicting classifications, risk-allele terms, and symbolic alleles are excluded.

The application records these policies under analysis-flow version
`gene-scope-raw-feature-clinvar-reference-v2`.

**Integrated classification.** Gene labels are `High Risk`, `Variant Gap`,
`CDS Gap`, `OK`, and `No Data`. The optional composite panel score combines Broad
ClinVar inclusion, CDS-feature completeness, and CDS base inclusion using the
weights in `config.toml`. BED-coordinate inclusion and these descriptive scores
are useful for reviewing target definitions; sequencing depth and variant-calling
performance require sequencing data.

## Command-line reports

| Command | Output |
| --- | --- |
| `report` | ClinVar inclusion report and variant-level tables |
| `mane_report` | Transcript-feature completeness and missing-region analysis |
| `integrated_report` | Combined gene-level report, Excel summary, and BED exports |
| `acmg_report` | Integrated assessment for a configured ACMG secondary findings list |
| `compare` | Comparison of two or three supplied BED files |
| `batch_report` | Benchmarking of panel entries in `config.toml` |
| `webapp` | Browser interface and REST API |
| `download` | Download/check configured reference datasets |
| `fetch_panels` | Retrieve configured UCSC BED tracks |
| `cache-clear` | Remove cached intermediate reference tables |

Examples:

```bash
# Original-BED exon completeness, including UTRs
uv run mane_report --bed panel.bed --feature exon --exon-cover-pct 0.5

# ClinVar report with 20-bp reference flanks
uv run report --bed panel.bed --padding 20 --output-dir output/clinvar

# ACMG secondary findings
uv run acmg_report --bed panel.bed --sf-version v3.3 --padding 20

# Compare supplied target definitions
uv run compare --bed panel_a.bed --bed panel_b.bed --padding 20

# Run the configured benchmark collection after obtaining its BED files
uv run batch_report --genome-build grch38
```

Use `uv run <command> --help` for the options accepted by each command.

## Browser interface

```bash
uv run webapp
```

Open <http://127.0.0.1:8889>. Choose a report type, upload a BED, and select the
genome assembly, reference padding, and gene-selection threshold. Completed
integrated reports provide **Summary Excel** and **BED files** downloads.

`CLIN_BED_HOST` and `CLIN_BED_PORT` override the bind address and port.
`CLIN_BED_CONFIG` selects another configuration file. Uploaded BEDs, report files,
and the job database are written to the configured local directories.

The Metrics Guide at `/help` explains input settings, coordinate inclusion, and
downloads. Interactive API documentation is available at `/docs`, with the raw
OpenAPI schema at `/openapi.json`. Report jobs are submitted under `/api/report/`;
job status and downloads are exposed by the endpoints shown in the API documentation.

For Docker:

```bash
docker compose build webapp
docker compose run --rm downloader
docker compose up -d webapp
```

The compose service binds to loopback by default and mounts `database/`,
`output/`, and `uploads/` from the project directory. Set `CLIN_BED_BIND_HOST`
when a different binding is needed. A non-default configuration must also be
available inside the container.

## Integrated downloads

| File | Contents |
| --- | --- |
| `integrated_coverage_report.html` | Interactive report |
| `integrated_coverage_detail.tsv` | Gene-level metrics and classifications |
| `integrated_summary.xlsx` | Conditions, completeness, missing regions, ClinVar records, and gene summaries |
| `integrated_bed_files.zip` | Purpose-specific BED exports |
| `integrated_exports_summary.json` | Export summary and conditions |

The BED bundle contains the original, reference, and combined regions, missing
CDS, missing flanks, and missing Plus-specific regions. BED coordinates are
0-based and half-open. Genomic coordinates displayed in the Excel interval
sheets are 1-based and end-inclusive. Large Excel tables are capped at 20,000
rows, with complete TSV exports identified in the workbook.

## Reproducing the study

Use a fixed software revision and the exact data releases, panel files, and
filters recorded with the study data. The manuscript analysis uses a 0.5 gene
threshold, raw BED completeness, and 20-bp ClinVar reference flanks. Use the exact
clinical-significance allow-list, reference files, and study configuration from
the accompanying data archive to reproduce its denominators.

Study datasets and computed results are distributed separately from this source
repository. The accompanying data archive contains panel identities/checksums,
analysis conditions, per-panel source tables, and verification results.

## Development and tests

```bash
uv sync --frozen --dev
uv run pytest
```

The test suite uses temporary synthetic inputs for transcript nomination,
interval arithmetic, reference padding, ClinVar filtering, exports, and API
behavior. bedtools must be on `PATH` for interval-based tests.
Two additional smoke tests use downloaded GRCh37 annotations and are skipped
when those external reference files are absent.

Runtime data, caches, uploads, and analysis outputs are ignored by Git. Keep
machine-specific paths in a local configuration selected with `CLIN_BED_CONFIG`.

## License and citation

Clin-bed source code is distributed under the [MIT License](LICENSE).
External annotations and BED files retain their providers' terms; see
[DATA_SOURCES.md](DATA_SOURCES.md).

When using Clin-bed, cite the associated manuscript and identify the software
release or commit, reference releases, gene threshold, and ClinVar reference
padding. The source repository is <https://github.com/fsysy/Clin-bed>.
