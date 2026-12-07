# Reference data sources

The source repository contains no reference datasets, manufacturer BED
collections, patient data, or computed study results. Runtime downloads are
configured in `config.toml` and stored locally.

| Resource | Source | Use |
| --- | --- | --- |
| GENCODE | https://www.gencodegenes.org/human/ | Transcript features and RefSeq mappings |
| MANE | https://www.ncbi.nlm.nih.gov/refseq/MANE/ | Transcript annotations and release information |
| ClinVar | https://www.ncbi.nlm.nih.gov/clinvar/ | Clinical variant assertions and review status |
| HGNC | https://www.genenames.org/download/archive/ | Gene-symbol normalization |
| Ensembl | https://ftp.ensembl.org/pub/ | Genome sequence and index resources |
| UCSC | https://genome.ucsc.edu/cgi-bin/hgTables | RepeatMasker and available panel tracks |

BED files can also be obtained directly from manufacturers. Preserve the
assembly, product version, file definition, download source, and checksum when
comparing designs. A target-region file and a probe-covered file need not define
the same set of coordinates.

The software's MIT license applies to its source code. External annotations,
panel coordinates, and dependencies retain their own terms and attribution
requirements. Cite the relevant providers when reporting analyses.
