import pytest

from src.DOWNLOADS.roulette import (
    normalize_chromosome,
    roulette_filename,
    roulette_index_filename,
    roulette_urls,
)


def test_roulette_file_names_and_urls():
    assert normalize_chromosome("chr17") == "17"
    assert roulette_filename("17") == "17_rate_v5.2_TFBS_correction_all.vcf.bgz"
    assert roulette_index_filename("17").endswith(".vcf.bgz.csi")
    vcf_url, csi_url = roulette_urls("17")
    assert vcf_url.startswith(
        "https://genetics.bwh.harvard.edu/downloads/Vova/Roulette/"
    )
    assert csi_url == vcf_url + ".csi"


@pytest.mark.parametrize("chrom", ["X", "Y", "0", "23", "chrM"])
def test_roulette_rejects_non_autosomes(chrom):
    with pytest.raises(ValueError):
        normalize_chromosome(chrom)
