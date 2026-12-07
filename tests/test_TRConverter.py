from src.PROCESS.io.TRConverter import TRConverter
from pathlib import Path
import pytest
from src.CONFIG.loader import CONFIG, get_from_name

def test_TRConverter():
    source=Path(get_from_name(CONFIG, 'datasets', 'gencode_v48lift37meta')['path'])
    if not source.is_file():
        pytest.skip('Downloaded GRCh37 RefSeq mapping is required for this smoke test')
    trconverter = TRConverter("grch37")
    trconverter.load_TR()
    assert trconverter.ensembl2ncbi("ENST00000469289.1")[0] in ['NR_036051.1', 'NR_036268.1', 'NR_036266.1', 'NR_036267.1']
    assert trconverter.ensembl2ncbi("ENST00000711286.1", protein=True)[0] in  ['NP_002177.2']
    assert trconverter.ncbi2ensembl("NR_036267.1")[0] in ['ENST00000469289.1', 'ENST00000422679.1']

