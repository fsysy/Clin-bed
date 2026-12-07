import warnings
from pathlib import Path
from src.CONFIG.loader import CONFIG
from src.CONVERT.io.file_checker import file_exists

warnings.warn(
    "src.CONVERT.io.gtf2db is deprecated and will be removed in a future release. "
    "Use GTFLoader or modern BED processing pipelines instead.",
    DeprecationWarning,
    stacklevel=2,
)


def _get_gffutils():
    try:
        import gffutils
        return gffutils
    except ImportError as exc:
        raise ImportError(
            "The 'gffutils' package is required for legacy DB conversion. "
            "Please install it with: pip install clin-bed[legacy-convert]"
        ) from exc


def gtf2db(gtf_file, db_file, overwrite=False):
    gffutils = _get_gffutils()
    if file_exists(gtf_file) is False:
        raise ValueError(f"{gtf_file} is not exists")

    if file_exists(db_file):
        db = gffutils.FeatureDB(db_file)
        return db


    if isinstance(gtf_file, Path):
        gtf_file = gtf_file.as_posix()
    if isinstance(db_file, Path):
        db_file = db_file.as_posix()

    db = gffutils.create_db(
            gtf_file,
            dbfn=db_file,
            force=True,
            keep_order=True,
            merge_strategy='merge',
            sort_attribute_values=True,
            # Skip gene/transcript inference for faster loading
            disable_infer_genes=True,
            disable_infer_transcripts=True
            )

    return db

def load_db(db_file):
    gffutils = _get_gffutils()
    if file_exists(db_file):
        db = gffutils.FeatureDB(db_file)
        return db
    else:
        print(f"{db_file} is not exists. Run gtf2db first")
        return

def batch_convert():
    print("[OK] Starting database file verification and DB conversion.")
    DOWNLOAD_LIST = CONFIG['datasets']
    work_dir = CONFIG['work_dir'] if 'work_dir' in CONFIG else "."

    for item in DOWNLOAD_LIST:
        gtf_path = Path(work_dir) / Path(item["path"])
        db_path = Path(work_dir) / Path(item["db"])
        gtf2db(gtf_path, db_path)
        """
        try:
            gtf2db(gtf_path, db_path)
        except Exception as e:
            print(f"[ERROR] Conversion failed ({item['path']}): {e}")
        """

if __name__ == "__main__":
    batch_convert()
