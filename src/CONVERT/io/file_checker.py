from pathlib import Path
import gzip

def file_exists(path, min_bytesize=10):
    if not isinstance(path, Path):
        path = Path(path)
    if not path.exists():
        return False
    if path.stat().st_size < min_bytesize:
        return False
    return True

def open_maybe_gz(path, mode="rt", **kwargs):
    if not isinstance(path, Path):
        path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, mode, **kwargs)
    return open(path, mode, **kwargs)

if __name__ == "__main__":
    print( file_exists("/tmp/25308d992a744e5a9effed23377f3f8d-pulp.mps"))
