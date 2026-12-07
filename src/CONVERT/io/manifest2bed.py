import gzip
import subprocess
import tempfile
from pathlib import Path

from src.CONVERT.core.manifest_convert import remap
from src.CONVERT.io.file_checker import file_exists


def convert(input_path, output_path):
    """
    Convert Manifest file to BED file.
    """
    input_path = Path(input_path)
    temp_path = Path(tempfile.mkstemp(dir="/tmp")[1])
    output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    def open_maybe_gz(path, mode="rt", **kwargs):
        if path.suffix == ".gz":
            return gzip.open(path, mode, **kwargs)
        return open(path, mode, **kwargs)

    region_line = False
    name_line = False
    with open_maybe_gz(input_path, encoding='utf-8') as f_in, \
         open(temp_path, 'w', encoding='utf-8') as f_out:

        for line in f_in:
            if line.startswith("[Regions]"):
                region_line = True
            if line.startswith("Name"):
                name_line = True
                continue
            if not (region_line and name_line):
                continue

            remapped_line = remap(line)
            if not remapped_line:
                continue
            f_out.write(remapped_line)

    with open(output_path, "w") as f:
        subprocess.run(
            ["sort", "-k1,1V", "-k2,2n", str(temp_path)], 
            stdout=f
        )

    if temp_path.exists():
        temp_path.unlink()
        print("temporary file deleted")

    if file_exists(output_path):
        print(f"[manifest2bed]: Complete {output_path.as_posix()}")
    else:
        raise Exception(f"[manifest2bed]: Failed in file saving step!! {output_path.as_posix()}")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Convert an Illumina manifest to BED")
    parser.add_argument("input_path", type=Path, help="Input manifest (.txt or .txt.gz)")
    parser.add_argument("output_path", type=Path, help="Output BED file")
    args = parser.parse_args()
    convert(args.input_path, args.output_path)




