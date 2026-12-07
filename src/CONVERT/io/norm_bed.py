import subprocess
import tempfile
from pathlib import Path
from src.CONVERT.core.norm_bedline import norm
from src.CONVERT.io.file_checker import file_exists, open_maybe_gz

def convert(input_path, output_path):
    """
    Normalize BED file and save to output.
    """
    input_path = Path(input_path)
    temp_path = Path(tempfile.mkstemp(dir="/tmp")[1])
    output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open_maybe_gz(input_path, encoding='utf-8') as f_in, \
         open(temp_path, 'w', encoding='utf-8') as f_out:

        for line in f_in:
            remapped_line = norm(line)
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
        print(f"[norm_bed]: Complete {output_path.as_posix()}")
    else:
        raise Exception(f"[norm_bed]: Failed in file saving step!! {output_path.as_posix()}")

if __name__ == "__main__":
    convert(
            "/tmp/tmp.bed",
            "/tmp/tmp_norm.bed"
            )
    print("/tmp/tmp_norm.bed")



