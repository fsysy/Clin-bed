import requests
from tqdm import tqdm
from pathlib import Path
from src.CONFIG.loader import CONFIG
import hashlib

def download_file(url, dest_path, sha256=None):
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    if dest_path.exists():
        print(f"File already exists: {str(dest_path)}")
        if sha256 is None:
            print("No hash configured. Assuming file is valid.")
            return
        else:
            with open(dest_path, "rb") as f:
                digest = hashlib.file_digest(f, "sha256")
                if digest.hexdigest() == sha256:
                    print("Hash matches. File already downloaded successfully.")
                    return
                else:
                    print("Hash mismatch. Re-downloading...")

    response = requests.get(url, stream=True)
    response.raise_for_status()

    total_size = int(response.headers.get('content-length', 0))
    block_size = 1024 # 1 Kibibyte

    with open(dest_path, "wb") as f:
        with tqdm(total=total_size, unit='iB', unit_scale=True, desc=dest_path.name) as bar:
            for data in response.iter_content(block_size):
                f.write(data)
                bar.update(len(data))

def batch_download():
    print("Starting database file check and download...")
    DOWNLOAD_LIST = CONFIG['datasets']
    work_dir = CONFIG['work_dir'] if 'work_dir' in CONFIG else "."

    for item in DOWNLOAD_LIST:
        url = item.get("url", "").strip()
        if not url:
            dest_path = Path(work_dir) / Path(item["path"])
            if dest_path.exists():
                print(f"[OK] Manual download file found: {dest_path}")
            else:
                print(f"[WARN] Manual download required (no URL): {dest_path}")
            continue

        dest_path = Path(work_dir) / Path(item["path"])
        try:
            download_file(url, dest_path, item.get("sha256", None))
        except Exception as e:
            print(f"[ERROR] Download failed ({url}): {e}")


if __name__ == "__main__":
    batch_download()
