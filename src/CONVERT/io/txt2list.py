from src.CONVERT.io.file_checker import file_exists

def txt2list(txt_path: str) -> list:

    if not file_exists(txt_path, min_bytesize=1):
        raise ValueError(f"{txt_path} is not exist or not valid")

    with open(txt_path, "r") as f:
        some_list = [s for line in f if (s := line.strip())]
    return some_list


if __name__== "__main__":
    print(txt2list( "/tmp/hema_genes.txt") )
