import re

chrom_pattern = re.compile(r'^(chr)?([1-9]|1[0-9]|2[0-2]|X|Y|M|MT)$', re.IGNORECASE)
def norm(line):
    taps = line.split()
    if len(taps) < 3:
        raise Exception(f"Wrong bed file format: {line}")

    chrom, start, end = taps[:3]
    chrom = chrom.strip()
    name = taps[3] if len(taps) > 3 else "."
    if not name:
        name = "."


    m = chrom_pattern.match(chrom)

    if not m:
        return

    chrom_num = m.group(2)

    if chrom_num is None:
        return

    chrom_digit_bool = (chrom_num.isdigit() and int(chrom_num) < 23 and int(chrom_num) > 0)
    chrom_nondigit_bool = (not chrom_num.isdigit() and chrom_num in ["X", "Y", "M", "MT", "x", "y", "m", "mt"])
    
    if chrom_digit_bool:
        chrom = "chr" + chrom_num
    elif chrom_nondigit_bool:
        chrom = "chr" + chrom_num.upper()

    if chrom == "chrM":
        chrom = "chrMT"

    if int(start) > int(end):
        raise Exception(f"start is bigger than end <<<{line}>>>")
    if not start.isdigit():
        raise Exception(f"Non digit bed: Start <<<{line}>>>")
    if not end.isdigit():
        raise Exception(f"Non digit bed: End <<<{line}>>>")

    return "\t".join([chrom, start, end, name])+"\n"

if __name__ == "__main__":
    print( norm("Chr99  389                 2384    bedfile") )
    print( norm("chrM   100 200 .") )
    print( norm("Y  80  81 ."))
    print( norm("chr1 9999  9") )
