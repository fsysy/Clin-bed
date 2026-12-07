def remap(line):
    taps = line.split("\t")
    if len(taps) < 4:
        raise Exception(f"line: <<<<<{line}>>>>>   wrong manifestation file format")
    name, chrom, start, end = taps[:4]
    
    if not(chrom and start and end):
        return
    if not name:
        name = "."
    if not chrom.startswith("chr"):
        chrom = "chr"+chrom
    end = end.strip()

    start = str(int(start) - 1)
    return "\t".join([chrom, start, end, name])+"\n"


if __name__ == "__main__":
    print( remap("A2M.chr12.9260119.9260240\tchr12\t9260099\t9260259\t0\t0\n") )

    
