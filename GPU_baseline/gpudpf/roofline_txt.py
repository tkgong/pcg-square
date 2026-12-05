"""Roofs and the constant-leaves points of a GPU from run_roofline.sh's text report (gpudpf_roofline_TAG.txt), for a GPU
whose csvs are not in the repository.  read(path) -> (gpu name, memory roof GB/s, ChaCha8 roof, with mod p,
[(leaves, nodes, g elements, hash ms, children ms, sums ms, scatter ms)] of the 2^28-leaf blocks).
nodes = leaves - t^2 and g elements = 2^logN, as in the csv (checked against the L40S csv)."""
import re


def read(path):
    T = open(path).read()
    gpu = re.search(r"^\w+: (.*?), roofline", T, re.M).group(1); bw = float(re.search(r"-> ([\d.]+) GB/s", T).group(1))
    ph, pc = map(float, re.search(r"ChaCha8 \(H\) ([\d.]+) G blocks/s, ChaCha8 \+ mod p \(H'\) ([\d.]+)", T).groups())
    blk = T[T.index("2^28 leaves"):]; blk = blk[:blk.index("geomean")]; P = []
    for m in re.finditer(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+\|\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+\|", blk, re.M):
        t, lg = int(m.group(1)), int(m.group(2)); P.append((1 << 28, (1 << 28) - t * t, 1 << lg) + tuple(float(m.group(i)) for i in (4, 5, 6, 7)))
    return gpu, bw, ph, pc, P
