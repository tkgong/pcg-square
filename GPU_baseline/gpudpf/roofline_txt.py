"""Roofs and the constant-leaves points of a GPU from run_roofline.sh's text report (gpudpf_roofline_TAG.txt), for a GPU
whose csvs are not in the repository.  read(path) -> (gpu name, memory roof GB/s, ChaCha8 roof, with mod p,
[(leaves, nodes, g elements, hash ms, children ms, sums ms, scatter ms)] of the 2^28-leaf blocks).
nodes = leaves - t^2 and g elements = 2^logN, as in the csv (checked against the L40S csv)."""
import csv, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
# Theoretical roofs (the submitted Figure 2's rule): memory = nominal bandwidth; compute = SMs x INT32 cores per SM x SM clock / 256
# tag: name, memory GB/s (source), SMs, INT32 cores per SM, SM clock GHz (source of each figure)
THEORY = [("l40s", "L40S", 864.0, "24 GDDR6 channels x 36 GB/s", 142, 64, 2.520, "142 SMs and 2520 MHz read on the card; 64 INT32 cores per SM (Ada: half of the 128 FP32 cores)"),
      ("pro6000", "RTX PRO 6000", 1792.0, "512-bit GDDR7 at 28 Gbps", 188, 128, 2.617, "188 SMs, 2617 MHz boost clock (third-party databases, not read on a card); 128 INT32 cores per SM (NVIDIA's RTX Blackwell paper: INT32 unified with FP32)"),
      ("a100", "A100", 2048.0, "80 HBM2e pseudo-channels x 25.6 GB/s", 108, 64, 1.410, "108 SMs and 1410 MHz read on the card; 64 cores per SM (6912 CUDA cores / 108)"),
      ("b200", "B200", 8192.0, "256 HBM3e pseudo-channels x 32 GB/s", 148, 128, 1.965, "1965 MHz read on the card; 148 SMs (the paper's figure; not read on the card); 128 INT32 cores per SM (B200 SM description)")]


def read(path):
    T = open(path).read()
    gpu = re.search(r"^\w+: (.*?), roofline", T, re.M).group(1); bw = float(re.search(r"-> ([\d.]+) GB/s", T).group(1))
    ph, pc = map(float, re.search(r"ChaCha8 \(H\) ([\d.]+) G blocks/s, ChaCha8 \+ mod p \(H'\) ([\d.]+)", T).groups())
    blk = T[T.index("2^28 leaves"):]; blk = blk[:blk.index("geomean")]; P = []
    for m in re.finditer(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+\|\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+\|", blk, re.M):
        t, lg = int(m.group(1)), int(m.group(2)); P.append((1 << 28, (1 << 28) - t * t, 1 << lg) + tuple(float(m.group(i)) for i in (4, 5, 6, 7)))
    return gpu, bw, ph, pc, P


def points(tag):
    D = os.path.join(HERE, "..", f"results_{tag}"); pp = os.path.join(D, f"gpudpf_roofline_{tag}.csv")
    if os.path.exists(pp):
        return [tuple(float(r[k]) for k in ("leaves", "nodes", "g_elems", "hash_ms", "level_ms", "sum_ms", "scatter_ms"))
                for r in csv.DictReader(open(pp)) if r["kind"] == "const_leaves" and r["status"] == "OK"]
    pt = os.path.join(D, f"gpudpf_roofline_{tag}.txt")
    return read(pt)[4] if os.path.exists(pt) else []
