"""Recreate only reviewed edits on the two master files. Never run PR scripts."""
import hashlib
from pathlib import Path
import sys

variant = sys.argv[1]
if variant not in ("master", "pr155", "minimal"):
    raise SystemExit("unexpected variant")

def check(data, digest):
    blob = b"blob %d\0" % len(data) + data
    if hashlib.sha1(blob).hexdigest() != digest:
        raise SystemExit("unexpected file contents for " + str(path))

for name, minimal, all_lines, master_id, small_id, full_id in [
    ("mmvq.cu", {8252, 8253, 8254, 8255}, {
        2780, 2782, 2786, 3576, 4079, 4632, 5001, 5002, 5003, 5190,
        5450, 5451, 5456, 5461, 5462, 5463, 5752, 5753, 5794, 5795,
        5796, 6466, 6549, 6935, 8252, 8253, 8254, 8255, 8264, 8310,
        8311, 8384, 8404,
    }, "ac7891527148e9c193526a22c6dc7b179d8d256f", "049562028bde3e6a00155ae49f866377ad8647dc",
     "3557ba63fbd75b8f64b20f7dfe2b256b8335c60b"),
    ("nvfp4-split.cu", {3050}, {3050, 3074, 3075, 3076, 3077},
     "95daa020f37579f8f39898b17fd9a4230c83edc3", "982867f5e2502c00539ac176bb8d6507e5755fd8",
     "f7d335ce96c51b14fbddf62d746961eda6de9bfb"),
]:
    path = Path("ggml/src/ggml-cuda") / name
    data = path.read_bytes().replace(b"\r\n", b"\n")
    check(data, master_id)
    if variant == "master":
        print(name, master_id)
        continue
    lines = data.splitlines(keepends=True)
    for number in minimal if variant == "minimal" else all_lines:
        lines[number - 1] = lines[number - 1].replace(b"constexpr ", b"static constexpr ", 1)
    result = b"".join(lines)
    expected = small_id if variant == "minimal" else full_id
    check(result, expected)
    print(name, expected)
    path.write_bytes(result)
