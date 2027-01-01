"""Cut the first walkers of a published pack into the small real pack the contact-sum tests re-encode.

    python make_cylinder_subset.py SOURCE.rpk OUT.rpk [N_WALKERS]

SOURCE is the canonical-pores cylinder-surface pack (d5.60um, T 125 ms; sha256 in ``cylinder_subset.json``). The walkers
``0 .. N`` are written as an ordinary ``.rpk`` of decoded fixed-width ranges, nothing else changed: the same header,
the same positions bit for bit. The source stores no wall contact; the tests derive one from these trajectories.
"""
import hashlib
import json
import sys

from dmipy_replay import read_rpk
from dmipy_replay.replay.codec import without_codec
from dmipy_replay.replay.container import write_safetensors

SOURCE_SHA256 = "827429fc9d5d5efc3f802056094474a1cfd206ceab5962c97fce289c4c7e067e"


def main(source, out, n_walkers=600):
    data = open(source, "rb").read()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
        raise SystemExit("the source is not the pack this subset is cut from")
    pack = read_rpk(source, allow_uncertified=True).walkers(0, int(n_walkers))
    meta = without_codec(pack.meta)
    write_safetensors(out, {k: v for k, v in pack.arrays.items()}, {"rpk": json.dumps(meta)})


if __name__ == "__main__":
    main(*sys.argv[1:3], *(int(a) for a in sys.argv[3:4]))
