"""Make ``contact_sum_small.safetensors``: the small fixture of the running sum's decoding.

    python make_contact_sum_small.py OUT.safetensors

Twelve molecules, two entries (the two faces of one wall, ``D`` 2e-9 and 0.7e-9 m^2/s), ten equal intervals of 1 ms. The
contact of entry 0 is three hand cases (stairs, a long rest, one large growth) and nine seeded random ones; the contact is
stored by ``tests/contact_sum_encoder.py`` (the sum rounded to the unit, never the growth; bits from the largest growth;
most significant bit first). The metadata key ``boundary_local_time`` is the channel's header, sorted and compact;
``expected_n_e<e>`` are the whole-unit sums ``n_j`` ``(12, 11)`` the stored growths must decode to.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from contact_sum_encoder import assemble, encode_entry                       # noqa: E402
from dmipy_replay.replay.container import write_safetensors                   # noqa: E402

J, H = 10, 1e-3


def contact(entry):
    rng = np.random.default_rng(2024 + entry)
    u = (1e-8, 2.5e-8)[entry]
    stairs = np.arange(J + 1) * 3.0
    rest = np.zeros(J + 1); rest[8:] = (1.0, 2.0, 2.0)
    big = np.zeros(J + 1); big[5:] = 300.0
    rand = np.concatenate([np.zeros((9, 1)), np.cumsum(rng.gamma(0.5, 6.0, (9, J)) * (rng.random((9, J)) < 0.7), axis=1)], axis=1)
    return np.concatenate([np.stack([stairs, rest, big]), rand]) * u + u * 0.3 * rng.random((12, J + 1)) * (np.arange(J + 1) > 0), u


def main(out):
    enc, expected = [], {}
    for e, (faces, D, rho_max) in enumerate([(("wall.inside",), 2e-9, 1e-4), (("wall.outside",), 0.7e-9, 3e-5)]):
        B, u = contact(e)
        B = np.maximum.accumulate(B, axis=1)
        tensors, entry = encode_entry(B, u, faces=faces, D=D, rho_max=rho_max)
        enc.append((tensors, entry))
        expected[f"expected_n_e{e}"] = np.rint(B / u).astype(np.int64)
    arrays, chan = assemble(enc, n_intervals=J, interval_s=H)
    write_safetensors(out, {**arrays, **expected},
                      {"boundary_local_time": json.dumps(chan, sort_keys=True, separators=(",", ":"))})


if __name__ == "__main__":
    main(sys.argv[1])
