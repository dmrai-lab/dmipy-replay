"""Open packs produced by walking real free and reflecting substrates."""
import hashlib
from pathlib import Path

import numpy as np
import pytest

from dmipy_replay import ReplayPack


DATA = Path(__file__).parent / "data" / "square_lobes"
NOTICE = "square lobes, not playable on a scanner"


def opened(name):
    checksums = {file: sha for sha, file in (line.split() for line in (DATA / "SHA256SUMS").read_text().splitlines())}
    path = DATA / f"{name}.rpk"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == checksums[path.name]
    return ReplayPack.load(path)


def square(gap=0.01, gradient=1.2):
    return dict(pulse_shape="square", sequence_notice=NOTICE, echo_s=0.1,
                intervals_s=[[0.0, 0.0025], [gap, round(gap + 0.0025, 9)]],
                gradients_t_per_m=[[gradient, 0, 0], [-gradient, 0, 0]])


@pytest.mark.parametrize(("name", "references"), [
    ("free", (1.266671226e-6, 1.170741457e-51)),
    ("cylinder_1um", (0.9846172381, 0.9846172381)),
    ("cylinder_3um", (0.4317581740, 0.4315540652)),
])
def test_writer_made_packs_match_free_and_circular_forms(name, references):
    pack = opened(name)
    assert pack.K == 0
    assert "pos_x" not in pack.arrays
    assert pack.n_walkers == 256
    for gap, exact in zip((0.01, 0.08), references, strict=True):
        wave = square(gap)
        sample = pack.walker_signals(wave)[2][:, 0].real
        se = sample.std(ddof=1) / np.sqrt(len(sample))
        assert sample.mean() == pytest.approx(exact, abs=4 * se + pack.meta["fidelity"]["err_max"])
        assert pack.replay(wave).plan["position_source"] == "position_integrals"


def test_square_gradient_and_edge_refusals_name_limits():
    pack = opened("free")
    with pytest.raises(ValueError, match=r"position_integral_gradient_limit: .*1.2 T/m"):
        pack.replay(square(gradient=1.21))
    with pytest.raises(ValueError, match=r"position_integral_edge_missing: 0.011 s.*\[0.01, 0.0125\]"):
        pack.replay(square(gap=0.011))
    with pytest.raises(ValueError, match="scanner, relaxation, field"):
        pack.replay(square(), scanner="connectom")


def test_stretches_can_be_summed_and_similarity_preserves_phase():
    pack = opened("free")
    wave = square(gradient=0.4)
    joined = dict(wave, intervals_s=[[0, 0.01], [0.01, 0.0125]],
                  gradients_t_per_m=[[0.3, 0, 0], [-1.2, 0, 0]])
    split = dict(wave, intervals_s=[[0, 0.0025], [0.0025, 0.01], [0.01, 0.0125]],
                 gradients_t_per_m=[[0.3, 0, 0], [0.3, 0, 0], [-1.2, 0, 0]])
    np.testing.assert_allclose(pack.replay(joined, complex_signal=True), pack.replay(split, complex_signal=True), atol=1e-14)
    smaller_grad = square(gradient=0.2)
    np.testing.assert_allclose(pack.at_length_scale(2).replay(smaller_grad), pack.replay(wave))
    faster_wave = dict(square(gradient=0.8), echo_s=wave["echo_s"] / 2,
                       intervals_s=np.asarray(wave["intervals_s"]) / 2)
    np.testing.assert_allclose(pack.at_diffusivity(2 * pack.diffusivity).replay(faster_wave), pack.replay(wave))
