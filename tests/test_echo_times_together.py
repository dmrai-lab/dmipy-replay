"""Several echo times from one pass over the walk, and what the gate does not change held from call to call: the field put together for a direction, the contact's rounding."""
import gc
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay as dr
from dmipy_replay.acquisition.rf import RFEvent, RFSchedule
from dmipy_replay.replay import contact_rounding, decoded, field, host_dither
from dmipy_replay.replay import replay as reader

DATA = Path(__file__).parent / "data"
CELLS = ["host_dither/cell_plain", "host_dither/cell_linked", "host_dither/cell_dither_linked", "host_dither/cell_dither_6ch"]
TILTED = np.array([[0.6, 0.0, 0.8], [0.0, 1.0, 0.0], [-0.8, 0.0, 0.6]])


def load(name):
    return dr.read_rpk(DATA / f"{name}.rpk", allow_uncertified=True)


def echo(T, refocused, gradient=0.0, n=40):
    """A free decay or a spin echo read at ``T``, with or without a pair of gradients."""
    G = np.zeros((1, n + 1, 3), np.float32)
    G[0, 2:8, 0], G[0, n - 12:n - 6, 0] = gradient, gradient if refocused else -gradient
    pulses = [RFEvent(0.0, 90.0, "excite")] + ([RFEvent(T / 2, 180.0, "refocus")] if refocused else [])
    return dr.ScannerSequence(G=G, dt=T / n, rf=RFSchedule.from_dicts([one.to_dict() for one in pulses]), readout=[n])


def tissue_of(pack):
    return dr.Tissue(chi_iso=7e-8, chi_aniso=-3e-8, rho2=2e3 * pack.diffusivity)


def unpacked_by(read):
    before = decoded.unpacked["all"]
    read()
    return decoded.unpacked["all"] - before


@pytest.mark.parametrize("name", ["field", *CELLS])
def test_the_field_put_together_while_unpacking_is_the_field_of_all_its_channels(name, monkeypatch):
    monkeypatch.setattr(field, "_WALKERS_AT_A_TIME", 7)
    pack = load(name)
    meta = pack.meta["compression"]["channels"]["susc_field_basis"]
    for segment, _, _ in pack._windows():
        with host_dither.serving("a test"):
            channels = field.susc_path_coeffs(dict(segment.arrays), meta)[0]
            for towards in ((0.48, 0.6, 0.64), (0.8, 0.0, -0.6)):               # put together while unpacking, then from the channels unpacked whole
                whole = np.stack([term for term in field.field_terms(channels, towards, axis=1) if term is not None], axis=1)
                for arrays in (segment.arrays, dict(segment.arrays)):
                    for modes in (2, None):                                     # the longer read goes on from the shorter
                        np.testing.assert_allclose(field.susc_path_at(arrays, meta, towards, modes), whole[:, :, :modes], rtol=1e-12, atol=1e-25)
            with pytest.raises(ValueError, match="modes the pack stores"):
                field.susc_path_at(segment.arrays, meta, towards, channels.shape[2] + 1)


@pytest.mark.parametrize("gradient", [0.0, 0.05])
@pytest.mark.parametrize("name", ["field", *CELLS])
def test_echo_times_together_are_the_echo_times_one_by_one(name, gradient, monkeypatch):
    monkeypatch.setattr(reader, "_TOGETHER", 3)                                 # seven go in three lots, and the last is alone
    pack = load(name)
    length = pack.T_window * pack.n_windows
    sequences = [echo(share * length, refocused, gradient) for share in (0.3, 0.45, 0.8, 0.99) for refocused in (True, False)][:7]
    read = dict(tissue=tissue_of(pack), scanner=3.0, orientation=TILTED, tol=None)
    alone = [load(name).walker_signals(one, **read) for one in sequences]
    gc.collect()
    gc.disable()
    try:
        before = sum(isinstance(one, dict) and "G_eff_wf" in one for one in gc.get_objects())
        w, ew, E = pack.walker_signals(dr.Protocol(sequences), **read)
        assert sum(isinstance(one, dict) and "G_eff_wf" in one for one in gc.get_objects()) == before      # the reads that were made together are gone with the answer
    finally:
        gc.enable()
    np.testing.assert_array_equal(w, alone[0][0])
    np.testing.assert_allclose(ew, np.column_stack([one[1] for one in alone]), rtol=1e-12)
    np.testing.assert_allclose(E, np.column_stack([one[2][:, 0] for one in alone]), rtol=1e-11)
    assert len(E.plan) == 7 and np.ptp(np.angle(E), axis=0).min() > 1e-7        # the field and the gradient are in it
    together = load(name).replay(dr.Protocol(sequences, rows=[[6 - k] for k in range(7)]), complex_signal=True, **read)
    np.testing.assert_allclose(together[::-1], [load(name).replay(one, complex_signal=True, **read)[0] for one in sequences], rtol=1e-11)


def test_the_phases_agree_with_the_channels_gated_one_read_at_a_time():
    pack = load("host_dither/cell_plain")
    sequence, B0 = echo(0.9 * pack.T_window * pack.n_windows, False), 3.0
    _, _, phase = pack.walker_phases(sequence, tissue=dr.Tissue(chi_iso=7e-8, chi_aniso=-3e-8), scanner=B0, orientation=TILTED, tol=None)
    meta, integral = pack.meta["compression"]["channels"]["susc_field_basis"], 0.0
    for segment, t0, T in pack._windows():
        integral = integral + field.path_field_integral(segment.arrays, meta, sequence, T, t0=t0)[0]
    np.testing.assert_allclose(phase[:, 0], field.contract(integral, TILTED.T @ (0, 0, 1), B0=B0, chi_iso=7e-8, chi_aniso=-3e-8), rtol=1e-10)
    assert abs(phase).max() > 1e-3


def test_a_further_echo_time_unpacks_nothing_and_a_third_direction_neither():
    pack = load("field")
    read = dict(tissue=tissue_of(pack), scanner=3.0, tol=None)
    assert unpacked_by(lambda: pack.replay(echo(3e-3, True), **read)) > 0
    held = pack.decoded_bytes
    assert unpacked_by(lambda: [pack.replay(echo(T, kind), **read) for T in (2e-3, 5e-3) for kind in (True, False)]) == 0 and pack.decoded_bytes == held
    one = field.susc_path_at(pack.arrays, pack.meta["compression"]["channels"]["susc_field_basis"], (0, 0, 1)).nbytes
    assert unpacked_by(lambda: pack.replay(echo(3e-3, True), orientation=TILTED, **read)) == 7 * one         # the twelve channels, and two put together
    assert unpacked_by(lambda: pack.replay(echo(3e-3, True), orientation=TILTED.T, **read)) == one
    assert pack.decoded_bytes == held + 7 * one                                 # two directions are held, not three


def test_a_field_unpacked_whole_serves_a_read_of_its_first_modes_in_a_walk_of_joined_pieces():
    pack = load("field")
    meta = pack.meta["compression"]["channels"]["susc_field_basis"]
    arrays = decoded.PackArrays(dict(pack.arrays, band_block=np.zeros(pack.n_walkers, np.int32)))
    whole = field.susc_path_coeffs(arrays, meta)[0]
    assert unpacked_by(lambda: np.testing.assert_array_equal(field.susc_path_coeffs(arrays, meta, 3)[0], whole[:, :, :3])) == 0


def test_a_copy_of_a_prepared_read_with_another_gradient_forms_its_own_phase():
    pack = load("field")
    sequences = [echo(3e-3, True, 0.05), echo(5e-3, True, 0.05)]
    prepare = dict(tissue=tissue_of(pack), scanner=3.0, orientation=None, compartment=None, read=dict(tol=None, K=None, modes=None))
    together, alone = pack._prepare_together(sequences, **prepare), [pack._prepare(one, **prepare) for one in sequences]
    for P, Q, one in zip(together, alone, sequences, strict=True):
        assert ("band_phase" in P) == (P is not together[0])                     # the first to ask has it made for both
        np.testing.assert_allclose(reader._band_phase(P), reader._band_phase(Q), rtol=1e-11)
        assert "band_phase" in P and "band_phase" not in Q
        doubled = dict(P, G_eff_wf=2 * P["G_eff_wf"], projections={})
        np.testing.assert_allclose(reader._band_phase(doubled), 2 * reader._band_phase(Q), rtol=1e-11)
        np.testing.assert_allclose(reader._band_phase(dict(P, K_use=3, projections={})), reader._band_phase(dict(Q, K_use=3, projections={})), rtol=1e-11)
        later = dict(P, read_gate=0.5 * P["read_gate"], projections={})
        np.testing.assert_allclose(reader._path_field_terms(later, one)[0], 0.5 * reader._path_field_terms(P, one)[0], rtol=1e-12)


def test_the_rounding_of_the_contact_is_found_once_and_for_each_diffusivity():
    def rounding(pack, T, D):
        sequence = echo(T, True)
        P = pack._prepare(sequence, tissue=None, scanner=None, orientation=None, compartment=None)
        return contact_rounding.of_acquisition(P["windows"], P["ch"]["boundary_local_time"], P["gate_wf"], P["n_w"], D, pack.meta["walk_params"])
    used = load("cylinder")
    length, D = used.T_window, used.diffusivity
    for T, diffusivity in ((0.4 * length, D), (0.9 * length, D), (0.9 * length, 2 * D)):
        one, other = rounding(used, T, diffusivity), rounding(load("cylinder"), T, diffusivity)
        np.testing.assert_array_equal(one.taken, other.taken)
        np.testing.assert_array_equal(one.plain, other.plain)
        assert (one.taken[0] > 0).any()
    assert unpacked_by(lambda: rounding(used, 0.7 * length, D)) == 0
    answers = []
    for rho2 in (1e-6, 4e-6, 2e-6, 1e-6):                                       # wall after wall on one pack, each as on a pack just opened
        answers.append(used.replay(echo(0.9 * length, True), tissue=dr.Tissue(rho2=rho2), tol=None)[0])
        assert answers[-1] == load("cylinder").replay(echo(0.9 * length, True), tissue=dr.Tissue(rho2=rho2), tol=None)[0]
    assert answers[0] == answers[3] and len(set(answers)) == 3


def test_nothing_held_outlives_a_change_of_tissue_scanner_pose_pool_or_view():
    """One pack is asked setting after setting, back and forth; each answer is that of a pack just opened."""
    used, D = load("field"), load("field").diffusivity
    start = dict(tissue=dict(chi_iso=7e-8, chi_aniso=-3e-8, rho2=2e3 * D), scanner=3.0, orientation=None, compartment=None)
    changes = [{}, dict(tissue=dict(chi_iso=-4e-8, chi_aniso=-3e-8, rho2=2e3 * D)), dict(tissue=dict(chi_iso=7e-8, chi_aniso=-9e-8, rho2=2e3 * D)),
               dict(tissue=dict(chi_iso=7e-8, chi_aniso=-3e-8, rho2=7e3 * D)), dict(scanner=7.0), dict(orientation=TILTED), dict(orientation=TILTED.T), dict(compartment=1), {}]
    views = {"itself": lambda pack: pack, "another diffusivity": lambda pack: pack.at_diffusivity(1.7 * D), "another size": lambda pack: pack.at_length_scale(1.3),
             "some walkers": lambda pack: pack.walkers(10, 90)}
    answers = {}
    for turn in range(2):
        for name, view in views.items():
            seen = view(used)
            for number, change in enumerate(changes):
                setting = {**start, **change}
                setting["tissue"] = dr.Tissue(**{key: value * (1.7 if key == "rho2" and name == "another diffusivity" else 1.0) for key, value in setting["tissue"].items()})
                for share, refocused in ((0.35, False), (0.9, True)):
                    sequence = echo(share * seen.T_window, refocused, 0.002)
                    answer = seen.replay(sequence, complex_signal=True, tol=None, **setting)[0]
                    if turn == 0:
                        answers[name, number, share] = view(load("field")).replay(sequence, complex_signal=True, tol=None, **setting)[0]
                    assert answer == pytest.approx(answers[name, number, share], rel=1e-12, abs=1e-15), (name, number, share)
    distinct = {complex(np.round(value, 9)) for (name, number, share), value in answers.items() if share == 0.35 and number < len(changes) - 1}
    assert len(distinct) == len(views) * (len(changes) - 1)                     # every change is one that shows


def test_reads_that_go_another_way_have_no_product_made_for_them(monkeypatch):
    """A cylinder's echoes are read by its symmetry; and the rows of one sequence that no average takes are read apart from the others, to the last bit."""
    def never(*_):
        raise AssertionError("a product nobody asked for")
    sequences, tissue = [echo(8e-3, True, 0.03), echo(12e-3, True, 0.03)], dr.Tissue(rho2=1e-6)
    apart = [load("cylinder").replay(one, tissue=tissue) for one in sequences]
    monkeypatch.setattr(reader, "_band_phase_together", never)
    together = load("cylinder").replay(dr.Protocol(sequences), tissue=tissue)
    assert together.estimator == tuple(one.estimator for one in apart) and "naive" not in together.estimator
    np.testing.assert_array_equal(together, np.concatenate(apart))
