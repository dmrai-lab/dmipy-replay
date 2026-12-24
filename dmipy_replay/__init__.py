"""dmipy-replay: the reader of Monte-Carlo diffusion-MRI replay packs, from the Hub, with any acquisition.

A replay pack (``.rpk``, replay-pack-spec RPK.md) stores what a walk leaves of every walker that no acquisition
changes -- its path as sine bands, its pool, its wall contact, the field it read -- so any gradient waveform, RF
schedule, relaxation, surface relaxivity, field strength and orientation is an inner product against it, with no
walk and no GPU::

    import dmipy_replay as dr
    pack = dr.ReplayPack.load("hf://owner/repo/path.rpk")
    seq = dr.pgse([[1, 0, 0]], 0.01, 0.03, bvalues=[1e9, 3e9])
    signal = pack.replay(seq, tissue=pack.nominal, scanner=pack.nominal_field_T)

Every acquisition is a :class:`ScannerSequence` (replay-pack-spec ACQUISITION.md): build one with the builders, or read
a Pulseq ``.seq`` with :func:`from_pulseq`.
"""
from importlib.metadata import PackageNotFoundError as _PackageNotFoundError, version as _version

from .acquisition.scanner_sequence import ScannerSequence, Encoding, Protocol, Prescription
from .acquisition.rf import B1Pulse, RFEvent, RFSchedule
from .acquisition.timing import SequenceTiming
from .acquisition.scanners import ScannerLimits
from .acquisition.waveforms import set_b, btensor_invariants, rotate_waveform, tile_waveform
from .sequences.builders import pgse, pgste, fexi, fexi_protocol, fexi_bvalues, ogse, cpmg, constant_gradient, splice, gre, mgre, bssfp, ste, pte, dde, tde, mde
from .sequences.builders import inversion_recovery, saturation_recovery, vfa_spgr
from .sequences.btable import from_btable
from .spec.tissue import Tissue
from .spec.substrate import SubstrateSpec
from .replay.replay import ReplayPack, read_rpk, compile_scheme
from .replay.envelope import Envelope, envelope_of, EnvelopePart, envelope_part_of
from .replay.columnar import ColumnarPack, open_columnar
from .replay.remote import RemotePack
from .replay.time_segments import TimeSegmentLayout
from .replay.planning import ReadPlan
from .replay.walk_needs import WalkNeeds, CutPoints, PlayedLimits, walk_needs, scaled_sequences, ideal_pgse, square_pgse
from .phantom.grid import Grid
from .replay import hub
from ._blas import cap_cpu_threads

_LAZY = {"Distribution": "replay.so3", "FOD": "replay.fod", "PoseResponse": "replay.pose",
         "Acquisition": "replay.study", "StudyProtocol": "replay.study", "Study": "replay.study"}
"""The names the pose replay and the study bring, imported from their modules when first read (PEP 562); the phantom
classes are :mod:`dmipy_replay.phantom`'s."""


def __getattr__(name):
    if name in _LAZY:
        import importlib
        return getattr(importlib.import_module(f"{__name__}.{_LAZY[name]}"), name)
    from ._moved import refuse
    raise refuse(__name__, name)

try:
    __version__ = _version("dmipy-replay")
except _PackageNotFoundError:
    __version__ = "unknown"

__all__ = ["ScannerSequence", "Encoding", "Protocol", "Prescription", "B1Pulse", "RFEvent", "RFSchedule",
           "SequenceTiming", "ScannerLimits", "set_b", "btensor_invariants", "rotate_waveform",
           "tile_waveform", "pgse", "pgste", "fexi", "fexi_protocol", "fexi_bvalues", "ogse", "cpmg", "constant_gradient", "splice", "gre", "mgre", "bssfp", "ste", "pte", "dde", "tde", "mde", "from_btable", "Tissue", "SubstrateSpec",
           "inversion_recovery", "saturation_recovery", "vfa_spgr",
           "ReplayPack", "read_rpk", "compile_scheme", "Envelope", "envelope_of", "EnvelopePart", "envelope_part_of", "ColumnarPack", "open_columnar", "RemotePack", "TimeSegmentLayout",
           "WalkNeeds", "CutPoints", "PlayedLimits", "walk_needs", "scaled_sequences", "ideal_pgse", "square_pgse",
           "ReadPlan", "Grid", "hub", "cap_cpu_threads", "Distribution", "FOD", "PoseResponse", "Acquisition",
           "StudyProtocol", "Study"]
