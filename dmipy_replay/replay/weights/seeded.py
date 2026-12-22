"""Integrity checks for the packed A mask and the per-voxel reference mixture."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from ..container import loads_header
from .column import DESIGN_A_DIGEST, CodecRefusal, _is_int, walker_set_spans

BETA_TABLE = "seeding_beta_table"
DESIGN_A_MASK = "wcol_design_a_mask"
REDERIVATION = "design_a_rederivation"
DESIGN_A_SCOPE = ("pack-checked: the A set and the share declared by the block counts; code-tested, not re-derived "
                  "on the pack: that the stored log mixture used that share")


@dataclass(frozen=True)
class SeededReference:
    mask: np.ndarray
    shares: np.ndarray
    logs: np.ndarray


def density_name(segment):
    return f"wcol_log_reference_s{segment:03d}"


def manifest_row(manifest, member):
    if manifest is None:
        return None
    if not isinstance(manifest, dict) or not isinstance(manifest.get("packs"), list):
        raise CodecRefusal("design_table_mismatch", "manifest must carry a list of packs")
    rows = [r for r in manifest["packs"] if isinstance(r, dict) and r.get("path") == member]
    if len(rows) != 1:
        raise CodecRefusal("design_table_mismatch", f"manifest must list {member} exactly once")
    return rows[0]


def local_documents(path, manifest):
    path = Path(path)
    if callable(manifest):
        manifest = manifest()
    elif manifest is None:
        sidecar = path.parent / "manifest.json"
        if sidecar.exists():
            manifest = manifest_row(_document(sidecar, "design_table_mismatch"), path.name)
    sidecar = path.with_suffix(".certificate.json")
    certificate = _document(sidecar, "design_mask_mismatch") if sidecar.exists() else None
    return dict(manifest=manifest, certificate=certificate)


def _document(path, code):
    try:
        value = loads_header(path.read_bytes())
    except (OSError, ValueError) as exc:
        raise CodecRefusal(code, f"{path.name}: cannot read JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise CodecRefusal(code, f"{path.name}: expected a JSON object")
    return value


def _tensor(source, name, dtype, code, size=None):
    try:
        value = source.rungs(name)
    except (KeyError, ValueError) as exc:
        raise CodecRefusal(code, f"{name}: cannot read tensor") from exc
    if value.dtype != np.dtype(dtype) or value.ndim != 1 or (size is not None and value.size != size):
        raise CodecRefusal(code, f"{name}: invalid dtype or shape")
    return value


def _unpack(bits, size):
    if size % 8 and int(bits[-1]) >> (size % 8):
        raise CodecRefusal("design_mask_mismatch", f"{DESIGN_A_MASK}: nonzero padding bits")
    return np.unpackbits(bits, count=size, bitorder="little").view(np.bool_)


def _check_table(seeding, source, manifest):
    seeded = seeding.get("per_voxel")
    table = _tensor(source, BETA_TABLE, "u1", "design_table_mismatch")
    digest = hashlib.sha256(table).hexdigest()
    if (not isinstance(seeded, dict) or digest != seeded.get("beta_sha256")
            or (manifest is not None and digest != manifest.get("beta_sha256"))):
        raise CodecRefusal("design_table_mismatch", f"{BETA_TABLE}: SHA-256 disagrees with the declared digest")
    return digest


def _check_record(record, *, blocks_checked, beta_digest, shard_digests, mask_digest):
    if not isinstance(record, dict) or record.get("mismatches") != []:
        raise CodecRefusal("design_mask_mismatch", "re-derivation record must carry an empty mismatches list")
    if record.get("beta_sha256") != beta_digest:
        raise CodecRefusal("design_table_mismatch", "re-derivation record disagrees with the beta table digest")
    if (not _is_int(record.get("blocks_checked"))
            or record != {"blocks_checked": blocks_checked, "mismatches": [], "scope": DESIGN_A_SCOPE,
                          "beta_sha256": beta_digest, "shard_design_a_mask_sha256": shard_digests,
                          DESIGN_A_DIGEST: mask_digest}):
        raise CodecRefusal("design_mask_mismatch", "re-derivation record differs from the stored column")


def _mask_digest(mask):
    return hashlib.sha256(np.packbits(mask, bitorder="little")).hexdigest()


def _block_shares(groups, mask):
    shares = np.empty(mask.size)
    seen: dict[tuple[int, str], tuple[int, int, int]] = {}
    counts: dict[tuple[int, str], tuple[int, int]] = {}
    for group in groups:
        w = group[0]["walkers"]
        first = w["span"][0]
        for b in w["blocks"]:
            key = b["v"], b["pool"]
            n, n_a, total = b["n"], b["n_A"], b["total"]
            summary = n_a, total, b["threshold"]
            if seen.setdefault(key, summary) != summary:
                raise CodecRefusal("design_table_mismatch", f"block {key} has conflicting totals across shards")
            count, selected = counts.get(key, (0, 0))
            stop = first + n
            counts[key] = count + n, selected + np.count_nonzero(mask[first:stop])
            shares[first:stop] = n_a / total
            first = stop
    for key, (count, selected) in counts.items():
        n_a, total, _ = seen[key]
        if count != total or selected != n_a:
            raise CodecRefusal("design_mask_mismatch", f"block {key}: mask selects {selected} of {count}, header states "
                               f"{n_a} of {total}")
    return shares, len(counts)


def checked_reference(header, meta, source, *, manifest=None, certificate=None):
    provenance = meta.get("provenance")
    seeding = provenance.get("seeding") if isinstance(provenance, dict) else None
    seeding = seeding if isinstance(seeding, dict) else {}
    beta_digest = _check_table(seeding, source, manifest)
    n = header["n_walkers"]
    groups = walker_set_spans(header["reference"]["designs"], n)
    bits = _tensor(source, DESIGN_A_MASK, "u1", "design_mask_mismatch", (n + 7) // 8)
    mask = _unpack(bits, n)
    shard_digests = []
    by_kind: dict[str, dict[str, Any]] = {}
    for group in groups:
        a, b = group[0]["walkers"]["span"]
        selected_a = mask[a:b]
        digest_a = _mask_digest(selected_a)
        shard_digests.append(digest_a)
        for d in group:
            selected = selected_a if d["kind"] == "walker" else ~selected_a
            digest = digest_a if d["kind"] == "walker" else _mask_digest(selected)
            wd = d["walkers"]
            if np.count_nonzero(selected) != wd["n"] or digest != wd["mask_sha256"] or digest_a != wd[DESIGN_A_DIGEST]:
                raise CodecRefusal("design_mask_mismatch", f"span {[a, b]}: {d['kind']} count or SHA-256 disagrees")
            density = by_kind.setdefault(d["kind"], d)
            if not (np.array_equal(density["rungs"], d["rungs"])
                    and np.array_equal(density["fractions"], d["fractions"])):
                raise CodecRefusal("design_table_mismatch", f"{d['kind']} density differs across shards")
    shares, blocks_checked = _block_shares(groups, mask)
    mask_digest = hashlib.sha256(bits).hexdigest()
    if manifest is not None and manifest.get(DESIGN_A_DIGEST) != mask_digest:
        raise CodecRefusal("design_mask_mismatch", f"{DESIGN_A_MASK}: SHA-256 disagrees with the manifest")
    record_inputs = dict(blocks_checked=blocks_checked, beta_digest=beta_digest,
                         shard_digests=shard_digests, mask_digest=mask_digest)
    _check_record(seeding.get(REDERIVATION), **record_inputs)
    if certificate is not None and REDERIVATION in certificate:
        _check_record(certificate[REDERIVATION], **record_inputs)
    logs = np.stack([_tensor(source, density_name(s), "<f8", "design_table_mismatch", n)
                     for s in range(header["n_segments"])])
    if not np.all(np.isfinite(logs)):
        raise CodecRefusal("design_table_mismatch", "reference log densities must be finite")
    for array in (mask, shares, logs):
        array.setflags(write=False)
    return SeededReference(mask, shares, logs)
