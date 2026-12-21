"""Lossless metadata columns in the replay pack container."""

import hashlib

import numpy as np

from .container import loads_header

VERSION = "0.8"
PREFIX = "rpk_meta:"
WEIGHTED = ("compression", "channels", "weighted_field")
WEIGHTS = ("compression", "channels", "permeability_weights", "header")
CONTACT = ("fidelity", "surface_quantisation_sums")
WALL = ("substrate", "walls", "*", "surface", "instances")
SOURCE = ("compression", "channels", "susceptibility_grid", "source")
G_CALIBRATION = ("provenance", "g_channel", "calibration")

PATHS = (
    WEIGHTED + ("steps",),
    WEIGHTED + ("pilot", "a_max"),
    WEIGHTED + ("groups", "*", "selector", "g-subset/1"),
    WEIGHTED + ("ordinary_counter_runs",),
    WEIGHTS + ("reference", "designs", "*", "walkers", "blocks"),
    CONTACT + ("blocks", "keys"),
    CONTACT + ("weight",),
    CONTACT + ("weight_sq",),
    *(CONTACT + (measure, key) for measure in ("change", "signal")
      for key in ("weighted_sum", "weighted_sq_sum", "weighted_sq_sq_sum")),
    ("provenance", "seeding", "pieces"),
    ("provenance", "seeding", "start_counts"),
    ("provenance", "g_channel", "subset"),
    G_CALIBRATION,
    ("start_pools", "pools"),
    *(WALL + (key,) for key in ("centers", "radii")),
    *(SOURCE + (key,) for key in ("centers", "inner_radii", "outer_radii")),
    WEIGHTS + ("sealed_objects",),
)

DTYPES = {"F64": np.dtype("<f8"), "I64": np.dtype("<i8"), "U64": np.dtype("<u8"), "U8": np.dtype("u1")}


def _members(node, pattern, path=()):
    """Yield the parent, member key and concrete path for each selected field."""
    key, *tail = pattern
    if key == "*":
        if isinstance(node, list):
            for index, value in enumerate(node):
                yield from _members(value, tail, (*path, str(index)))
    elif isinstance(node, dict) and key in node:
        current = (*path, key)
        if tail:
            yield from _members(node[key], tail, current)
        else:
            yield node, key, current


def _pointer(path):
    return "/" + "/".join(key.replace("~", "~0").replace("/", "~1") for key in path)


def _tensor_name(path):
    # The separator also keeps these file-global tensors outside the window namespaces.
    return PREFIX + _pointer(path)[1:].replace("/", ":")


def _is_optional_record(path, value):
    # An assembled pack may describe the selection rule here instead of listing counts.
    return path == G_CALIBRATION and isinstance(value, dict) and "tensor" not in value


def references(meta, tensors):
    """Check the declared layout, returning the metadata fields that require a payload."""
    current = meta.get("rpk_schema_version") == VERSION
    declared = {}
    for pattern in PATHS:
        for parent, key, path in _members(meta, pattern):
            reference = parent[key]
            name = _tensor_name(path)
            if not current:
                if isinstance(reference, dict) and "tensor" in reference:
                    raise ValueError(f"header_column_wrong_version: {_pointer(path)} ({name})")
                continue
            if _is_optional_record(path, reference):
                continue
            if not isinstance(reference, dict):
                raise ValueError(f"header_column_inline: {_pointer(path)} ({name}) requires a column reference")
            if set(reference) != {"tensor", "sha256", "shape", "dtype"}:
                raise ValueError(f"header_column_descriptor: {_pointer(path)} ({name})")
            dtype, shape = reference["dtype"], reference["shape"]
            if (reference["tensor"] != name or not isinstance(dtype, str) or dtype not in DTYPES
                    or not isinstance(shape, list) or not shape
                    or any(type(size) is not int or size < 0 for size in shape)):
                raise ValueError(f"header_column_descriptor: {_pointer(path)} ({name})")
            if name not in tensors:
                raise ValueError(f"header_column_missing: {_pointer(path)} ({name})")
            descriptor = tensors[name]
            if isinstance(descriptor, dict) and (descriptor.get("dtype") != dtype or descriptor.get("shape") != shape):
                raise ValueError(f"header_column_descriptor: {_pointer(path)} ({name})")
            declared[name] = (parent, key)
    for name in tensors:
        if name.startswith(PREFIX) and name not in declared:
            refusal = "header_column_unreferenced" if current else "header_column_wrong_version"
            raise ValueError(f"{refusal}: {name}")
    return declared


def resolve(tensor, reference):
    """Check the shape, dtype and payload digest before interpreting a metadata column."""
    name = reference["tensor"]
    dtype = reference["dtype"]
    if tensor.dtype != DTYPES[dtype] or reference["shape"] != list(tensor.shape) or (
            dtype == "U8" and tensor.ndim != 1):
        raise ValueError(f"header_column_descriptor: {name}")
    if hashlib.sha256(tensor).hexdigest() != reference["sha256"]:
        raise ValueError(f"header_column_sha256_mismatch: {name}")
    if dtype != "U8":
        return tensor.tolist()
    try:
        value = loads_header(tensor.tobytes().decode("utf-8"))
    except ValueError as error:
        raise ValueError(f"header_column_payload: {name}") from error
    if not isinstance(value, list):
        raise ValueError(f"header_column_payload: {name} must encode a JSON array")
    return value



def read_pack_container(path, *, admit=None):
    """Read a pack's tensors and verified logical metadata from safetensors.

    An optional admission callback can apply the consumer's replay requirements
    to the restored metadata. The inline layout retains its header-only admission.
    """
    from .container import read_safetensors

    meta, columns = {}, {}

    def inspect(header, descriptors):
        nonlocal meta, columns
        meta = loads_header(header.get("rpk") or header.get("json") or "{}")
        columns = references(meta, descriptors)
        if admit is not None and not columns:
            meta = admit(meta, descriptors)

    arrays, _ = read_safetensors(path, validate_header=inspect)
    for name, (parent, key) in columns.items():
        parent[key] = resolve(arrays.pop(name), parent[key])
    if admit is not None and columns:
        meta = admit(meta, arrays)
    return arrays, meta
