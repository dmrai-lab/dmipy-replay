"""The ``bitshuffle-zlib`` and ``bitshuffle-zstd-3/1`` codecs of a band range, and the array that reads them.

A band range of the integer band container (positions, boundary local time, field modes) may be stored under a ``codec``
named in its ``container`` entry (replay-pack-spec, CODEC_REGISTRY.md, "Container option: codec"). ``"bitshuffle-zlib"`` holds
the range's integers ``q`` -- the values of the fixed-width container, without the offset -- as zigzag integers in an 8-bit
lane (``bits <= 8``) or a 16-bit lane, bit-transposed in blocks of 4096 elements and deflated per chunk of
``chunk_walkers`` walkers, with a table of the chunks' byte offsets, so that a walker prefix is the chunks that cover it.
``"bitshuffle-zstd-3/1"`` is the same bit-transposed planes compressed with zstd level 3 (the ``3`` of the id) in place of
zlib; a future codec is a new id, never a silent change. The decoded integers are the fixed-width container's, bit for bit.

:func:`encode_chunks` and :func:`decode_chunks` are the codec; :class:`CodecRange` is a stored range read as an array of
those integers (decoded when asked, a row range from the chunks that hold it); :func:`expand` turns a pack's stored tensors
into the arrays the readers take. Standard library ``zlib`` and NumPy, plus the declared ``zstandard>=0.25`` for the zstd
codec -- the ONE zstd path, imported lazily at the first coded-block decode, so a ``shard_set/1`` read never touches it.
"""
from __future__ import annotations

import re
import zlib
from typing import Any

import numpy as np

CODEC = "bitshuffle-zlib"
#: zstd level 3 over the same bit-shuffled planes: the same bit transpose, zstd in place of zlib. The id is written
#: exactly so; a future codec is a new id, never a silent change of this one.
ZSTD_CODEC = "bitshuffle-zstd-3/1"
ZSTD_LEVEL = 3
CODECS = (CODEC, ZSTD_CODEC)
BLOCK = 4096
PLANE_BYTES = BLOCK // 8
DEFAULT_LEVEL = 6

#: the tensors of a coded range: ``<prefix><base>_b<i>z<bits>`` (the chunk streams) and ``..._chunks`` (their byte offsets)
_STREAM = re.compile(r"^(?P<prefix>(?:s\d+/)?)(?P<base>pos_[xyz]|blt|susc_path_dct)_b(?P<i>\d+)z(?P<bits>\d+)$")

#: the deepest range the codec reads: 17 to 24 bits are held in the 32-bit lane
MAX_BITS = 24


def lane_bits(bits):
    """The lane of a range of ``bits`` bits: 8 up to 8 bits, 16 up to 16 bits, 32 for 17 to 24 bits."""
    b = int(bits)
    if b > MAX_BITS:
        raise ValueError(f"the {CODEC} codec holds ranges of at most {MAX_BITS} bits; got {b}")
    return 8 if b <= 8 else (16 if b <= 16 else 32)


def lane_dtype(bits):
    """The signed integer type that holds the range's values: int8, int16 or int32 by the lane."""
    return np.dtype({8: np.int8, 16: np.int16, 32: np.int32}[lane_bits(bits)])


def _lane_unsigned(w):
    return {8: np.uint8, 16: np.uint16, 32: np.uint32}[int(w)]


def refuse_unknown(meta):
    """Raise unless every band range ``meta`` declares with a ``codec`` names one this module implements."""
    for where, ranges in container_ranges(meta):
        for i, r in enumerate(ranges):
            if not isinstance(r, dict):
                raise ValueError(f"{where}[{i}] must be a range object")
            c = r.get("codec")
            if c is not None and c not in CODECS:
                raise ValueError(f"{where}[{i}].codec {c!r} is not a container codec this reader implements "
                                 f"({', '.join(CODECS)}); refusing the pack by that name")
            if c is not None:
                cw = r.get("chunk_walkers")
                if not isinstance(cw, int) or cw < 1 or cw & (cw - 1):
                    raise ValueError(f"{where}[{i}].chunk_walkers must be a power of two, got {cw!r}")
            elif "chunk_walkers" in r:
                raise ValueError(f"{where}[{i}] states chunk_walkers without a codec")


def container_ranges(meta):
    """``[(where, ranges), ...]``: the band containers a pack's metadata declares (positions, boundary local time, field
    modes), each the list of its range entries."""
    cx = (meta or {}).get("compression") or {}
    ch = cx.get("channels") or {}
    out: list[tuple[str, list[dict[str, Any]]]] = []
    positions = cx.get("container")
    if isinstance(positions, dict):
        ranges = positions.get("ranges")
        if positions.get("kind") != "one_step":
            raise ValueError(f"compression.container.kind: unsupported {positions.get('kind')!r}")
        if not isinstance(ranges, list) or len(ranges) != 3 or any(not isinstance(axis, list) for axis in ranges):
            raise ValueError("compression.container.ranges: one_step requires one range list per position axis")
        out.extend((f"compression.container.ranges[{axis}]", entries) for axis, entries in enumerate(ranges))
    elif positions:
        out.append(("compression.container", positions))
    for channel in ("boundary_local_time", "susc_field_basis"):
        block = ch.get(channel) or {}
        container = block.get("container")
        if block.get("declared") == "absent" or not container:
            continue
        if isinstance(container, dict):
            raise ValueError(f"compression.channels.{channel}.container.kind: unsupported {container.get('kind')!r}")
        out.append((f"{channel}.container", container))
    return out


def without_codec(meta):
    """``meta`` with the ``codec`` and ``chunk_walkers`` of every band range removed: the metadata of the same pack held
    as decoded (fixed-width) ranges."""
    import copy
    out = copy.deepcopy(meta)
    for _, ranges in container_ranges(out):
        for r in ranges:
            r.pop("codec", None)
            r.pop("chunk_walkers", None)
    return out


def zigzag(q, bits):
    """The unsigned integers of the signed ``q`` in the lane of ``bits``: ``0, -1, 1, -2, ...`` -> ``0, 1, 2, 3, ...``."""
    x = np.asarray(q).astype(np.int64)
    return ((x << 1) ^ (x >> 63)).astype(_lane_unsigned(lane_bits(bits)))


def unzigzag(u, bits):
    """The inverse of :func:`zigzag`, as the signed type of the lane. The zigzag is undone in the lane's own unsigned
    dtype -- ``(u >> 1) ^ (all ones where bit 0 is set)``, the two's-complement ``-(u & 1)`` without widening -- and only
    then reinterpreted as the lane's signed type: the values are the same as the int64 route's, bit for bit."""
    x = np.asarray(u)
    if x.dtype.kind != "u":
        x = x.astype(_lane_unsigned(lane_bits(bits)))
    ones = np.iinfo(x.dtype).max
    return ((x >> 1) ^ ((x & 1) * ones)).astype(lane_dtype(bits))


def _bitshuffle_lib():
    """The optional ``bitshuffle`` C library where it imports -- an optional fast path for the bit transpose, never
    required: NumPy is the path that must always work -- else None. The C library writes byte-identical planes."""
    try:
        import bitshuffle
    except ImportError:
        return None
    return bitshuffle


def _transpose(u):
    """The bit planes of the lane array ``u`` (``(n,)``, a multiple of :data:`BLOCK` long): per block, plane ``p`` (bit ``p``
    of every element) packed little-endian, planes in order of ``p``; ``(blocks * lane * 512,)`` uint8. The optional
    ``bitshuffle`` C library writes the same bytes where it imports."""
    w = 8 * u.dtype.itemsize
    lib = _bitshuffle_lib()
    if lib is not None:
        out = np.asarray(lib.bitshuffle(np.ascontiguousarray(u).reshape(-1, BLOCK), block_size=BLOCK))
        return (out if out.dtype == np.uint8 else out.view(np.uint8)).reshape(-1)
    b = np.unpackbits(u.astype(u.dtype.newbyteorder("<")).view(np.uint8).reshape(-1, BLOCK, w // 8), axis=2, bitorder="little")
    return np.packbits(b.transpose(0, 2, 1), axis=2, bitorder="little").reshape(-1)


def _untranspose(buf, w):
    """The lane array of the planes ``buf`` of lane width ``w``: the inverse of :func:`_transpose`. The optional
    ``bitshuffle`` C library reads the same bytes where it imports."""
    packed = np.frombuffer(buf, np.uint8).reshape(-1, w, PLANE_BYTES)
    dt = _lane_unsigned(w)
    lib = _bitshuffle_lib()
    if lib is not None:
        lanes = packed.reshape(-1).view(np.dtype(dt).newbyteorder("<"))
        return lib.bitunshuffle(lanes, block_size=BLOCK).astype(dt, copy=False)
    planes = np.unpackbits(packed, axis=2, bitorder="little")
    u = planes[:, 0].astype(dt)
    for p in range(1, w):
        u |= planes[:, p].astype(dt) << dt(p)
    return u.reshape(-1)


# -------------------------------------------------------------------------------------------------------- zstd frames
class CodecUnavailable(ValueError):
    """``codec_unavailable: <codec id> needs <package>``: a coded block of ``codec id`` is to be decoded and its one zstd
    path, the declared ``zstandard>=0.25`` package, is not importable. Refused by exactly that name; the block is never
    decoded another way."""
    name = "codec_unavailable"

    def __init__(self, codec_id, package):
        self.codec = codec_id
        super().__init__(f"codec_unavailable: {codec_id} needs {package}")


def _zstd_module():
    """The declared ``zstandard>=0.25`` package, imported lazily here -- at the first coded-block decode, so a
    ``shard_set/1`` read never touches it -- or None when it is not importable. It is the ONE zstd path: no other
    implementation is bound, on any platform."""
    try:
        import zstandard
    except ImportError:
        return None
    return zstandard


def _zstd_compress(data, level=ZSTD_LEVEL):
    """The zstd frame of ``data`` at ``level`` (the ``bitshuffle-zstd-3/1`` id fixes level 3)."""
    mod = _zstd_module()
    if mod is None:
        raise CodecUnavailable(ZSTD_CODEC, "zstandard")
    return mod.ZstdCompressor(level=int(level)).compress(bytes(data))


def _zstd_decompress(data, max_output):
    """The decompressed bytes of the zstd frame ``data`` (at most ``max_output`` of them)."""
    mod = _zstd_module()
    if mod is None:
        raise CodecUnavailable(ZSTD_CODEC, "zstandard")
    return mod.ZstdDecompressor().decompressobj().decompress(bytes(data))


def _check_codec(codec_id):
    if codec_id not in CODECS:
        raise ValueError(f"codec must be one of {CODECS}, got {codec_id!r}")
    return codec_id


def _compress(codec_id, data, level):
    if codec_id == ZSTD_CODEC:
        return _zstd_compress(data, ZSTD_LEVEL)          # the id states the level: 3
    return zlib.compress(data, level)


def _decompress(codec_id, data, max_output=None):
    if codec_id == ZSTD_CODEC:
        if max_output is None:
            raise ValueError("a zstd chunk is always inflated against its expected length")
        return _zstd_decompress(data, max_output)
    return zlib.decompress(data)


def encode_chunks(q, bits, chunk_walkers, *, level=DEFAULT_LEVEL, codec=CODEC):
    """The stored form of a band range: ``(stream, chunks)``, the compressed chunks one after the other (uint8 ``(S,)``)
    and their byte offsets (int64 ``(n_chunks + 1,)``). ``q`` is the range's signed integers, walker-leading
    (``(n_w, m)`` or ``(n_w, n_ch, m)``); a chunk is ``chunk_walkers`` walkers, their elements in C order. ``codec``
    names the compression of the transposed planes (``level`` is its level for ``bitshuffle-zlib``; the zstd codec's id
    states its own)."""
    _check_codec(codec)
    q = np.asarray(q)
    cw = int(chunk_walkers)
    if cw < 1 or cw & (cw - 1):
        raise ValueError(f"chunk_walkers must be a power of two, got {chunk_walkers}")
    n = q.shape[0]
    flat = q.reshape(n, -1)
    lo = -(1 << (lane_bits(bits) - 1))
    if q.size and (flat.min() < lo or flat.max() >= -lo):
        raise ValueError(f"a value of the range does not fit its {lane_bits(bits)}-bit lane")
    parts, off = [], [0]
    for c in range(0, n, cw):
        u = zigzag(flat[c:c + cw].reshape(-1), bits)
        pad = (-len(u)) % BLOCK
        if pad:
            u = np.concatenate([u, np.zeros(pad, u.dtype)])
        parts.append(_compress(codec, _transpose(u).tobytes(), level))
        off.append(off[-1] + len(parts[-1]))
    stream = np.frombuffer(b"".join(parts), np.uint8) if parts else np.zeros(0, np.uint8)
    return stream, np.asarray(off, np.int64)


class NonzeroPadding(ValueError):
    """A coded packed chunk has nonzero bits outside its logical band data."""


def decode_chunks(stream, chunks, bits, chunk_walkers, n_walkers, tail, start=0, stop=None, *, codec=CODEC,
                  check_padding=False):
    """The integers of walkers ``start:stop`` of a coded range of ``n_walkers`` walkers, ``(stop - start,) + tail``, int8,
    int16 or int32 by the lane: the chunks that cover those walkers are inflated, the others not read. ``stream`` may hold
    only the leading bytes of the stored stream, as many as the chunks asked for need. ``codec`` names the compression
    of the transposed planes. With ``check_padding``, validate unused lane bits in every inflated chunk."""
    _check_codec(codec)
    stop = n_walkers if stop is None else min(int(stop), n_walkers)
    start = max(int(start), 0)
    tail = tuple(int(t) for t in tail)
    per = int(np.prod(tail, dtype=np.int64))
    out = np.empty((max(stop - start, 0),) + tail, lane_dtype(bits))
    if stop <= start:
        return out
    cw = int(chunk_walkers)
    chunks = np.asarray(chunks, np.int64)
    if isinstance(stream, (bytes, bytearray, memoryview)):
        stream = np.frombuffer(stream, np.uint8)
    buf = memoryview(np.asarray(stream, np.uint8))
    w = lane_bits(bits)
    for c in range(start // cw, -(-stop // cw)):
        rows = min(cw, n_walkers - c * cw)
        n_el = rows * per
        want = w * PLANE_BYTES * -(-n_el // BLOCK)
        a, b = int(chunks[c]), int(chunks[c + 1])
        if b > len(buf):
            raise ValueError(f"chunk {c} ends at byte {b}, the stream holds {len(buf)}")
        try:
            raw = _decompress(codec, buf[a:b], want)
        except CodecUnavailable:
            raise                                    # refused by name, never decoded another way
        except (zlib.error, ValueError) as e:
            raise ValueError(f"chunk {c} of a {codec} range does not inflate: {e}") from e
        if len(raw) != want:
            raise ValueError(f"chunk {c} of a {codec} range inflates to {len(raw)} bytes, {want} expected")
        if check_padding and bits < w:
            planes = np.frombuffer(raw, np.uint8).reshape(-1, w, PLANE_BYTES)
            if np.any(planes[:, bits:]):
                raise NonzeroPadding(f"chunk {c} has nonzero bits above its {bits}-bit band values")
        lanes = _untranspose(raw, w)
        if check_padding and np.any(lanes[n_el:]):
            raise NonzeroPadding(f"chunk {c} has nonzero bitshuffle padding")
        q = unzigzag(lanes[:n_el], bits).reshape((rows,) + tail)
        lo, hi = max(start, c * cw), min(stop, c * cw + rows)
        out[lo - start:hi - start] = q[lo - c * cw:hi - c * cw]
    return out


def pack_fixed(q, bits):
    """The fixed-width container's tensor of the integers ``q`` (walker-leading, last axis the bands): int8 / int16 for 8 / 16
    bits, else the bit-packed uint8 rows of ``q + 2**(bits - 1)``, most significant bit first (the inverse of
    :func:`~dmipy_replay.replay.compression.unpack_bits`)."""
    q = np.asarray(q)
    if bits in (8, 16):
        return q.astype(np.int8 if bits == 8 else np.int16)
    lead, m = q.shape[:-1], q.shape[-1]
    u = (q.astype(np.int64) + (1 << (bits - 1))).reshape(-1, m)
    bitsmat = ((u[:, :, None] >> np.arange(bits - 1, -1, -1)[None, None, :]) & 1).astype(np.uint8)
    pad = (-m) % 8
    if pad:
        bitsmat = np.concatenate([bitsmat, np.zeros((len(u), pad, bits), np.uint8)], axis=1)
    packed = np.packbits(bitsmat.reshape(len(u), -1), axis=1)[:, :-(-m * bits // 8)]
    return packed.reshape(lead + (packed.shape[1],))


class CodecRange:
    """A band range stored under a coded ``codec``, read as the array of its integers (int8 or int16,
    ``(n_walkers, [n_ch,] m)``): the tensor the fixed-width container's unpacked range is. Decoded when asked; a row
    slice inflates only the chunks that hold it, and ``np.asarray`` decodes it whole, once. ``stream`` may be the leading
    bytes of the stored stream when only a walker prefix is held (``n_held`` walkers)."""

    def __init__(self, stream, chunks, *, bits, chunk_walkers, n_walkers, tail, n_held=None, codec=CODEC):
        self.stream = (np.frombuffer(stream, np.uint8) if isinstance(stream, (bytes, bytearray, memoryview))
                       else np.asarray(stream, np.uint8))
        self.chunks = np.asarray(chunks, np.int64)
        self.bits, self.chunk_walkers = int(bits), int(chunk_walkers)
        self.codec = _check_codec(codec)
        self.n_total = int(n_walkers)
        self.n_held = self.n_total if n_held is None else int(n_held)
        self.tail = tuple(int(t) for t in tail)
        self.shape = (self.n_held,) + self.tail
        self.ndim = len(self.shape)
        self.dtype = lane_dtype(bits)
        self._full = None

    def __len__(self):
        return self.n_held

    @property
    def nbytes(self):
        """Bytes of the decoded integers."""
        return int(np.prod(self.shape, dtype=np.int64)) * self.dtype.itemsize

    @property
    def stored_nbytes(self):
        """Bytes the stored chunks of the held walkers take."""
        return int(self.chunks[-(-self.n_held // self.chunk_walkers)])

    def rows(self, start, stop):
        """The integers of walkers ``start:stop`` (a view of the whole decode once that is held)."""
        if self._full is not None:
            return self._full[start:stop]
        return decode_chunks(self.stream, self.chunks, self.bits, self.chunk_walkers, self.n_total, self.tail, start,
                             min(stop, self.n_held), codec=self.codec)

    def __array__(self, dtype=None, copy=None):
        if self._full is None:
            self._full = self.rows(0, self.n_held)
            self._full.flags.writeable = False
        return self._full if dtype is None else self._full.astype(dtype)

    def __getitem__(self, idx):
        idx = idx if isinstance(idx, tuple) else (idx,)
        first, rest = idx[0], idx[1:]
        if isinstance(first, slice) and first.step in (None, 1):
            start, stop, _ = first.indices(self.n_held)
            block = self.rows(start, stop)
            return block[(slice(None),) + rest] if rest else block
        if isinstance(first, (int, np.integer)):
            r = int(first) % self.n_held if first < 0 else int(first)
            block = self.rows(r, r + 1)[0]
            return block[rest] if rest else block
        return np.asarray(self)[idx]

    def prefix(self, n):
        """The range of the first ``n`` walkers (a view of the same stored bytes)."""
        return CodecRange(self.stream, self.chunks, bits=self.bits, chunk_walkers=self.chunk_walkers, n_walkers=self.n_total,
                          tail=self.tail, n_held=min(int(n), self.n_held), codec=self.codec)

    def fixed_width(self):
        """The same integers in the fixed-width container's layout (:func:`pack_fixed`)."""
        return pack_fixed(np.asarray(self), self.bits)

    def __reduce__(self):
        return (_rebuild, (self.stream, self.chunks, self.bits, self.chunk_walkers, self.n_total, self.tail, self.n_held,
                           self.codec))


def _rebuild(stream, chunks, bits, chunk_walkers, n_walkers, tail, n_held, codec):
    return CodecRange(stream, chunks, bits=bits, chunk_walkers=chunk_walkers, n_walkers=n_walkers, tail=tail, n_held=n_held,
                      codec=codec)


def is_stored_range(name):
    """Whether ``name`` is a chunk stream or chunk table of a coded range."""
    return bool(_STREAM.match(name) or (name.endswith("_chunks") and _STREAM.match(name[:-len("_chunks")])))


def _field_channels(field_meta):
    """The channels of the field basis a pack declares: its ``n_ch``, or the length of its ``channels`` list."""
    if "n_ch" in field_meta:
        return int(field_meta["n_ch"])
    if field_meta.get("channels"):
        return len(field_meta["channels"])
    raise ValueError("the field channel declares neither n_ch nor channels: the shape of its coded modes is unknown")


def _range_entry(meta, base, i):
    cx = (meta or {}).get("compression") or {}
    ch = cx.get("channels") or {}
    if base.startswith("pos_"):
        ranges, n_ch = cx.get("container"), 1
        if isinstance(ranges, dict):
            ranges = ranges["ranges"]["xyz".index(base[-1])]
    elif base == "blt":
        ranges, n_ch = (ch.get("boundary_local_time") or {}).get("container"), 1
    else:
        f = ch.get("susc_field_basis") or {}
        ranges, n_ch = f.get("container"), _field_channels(f)
    if not ranges or i >= len(ranges):
        raise ValueError(f"the tensor {base}_b{i}z.. names a band range the metadata does not declare")
    r = ranges[i]
    k0, k1 = r["bands"] if "bands" in r else r["modes"]
    return r, n_ch, int(k1 - k0)


def expand(arrays, meta, n_walkers=None):
    """``arrays`` with every coded range's chunk stream and chunk table replaced by a :class:`CodecRange` under the name the
    fixed-width container gives the range (:func:`~dmipy_replay.replay.compression.range_name`), the others as they are;
    ``arrays`` itself when it holds no coded range. A tensor of a coded range the metadata does not declare as
    ``bitshuffle-zlib``, or at another depth, is refused. ``n_walkers`` is the pack's walkers (read from its per-walker
    tensors when absent)."""
    names = [k for k in arrays if _STREAM.match(k)]
    positions = ((meta or {}).get("compression") or {}).get("container")
    refuse_unknown(meta)
    if not names and not isinstance(positions, dict):
        return arrays
    from .compression import range_name
    out = {k: v for k, v in arrays.items() if not is_stored_range(k)}
    for k in names:
        m = _STREAM.match(k)
        base, i, bits = m["base"], int(m["i"]), int(m["bits"])
        r, n_ch, width = _range_entry(meta, base, i)
        declared = r.get("codec")
        if declared not in CODECS or int(r["bits"]) != bits:
            want = f"the {declared!r} range" if declared in CODECS else f"the {CODEC} range"
            raise ValueError(f"tensor {k!r} is not {want} the metadata declares ({r})")
        if f"{k}_chunks" not in arrays:
            raise ValueError(f"tensor {k!r} has no chunk table {k + '_chunks'!r}")
        n_w = n_walkers if n_walkers is not None else _walkers_of(arrays, m["prefix"], meta)
        chunks = np.asarray(arrays[f"{k}_chunks"])
        cw = int(r["chunk_walkers"])
        if chunks.dtype != np.int64 or chunks.shape != (-(-n_w // cw) + 1,):
            raise ValueError(f"{k}_chunks must be int64 ({-(-n_w // cw) + 1},) for {n_w} walkers in chunks of {cw}, "
                             f"got {chunks.dtype} {chunks.shape}")
        tail = (n_ch, width) if base == "susc_path_dct" else (width,)
        out[m["prefix"] + range_name(base, i, bits)] = CodecRange(arrays[k], chunks, bits=bits, chunk_walkers=cw,
                                                                  n_walkers=n_w, tail=tail, codec=declared)
    if isinstance(positions, dict):
        _expand_one_step_positions(out, meta["compression"]["K"], positions)
    return out


def _expand_one_step_positions(arrays, bands, container):
    """Expose one-step positions through the existing per-axis band reader."""
    from .compression import POSITION_AXES, range_name

    rounding = container.get("rounding")
    if rounding not in (None, "nearest", "dither"):
        raise ValueError(f"compression.container.rounding: unsupported {rounding!r}")
    prefixes = [key[:-len("pos_x_ends")] for key in arrays if key.rsplit("/", 1)[-1] == "pos_x_ends"]
    if "" not in prefixes:
        raise ValueError("one_step positions: missing pos_x_ends")
    for prefix in prefixes:
        step_name, scale_name = prefix + "pos_step", prefix + "pos_band_scale"
        if scale_name in arrays and step_name not in arrays:
            continue  # An already expanded view.
        if step_name not in arrays:
            raise ValueError(f"one_step positions: missing {step_name}")
        step = np.asarray(arrays.pop(step_name))
        if step.dtype != np.float64 or step.shape != (1,) or not np.isfinite(step[0]) or step[0] <= 0:
            raise ValueError(f"one_step positions: {step_name} must store one positive finite float64 step")
        n_walkers = arrays[prefix + "pos_x_ends"].shape[0]
        for axis, ranges in zip(POSITION_AXES, container["ranges"]):
            ends = prefix + axis + "_ends"
            if ends not in arrays or arrays[ends].shape != (n_walkers, 2) or prefix + axis in arrays:
                raise ValueError(f"one_step positions: {ends} must store two endpoints per walker")
            covered = 0
            for i, entry in enumerate(ranges):
                start, stop = entry["bands"]
                bits = entry["bits"]
                where = f"compression.container.ranges for {axis}[{i}]"
                if start != covered or not start < stop <= bands:
                    raise ValueError(f"{where}: bands must continue from {covered} through at most {bands}")
                name = prefix + range_name(axis, i, bits)
                shape = (n_walkers, stop - start)
                if bits == 0:
                    if rounding == "dither" or entry.get("codec") is not None or name in arrays:
                        raise ValueError(f"{where}: invalid absent band range")
                    arrays[name] = np.broadcast_to(np.int8(0), shape)
                elif name not in arrays or arrays[name].shape != shape:
                    raise ValueError(f"{where}: missing or malformed tensor {name}")
                covered = stop
            if covered != bands:
                raise ValueError(f"compression.container.ranges for {axis}: covers {covered} of {bands} bands")
        arrays[scale_name] = np.broadcast_to(step.reshape(1, 1, 1), (1, len(POSITION_AXES), bands))


def _walkers_of(arrays, prefix, meta):
    for k in ("pos_x_ends", "pos_y_ends", "pos_z_ends", "pos_x", "blt_start", "blt_start_e0", "spin_weights", "comp_static"):
        if prefix + k in arrays:
            return int(np.shape(arrays[prefix + k])[0])
    n = ((meta or {}).get("walk_params") or {}).get("n_walkers")
    if n is None:
        raise ValueError("a coded range needs the pack's walker count: no per-walker tensor and no walk_params.n_walkers")
    return int(n)


_FIXED = re.compile(r"^(?P<prefix>(?:s\d+/)?)(?P<base>pos_[xyz]|blt|susc_path_dct)_b(?P<i>\d+)(?:u(?P<bits>\d+))?$")


def encode_ranges(arrays, meta, *, codec, chunk_walkers, level=DEFAULT_LEVEL):
    """``(arrays, meta)`` of the same pack with every fixed-width band range stored under ``codec`` in chunks of
    ``chunk_walkers`` walkers: each range's tensor replaced by its chunk stream and chunk table, its ``container`` entry naming
    the codec and the chunk size. The decoded integers, the scales and every other tensor are unchanged. A range that is
    already coded is refused."""
    import copy
    from .compression import _load_range, range_name
    _check_codec(codec)
    if any(_STREAM.match(k) for k in arrays):
        raise ValueError("the pack already stores a band range under a codec")
    meta = copy.deepcopy(meta)
    for _, ranges in container_ranges(meta):
        for r in ranges:
            r["codec"], r["chunk_walkers"] = codec, int(chunk_walkers)
    out, n_coded = {}, 0
    for k, v in arrays.items():
        m = _FIXED.match(k)
        if not m:
            out[k] = v
            continue
        n_coded += 1
        t = np.asarray(v)
        bits = int(m["bits"]) if m["bits"] else 8 * t.dtype.itemsize
        r, n_ch, width = _range_entry(meta, m["base"], int(m["i"]))
        if int(r["bits"]) != bits:
            raise ValueError(f"tensor {k!r} holds {bits}-bit bands, the metadata declares {r['bits']}")
        if m["base"] == "susc_path_dct":
            q = np.swapaxes(np.asarray(_load_range(np.swapaxes(t, 1, 2), bits, width)), 1, 2)
        else:
            q = np.asarray(_load_range(t, bits, width))
        stream, chunks = encode_chunks(q, bits, chunk_walkers, level=level, codec=codec)
        name = f"{m['prefix']}{m['base']}_b{int(m['i'])}z{bits}"
        out[name], out[f"{name}_chunks"] = stream, chunks
    if not n_coded:
        raise ValueError("the pack holds no integer band range to store under a codec (its bands are in the float container)")
    return out, meta
