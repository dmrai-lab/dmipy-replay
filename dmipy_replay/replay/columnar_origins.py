"""Resolve consolidated rows to their original dither runs and shard-local field tensors."""
from collections import defaultdict
from functools import cached_property
from types import SimpleNamespace
from typing import Any
import re

import numpy as np

from . import host_dither as hd
from .field import CHANNEL_NAMES, ISO_CHANNEL_NAMES, _susc_path_expanded_names


def _invalid(where, detail):
    return hd.HostCodingRefusal("host_dither_runs_invalid", f"{where}: {detail}")


class ColumnarOrigins:
    @classmethod
    def open(cls, layout):
        meta = layout.meta
        comp = meta["compression"]
        field = (comp.get("channels") or {}).get("susc_field_basis") or {}
        col = meta.get("columnar") or {}
        name = col.get("origin_runs")
        pos = comp.get("dither")
        features = set(meta.get("requires") or ())
        if name is None and not (pos or field.get("origin_runs") or
                                features.intersection((hd.FEATURE_HOST_DITHER, hd.FEATURE_LINKED_CHANNELS))):
            return None
        shards = col.get("origin_shards")
        tensor = layout.columns.get(name)
        if not tensor or tensor["per_row"] or not isinstance(shards, list) or not shards:
            raise _invalid(layout.uri, "missing columnar.origin_runs tensor or columnar.origin_shards")
        for record in (pos, field if field.get("origin_runs") is not None else None):
            if record is not None and record.get("origin_runs") != name:
                raise _invalid(layout.uri, "codec origin_runs does not reference columnar.origin_runs")
        return cls(layout, name, shards, pos, field, features)

    def __init__(self, layout, name, shards, pos, field, features):
        self.layout, self.name, self.shards = layout, name, shards
        self.positions = pos is not None
        self.field = field.get("origin_runs") is not None
        self.position_edges, self.field_edges = [], []
        names = set()
        for shard in shards:
            count = shard["n_walkers"]
            pm = shard["susc_field_basis"]
            position_dither = shard["position_dither"]
            if self.positions != (position_dither is not None) or self.field != (pm is not None):
                raise _invalid(layout.uri, "origin shard disagrees with the layout's position or field codec")
            self.position_edges.append(self._edges(position_dither, hd.POSITION_LABEL, count))
            self.field_edges.append(self._edges((pm or {}).get("dither"), hd.FIELD_LABEL, count))
            if pm is not None:
                if hd.FEATURE_LINKED_CHANNELS in features and not isinstance(pm.get("linked"), list):
                    raise hd.HostCodingRefusal("linked_channel_invalid", f"{layout.uri}: missing shard linked list")
                names.update(_susc_path_expanded_names(pm))
        if hd.FEATURE_LINKED_CHANNELS in features and not self.field:
            raise hd.HostCodingRefusal("linked_channel_invalid", f"{layout.uri}: missing origin field descriptor")
        self.field_dither = any(edges is not None for edges in self.field_edges)
        if hd.FEATURE_HOST_DITHER in features and not (self.positions or self.field_dither):
            raise _invalid(layout.uri, "host_dither/1 requires a source dither descriptor")
        self.names = CHANNEL_NAMES if any(n.startswith("aniso_G") for n in names) else ISO_CHANNEL_NAMES

    def _edges(self, record, label, count):
        if record is None:
            return None
        hd.check_record(record, label, self.layout.uri)
        ends = np.cumsum([r[2] for r in record["runs"]], dtype=np.uint64)
        if int(ends[-1]) != count:
            raise _invalid(self.layout.uri, f"{label} source dither runs do not cover the shard")
        return ends

    @cached_property
    def runs(self):
        runs = self.layout.columns_over([self.name], [(0, 0)])[self.name]
        if runs.ndim != 2 or runs.shape[1] != 4 or runs.dtype != np.uint64:
            raise _invalid(self.layout.uri, "origin_runs must have four uint64 columns")
        row, shard, source, count = runs.T
        sizes = np.asarray([s["n_walkers"] for s in self.shards], dtype=np.uint64)
        if (np.any(shard >= len(sizes)) or np.any(count == 0) or
                not np.array_equal(row, np.cumsum(count) - count) or int(np.sum(count)) != self.layout.n_rows or
                np.any(source > sizes[shard]) or np.any(count > sizes[shard] - source)):
            raise _invalid(self.layout.uri, "origin_runs do not cover the layout or exceed a shard's rows")
        return runs

    def _spans(self, ranges):
        """Intersect the selected ranges with origin runs, retaining output row offsets."""
        by_shard = defaultdict(list)
        in_order = []
        output = 0
        starts = self.runs[:, 0]
        for lo, hi in ranges:
            first = max(0, int(np.searchsorted(starts, lo, side="right")) - 1)
            stop = int(np.searchsorted(starts, hi))
            for row, shard, source, count in self.runs[first:stop].tolist():
                start, end = max(row, lo), min(row + count, hi)
                if start < end:
                    source_start = source + start - row
                    size = end - start
                    by_shard[shard].append((source_start, source_start + size, output))
                    in_order.append((shard, source_start, size))
                    output += size
        return by_shard, in_order, output

    def _dither_run(self, record, edges, start, count):
        i = int(np.searchsorted(edges, start, side="right"))
        if start + count > int(edges[i]):
            raise _invalid(self.layout.uri, "origin run crosses a source dither run boundary")
        seed, first, _ = record["runs"][i]
        offset = start - int(edges[i - 1]) if i else start
        return [seed, first + offset, count]

    def _field_columns(self, shard, modes):
        origin = self.shards[shard]
        field = origin["susc_field_basis"]
        for name, column in origin["field_columns"].items():
            band = re.fullmatch(r"susc_path_dct_b(\d+)(?:u\d+)?", name.rsplit("/", 1)[-1])
            if band and field["container"][int(band[1])]["modes"][0] >= modes:
                continue
            yield name, column

    def field_storage(self, modes):
        """Column names and the largest shard's per-row byte count before fetching origins."""
        names: set[str] = set()
        per_shard = []
        for shard in range(len(self.shards)):
            columns = [(name, c) for name, c in self._field_columns(shard, modes) if c["per_row"]]
            names.update(name for name, _ in columns)
            per_shard.append(sum(int(np.prod(c["shape"][1:], dtype=np.int64)) * np.dtype(c["dtype"]).itemsize
                                 for _, c in columns))
        return sorted(names), max(per_shard)

    def _field_plan(self, layout, groups, prefixes, modes):
        plans = {}
        for shard, spans in groups.items():
            ranges: list[tuple[int, int]] = []
            for start, end, _ in spans:
                if ranges and ranges[-1][1] == start:
                    ranges[-1] = (ranges[-1][0], end)
                else:
                    ranges.append((start, end))
            columns: dict[str, dict[str, Any]] = {prefix: {} for prefix in prefixes}
            for name, column in self._field_columns(shard, modes):
                window, delim, base = name.rpartition("/")
                if window + delim in columns:
                    columns[window + delim][base] = layout._plain_jobs(column, ranges)
            for prefix, plan in columns.items():
                plans[shard, prefix] = plan
        return plans

    def attach(self, layout, arrays, comp, ranges, prefixes, modes):
        """Gather source rows in one field batch and attach ordinary replay tensors and dither keys."""
        groups, in_order, n = self._spans(ranges)
        row_names = []
        if self.positions:
            runs = [self._dither_run(self.shards[s]["position_dither"], self.position_edges[s], start, size)
                    for s, start, size in in_order]
            record = dict(self.shards[0]["position_dither"], runs=runs)
            for prefix in prefixes:
                w = int(prefix[1:-1]) if prefix else 0
                key = prefix + hd.POSITION_KEY
                arrays[key] = hd.row_keys(record, n, w, layout.uri) if n else np.empty((0, 2), np.uint64)
                arrays[prefix + hd.POSITION_STRIDE] = np.asarray(layout.K)
                row_names.append(key)
            # Keys travel with windows and walker slices.
            comp["dither"] = record if n else self.shards[0]["position_dither"]

        if not (modes and self.field):
            return row_names
        pm = comp["channels"]["susc_field_basis"]
        pm.update(channels=list(self.names), n_ch=len(self.names), dtype="float64")
        pm.pop("origin_runs")
        if self.field_dither:
            descriptors = {}
            for shard in groups:
                if self.field_edges[shard] is not None:
                    source = self.shards[shard]["susc_field_basis"]
                    descriptors[str(shard)] = {k: source[k] for k in ("channels", "linked", "linked_check", "dither")
                                               if k in source}
            pm["origin_dither"] = descriptors
            arrays[hd.FIELD_ORIGIN] = np.repeat(np.array([s for s, _, _ in in_order], dtype=np.intp),
                                                np.array([size for _, _, size in in_order], dtype=np.intp))
            row_names.append(hd.FIELD_ORIGIN)

        groups = {shard: sorted(spans) for shard, spans in groups.items()}
        plans = self._field_plan(layout, groups, prefixes, modes)
        jobs = [job for columns in plans.values() for plan in columns.values() for job in plan[0]]
        raws = iter(layout.src.read_many(jobs))
        for prefix in prefixes:
            field_name = prefix + "susc_path_dct"
            arrays[field_name] = np.zeros((n, len(self.names), modes), np.float64)
            row_names.append(field_name)
            if self.field_dither:
                key = prefix + hd.FIELD_BLOCK
                arrays[key] = np.zeros(n, dtype=np.intp)
                row_names.append(key)

        for (shard, prefix), columns in plans.items():
            spans = groups[shard]
            dest = np.concatenate([np.arange(out, out + end - start) for start, end, out in spans])
            source_pm = self.shards[shard]["susc_field_basis"]
            field = {name: layout._decode_plain(*plan, raws) for name, plan in columns.items()}
            if source_pm.get("dither") is not None:
                record = source_pm["dither"]
                runs = [self._dither_run(record, self.field_edges[shard], a, b - a) for a, b, _ in spans]
                window = int(prefix[1:-1]) if prefix else 0
                field[hd.FIELD_KEY] = hd.row_keys(dict(record, runs=runs), len(dest), window, layout.uri)
            pack = SimpleNamespace(arrays=field, meta={"compression": {"channels": {"susc_field_basis": source_pm}}})
            coefficients, names = hd.decode_field(pack, modes=modes)
            if source_pm.get("dither") is not None:
                steps = field["susc_path_scale"]
                arrays[prefix + hd.field_origin_scales(shard)] = steps
                if steps.ndim == 3:
                    arrays[prefix + hd.FIELD_BLOCK][dest] = field["band_block"]
            arrays[prefix + "susc_path_dct"][np.ix_(dest, [self.names.index(c) for c in names])] = coefficients
        return row_names
