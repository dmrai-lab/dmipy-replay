"""The terms a stored walk may be used under, and the one line that says them when a pack is opened.

Two licences can stand in a header. ``pack_license`` is the walk's own: what a reader of the pack may do with it.
``source_license``, in older headers ``license``, is the one of the shape that was walked, which somebody else may have
published. A pack's ``license`` gives the first, its ``source_license`` the second. A header may also keep the walk's own terms under ``license`` and no others; they are known by
what they forbid, so a wide licence there is never taken for the walk's.
"""
import logging
import os

#: the terms of a walk whose file does not state them; never the licence of its shape
NOT_STATED = "terms not in this file: see the dataset"
#: set to ``quiet`` this environment variable leaves the line out
SETTING = "DMIPY_REPLAY_TERMS"
_LOG = logging.getLogger("dmipy_replay.terms")
_SAID: set[str | None] = set()


def _research_only(terms):
    return bool(terms) and "-NC-" in terms


def _stated(meta):
    return meta.get("pack_license") or (meta["license"] if _research_only(meta.get("license")) else None)


def walk_license(meta):
    """The walk's own terms, or :data:`NOT_STATED`."""
    return _stated(meta) or NOT_STATED


def source_license(meta):
    """The licence of the shape that was walked, or None where the header names none beside the walk's."""
    other = meta.get("source_license") or meta.get("license")
    return None if other == _stated(meta) else other


def _by_name(terms):
    """The research licence among a header's alternatives, as people write it: ``CC BY-NC-SA 4.0``."""
    name = next(part for part in terms.split(" OR ") if _research_only(part)).strip()
    words = name.split("-")
    return f"CC {'-'.join(words[1:-1])} {words[-1]}" if name.startswith("CC-BY-") else name


def _dataset(source):
    """``owner/name`` of a pack read from the Hub, or None."""
    text = str(source)
    if not text.startswith("hf://"):
        return None
    return "/".join(text[len("hf://"):].split("/")[:2]).split("@")[0]


def say(meta, source):
    """Log the terms of a walk, once a session for each dataset. It blocks nothing.

    Free for research alone: said in the header's own terms. That a licence for other use is to be had is said only where the
    header offers one. Not stated in a pack from the Hub: said, with the dataset. Any other terms, and a file of one's own
    without any, are not remarked on."""
    if os.environ.get(SETTING) == "quiet":
        return
    terms, dataset = _stated(meta), _dataset(source)
    page = None if dataset is None else f"https://huggingface.co/datasets/{dataset}"
    offer = meta.get("pack_license_url")
    if _research_only(terms) and (offer or "LicenseRef-Commercial" in terms):
        line = (f"This walk is free for research and teaching ({_by_name(terms)}); use in a product or paid service needs a licence: "
                f"{offer or page or 'LICENSING.md'}")
    elif _research_only(terms):
        line = f"This walk is not for commercial use ({_by_name(terms)}); terms: {page or 'in its header'}"
    elif not terms and page is not None:
        line = f"The terms of this walk are not in its file, but in its dataset: {page}"
    else:
        return
    key = dataset or meta.get("pack_license_url")
    if key not in _SAID:
        _SAID.add(key)
        _LOG.warning(line)


def shape_of(meta):
    """The walls of a pack's substrate in a few words: ``sphere``, ``477 cylinders``."""
    substrate = meta.get("substrate")
    walls = substrate.get("walls") if isinstance(substrate, dict) else None
    if walls is None:
        return "shape not stated"
    count: dict[str, list[int]] = {}
    for wall in walls:
        surface = wall["surface"]
        centers = (surface.get("instances") or {}).get("centers")
        count.setdefault(surface["kind"].replace("_", " "), []).append(1 if centers is None else len(centers))
    # the walls of a sheath share their middles: the most of one wall is the number of objects
    return " and ".join(kind if max(n) == 1 else f"{max(n):,} {kind}{'es' if kind.endswith('sh') else 's'}" for kind, n in count.items()) or "no walls"


def in_words(name, meta, walkers):
    """What ``repr`` shows of a pack: its id, size, shape and terms."""
    span = (meta.get("walk_params") or {}).get("T_max")
    size = f"{walkers:,} walkers" + ("" if span is None else f", {1e3 * float(span):.4g} ms")
    return f"<{name} {meta.get('id') or 'without id'}: {size}; {shape_of(meta)}; {walk_license(meta)}>"
