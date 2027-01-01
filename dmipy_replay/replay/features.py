"""The features a header requires (``requires``), and the one check every reader of an object's or a phantom's header runs.

A header may state ``requires``: the list of the features (strings, such as ``"sealed_pore_reuse/1"``) a reader must
implement to read the object right. A reader that does not implement one refuses the object by name
(``feature_not_supported``), naming the features it lacks and its own version; it never reads the object without the
feature (an object read without it would give a plausible number, not an error). ``requires`` absent or ``[]`` states no
feature: the object is read exactly as before. A ``requires`` that is not a list of strings is refused by name too
(``requires_invalid``).

The check (:func:`refuse_unsupported_features`) runs before any tensor or column is read, wherever a header is opened:
a ``.rpk`` file (local, Hub, windowed and by range), a columnar layout's ``manifest.json`` (``meta``) and its weight
column, a time-segment layout's ``manifest.json``, a weight column's own header and a ``.rph`` phantom (with every pack
it embeds).

Some features change WHAT an object's signal is, not only how a route reads it: a converted host whose sealed lumens'
walkers were removed (``sealed_pore_reuse/1``) or whose sheaths hold reused water (``myelin_water_reuse/1``) gives a
plausible but incomplete signal when its host walkers are read alone. Such a feature is implemented by ONE route
(:data:`ROUTE_FEATURES`: the reuse read, :mod:`~dmipy_replay.replay.reuse`), which states it when it opens a header;
every other route refuses it by name (``tissue_water_missing``), with the omitted water's share when the header
states the areas.

A pack whose host positions or field are stored with subtractive dither (``host_dither/1``) or whose field declares
linked channels (``linked_channels/1``) is read by the ``.rpk`` pack and columnar routes. The time-segment
layout, phantom and reference-open routes refuse these features by name.

A pack storing exact weighted-field values in escape sidecars requires
``weighted_field_escapes/1``. The pack and columnar routes decode those sidecars. Other
routes refuse the feature by name."""

from collections import defaultdict
from fractions import Fraction

REUSE_ROUTE = "reuse"
PACK_ROUTE = "pack"
COLUMNAR_ROUTE = "columnar"
COLUMNAR_REFERENCE_ROUTE = "columnar reference"

#: Exact weighted-field values stored beside a reserved zero code.
WEIGHTED_FIELD_ESCAPES = "weighted_field_escapes/1"
#: A positive escape payload was written under the feature declaration contract.
WEIGHTED_FIELD_ESCAPE_CONTRACT = "weighted_field_escape_contract"

#: The water omitted from the walk and the role of its area record in start_pools.pools.
_REUSED_WATER = {"sealed_pore_reuse/1": ("sealed-lumen water", "sealed_pore_reused"),
                 "myelin_water_reuse/1": ("myelin water", "sheath_water_reused")}

#: the routes that implement each feature
ROUTE_FEATURES = {"sealed_pore_reuse/1": (REUSE_ROUTE,), "myelin_water_reuse/1": (REUSE_ROUTE,),
                  "host_dither/1": (PACK_ROUTE, COLUMNAR_ROUTE), "linked_channels/1": (PACK_ROUTE, COLUMNAR_ROUTE),
                  WEIGHTED_FIELD_ESCAPES: (PACK_ROUTE, COLUMNAR_ROUTE, COLUMNAR_REFERENCE_ROUTE)}

ROUTE_FEATURES["position_integrals/2"] = (PACK_ROUTE,)

#: the features this reader implements (on the route :data:`ROUTE_FEATURES` names, where it names one); a header listing
#: any other is refused by name (``feature_not_supported``)
SUPPORTED_FEATURES = frozenset(ROUTE_FEATURES)

#: the header field the check reads
REQUIRES = "requires"

#: the refusals of this module, by name
REFUSALS = {
    "feature_not_supported": "the header requires a feature this reader does not implement: the object is not read "
                             "without it; read it with a reader that implements every feature it requires",
    "requires_invalid": "the header's requires is not a list of strings (the features a reader must implement)",
    "tissue_water_missing": "read the object on the reuse route to include this water",
}


class FeatureRefusal(ValueError):
    """A header refused by name; ``name`` is a key of :data:`REFUSALS`, ``where`` the object or phantom refused and
    ``features`` the features it requires that this reader does not implement (empty for ``requires_invalid``)."""

    def __init__(self, name, where, detail, features=()):
        if name not in REFUSALS:
            raise KeyError(name)
        self.name, self.where, self.detail, self.features = name, where, detail, tuple(features)
        super().__init__(f"{name}: {where}: {detail} ({REFUSALS[name]})")

    def __reduce__(self):
        return type(self), (self.name, self.where, self.detail, self.features)


def _water_areas(header):
    """Return the stated pool water areas by role, or None if the header cannot establish their sum."""
    starts = header.get("start_pools")
    pools = starts.get("pools") if isinstance(starts, dict) else None
    if not isinstance(pools, list) or not pools:
        return None
    areas: dict[str, Fraction] = defaultdict(Fraction)
    try:
        for pool in pools:
            role, area = pool["role"], pool["area"]
            if not isinstance(role, str) or isinstance(area, bool):
                return None
            value = Fraction(area)
            if value < 0:
                return None
            areas[role] += value
    except (KeyError, TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None
    return areas


def _missing_water_detail(header, missing):
    areas = _water_areas(header)
    reused = {role for _, role in _REUSED_WATER.values()}
    if areas is not None and not any(value > 0 for role, value in areas.items() if role not in reused):
        areas = None                    # only the missing waters are stated: their sum is not the tissue's water
    detail = []
    for feature in missing:
        water, role = _REUSED_WATER[feature]
        myelin = role == "sheath_water_reused"
        total = sum(value for kind, value in (areas or {}).items() if myelin or kind != "sheath_water_reused")
        if areas is None or role not in areas or not 0 < areas[role] <= total:
            detail.append(f"{water} is missing, and its share is unavailable from the pool areas in the header")
        else:
            scope = "tissue water" if myelin else "tissue water excluding myelin water"
            detail.append(f"{water} is missing ({float(areas[role] / total):.6%} of {scope})")
    return ". ".join(detail)


def refuse_unsupported_features(header, where, *, route=None):
    """Refuse, by name, the header ``header`` (a dict) of the object or phantom ``where`` if it requires a feature not in
    :data:`SUPPORTED_FEATURES` (``feature_not_supported``, naming every such feature in the order stated and this reader's
    version), a feature :data:`ROUTE_FEATURES` reserves to a route other than ``route`` (``tissue_water_missing`` for
    reuse, otherwise ``feature_not_supported``, naming the route that reads it), or states a ``requires`` that is not
    a list of strings (``requires_invalid``).
    ``requires`` absent or ``[]`` passes, and the header is not touched. ``route`` is the opening route's name (None: a
    route that implements no route feature)."""
    if not isinstance(header, dict) or REQUIRES not in header:
        return
    requires = header[REQUIRES]
    if not isinstance(requires, list) or not all(isinstance(f, str) for f in requires):
        raise FeatureRefusal("requires_invalid", where, f"{REQUIRES} = {requires!r}: a list of strings")
    missing = list(dict.fromkeys(f for f in requires if f not in SUPPORTED_FEATURES))
    if missing:
        from .. import __version__                     # lazy: this module is imported while the package initialises
        implemented = ", ".join(sorted(SUPPORTED_FEATURES)) or "none"
        raise FeatureRefusal("feature_not_supported", where,
                             f"the header requires {', '.join(missing)}, which dmipy-replay {__version__} does not "
                             f"implement (it implements: {implemented})", missing)
    elsewhere = list(dict.fromkeys(f for f in requires if route not in ROUTE_FEATURES[f]))
    if elsewhere:
        from .. import __version__
        routes = ", ".join(f"{f} by the {' or '.join(ROUTE_FEATURES[f])} read" for f in elsewhere)
        detail = (f"the header requires {', '.join(elsewhere)}, which dmipy-replay {__version__} implements "
                  f"on other routes ({routes}): read the object there")
        water = [f for f in elsewhere if f in _REUSED_WATER]
        if water:
            raise FeatureRefusal("tissue_water_missing", where, f"{_missing_water_detail(header, water)}. {detail}",
                                 elsewhere)
        raise FeatureRefusal("feature_not_supported", where, detail, elsewhere)


__all__ = ["WEIGHTED_FIELD_ESCAPES", "WEIGHTED_FIELD_ESCAPE_CONTRACT", "COLUMNAR_ROUTE", "PACK_ROUTE", "REFUSALS", "REQUIRES", "REUSE_ROUTE", "ROUTE_FEATURES", "SUPPORTED_FEATURES",
           "FeatureRefusal", "refuse_unsupported_features"]


def refuse_unkept_contact(meta):
    """Refuse a read of wall contact where the file says it did not keep it whole: a contact limit of nought and the writer's own sentence why
    (``provenance.wall_contact``). The stored contact is then no wall's true one, whatever route would read it."""
    why = (meta.get("provenance") or {}).get("wall_contact")
    limit = ((meta.get("replay_envelope") or {}).get("tissue") or {}).get("rho2_over_D_max")
    if isinstance(why, str) and why.strip() and not limit:
        raise ValueError(f"wall_contact_not_kept: {why.strip()}")
