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
it embeds)."""

#: the features this reader implements; a header listing any other is refused by name (``feature_not_supported``)
SUPPORTED_FEATURES = frozenset()

#: the header field the check reads
REQUIRES = "requires"

#: the refusals of this module, by name
REFUSALS = {
    "feature_not_supported": "the header requires a feature this reader does not implement: the object is not read "
                             "without it; read it with a reader that implements every feature it requires",
    "requires_invalid": "the header's requires is not a list of strings (the features a reader must implement)",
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


def refuse_unsupported_features(header, where):
    """Refuse, by name, the header ``header`` (a dict) of the object or phantom ``where`` if it requires a feature not in
    :data:`SUPPORTED_FEATURES` (``feature_not_supported``, naming every such feature in the order stated and this reader's
    version) or states a ``requires`` that is not a list of strings (``requires_invalid``). ``requires`` absent or ``[]``
    passes, and the header is not touched."""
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


__all__ = ["REFUSALS", "REQUIRES", "SUPPORTED_FEATURES", "FeatureRefusal", "refuse_unsupported_features"]
