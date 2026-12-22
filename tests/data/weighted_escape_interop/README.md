# Weighted-field exact-value fixture

The simulator's normal pack builder wrote both packs from a synthetic two-window cylinder walk.
A deliberately underestimated pilot maximum makes 33 values exceed the coded range.
The legacy file was assembled before the declaration contract. The current file
states the required feature and stores the same weighted tensor bytes. Both
files use synthetic substrate labels in their metadata.

Run `make_fixture.py <output directory>` in an environment with the simulator
checkout and its test helpers on the Python path. The script uses the simulator's decoder
to export all modes for both groups and both windows. It checks the stored exact
values against the original walk and, when the legacy pack is present, checks
that its codes and sidecars agree with the new pack. The reader tests use the
committed files offline and verify their SHA-256 digests.
