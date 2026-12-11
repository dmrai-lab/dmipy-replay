# Columnar writer interop fixtures

The `fixed` and `coded` directories are complete writer output from revision
`823f4fbe`. Both use the same four `tests/fixtures/columnar_set` shards (312
walkers in four voxels), augmented with the weight and field helpers used by
the writer's `tests/test_columnar_layout.py`. The output includes packed
positions, contact and field, as well as an events stream and a weight column.

Generation used the test module's `_add_column`, `_with_field`, `_layout`,
`write_production_certificate` and `ORDER`. Each object was written with
`LayoutWriter`, a 1 MiB part cap, and that certificate. Finalization used
`codec=None` for `fixed` and the default codec for `coded`, with one codec
worker. The fixture ID was set to `columnar-set-fixture`. The writer's header
callback set a generic fixture citation and kept only the basenames of the
substrate provenance and wall input paths. It omitted the source code commit
from the fixture metadata.

The writer's `verify_shard_set` checked 312 rows, four shards and 68 source
tensors in each object. The reader test checks the published member hashes
and independently reconstructs and hashes the band tensors in source order.
