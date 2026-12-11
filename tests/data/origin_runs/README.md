These are the extracted members of two writer-built columnar layouts of the same 64 walkers in
two interleaved shards and two storage windows. The coded layout stores three
field links in the first shard and two in the second. `shard-0.rpk` and
`shard-1.rpk` are the writer's inputs to coded consolidation. The float layout
has the same rows and unquantised coefficients. The reader tests verify the shard
hashes directly and the archive hashes by assembling the committed layout members
in memory.

Run `python make_fixture.py WRITER_CHECKOUT WORK_DIR OUTPUT_DIR` with the
simulation writer revision that introduced origin-run consolidation installed.
The maker verifies that checkout's recorded source walk, gives its substrate
spec a public identifier, and calls the writer's replay-pack build and
consolidation functions. It writes the two source shards alongside the layout archives
and their checksums.
