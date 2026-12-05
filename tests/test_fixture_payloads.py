"""A fixture whose metadata was rewritten keeps every tensor byte: the bytes after its safetensors header are pinned.

``field.rpk``'s metadata named the writer's temporary directory in its surface and provenance file paths; the paths
were cut to the bare file names and nothing else moved. Its payload's sha256 is the one it had before."""
import hashlib
import json
from pathlib import Path

DATA = Path(__file__).parent / "data"

PAYLOADS = {"field.rpk": ("bd655ec826891365135c20bc91a47b26c613e7f22a87e065001fc0f58e1530f1", 25024)}


def test_rewritten_fixtures_keep_their_tensor_payload_byte_for_byte():
    for name, (digest, size) in PAYLOADS.items():
        blob = (DATA / name).read_bytes()
        n = int.from_bytes(blob[:8], "little")
        header = json.loads(blob[8:8 + n])
        payload = blob[8 + n:]
        assert (hashlib.sha256(payload).hexdigest(), len(payload)) == (digest, size), name
        assert max(t["data_offsets"][1] for k, t in header.items() if k != "__metadata__") == size, name
