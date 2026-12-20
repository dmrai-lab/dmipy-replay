"""Maker: pickle a built PGSE (protocol 4) with the package on sys.path[0] (argv[1] = source root, argv[2] = out)."""
import pickle, sys, numpy as np
sys.path.insert(0, sys.argv[1])
import dmipy_replay
from dmipy_replay.sequences import pgse
assert dmipy_replay.__file__.startswith(sys.argv[1]), dmipy_replay.__file__
seq = pgse(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), 0.010, 0.030, bvalues=np.array([1e9, 2e9]), n_t=200)
open(sys.argv[2], "wb").write(pickle.dumps(seq, protocol=4))
