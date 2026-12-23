# Position integral fixtures

The maker uses dmipy-sim's walk and build_replay_pack on free diffusion and
on water confined to an impermeable circular lumen. Every pack has 256 walkers
at 2.3 µm²/ms, square lobes of 2.5 ms, echo time 100 ms and stored edges for
separations of 10 and 80 ms. The two cylinder radii are 1 and 3 µm. The measured
signal in a fixture has Monte Carlo uncertainty. The free oracle is
exp(-D (gamma G delta)^2 (Delta - delta / 3)). The circular oracle is the
transverse Neumann eigenfunction propagator with one matrix exponential per
constant-gradient lobe. Run the maker with the position-integral writer and
refresh its checksums before changing the reader's fixture expectations.
