"""Independent pair-step walks used to check reversible binding in closed cells."""

import numpy as np

from dmipy_replay.replay.replay import ReplayPack


def encounters(shape, radius, diffusivity, unit_step, duration, count, seed, *, on_wall=False):
    """Walk reflecting planes or a disk and return sparse, unthinned wall encounters."""
    rng = np.random.default_rng(seed)
    dt = unit_step ** 2 / (6 * diffusivity)
    n_steps = int(np.ceil(duration / dt))
    if shape == "planes":
        position = rng.uniform(-radius, radius, count)
        if on_wall:
            position = np.copysign(radius, position)
    elif shape == "disk":
        theta = rng.uniform(0, 2 * np.pi, count)
        radial = np.ones(count) if on_wall else np.sqrt(rng.random(count))
        position = radius * radial[:, None] * np.column_stack((np.cos(theta), np.sin(theta)))
    else:
        raise ValueError(f"unknown reflecting cell {shape!r}")

    short, long = unit_step * np.sqrt((5 + np.array([-1, 1]) * np.sqrt(10)) / 3)
    records = []
    for step in range(n_steps):
        length = np.where(rng.random(count) < 0.5 - 1 / np.sqrt(10), long, short)
        z = rng.uniform(-1, 1, count)
        if shape == "planes":
            target = position + length * z
            hit = np.flatnonzero(abs(target) > radius)
            local_time = 2 * (abs(target[hit]) - radius)
            face = (target[hit] > 0).astype(np.uint8)
            target[hit] -= np.sign(target[hit]) * local_time
            position = target
        else:
            theta = rng.uniform(0, 2 * np.pi, count)
            transverse = length * np.sqrt(1 - z * z)
            direction = transverse[:, None] * np.column_stack((np.cos(theta), np.sin(theta)))
            position, hit, local_time = _reflect_disk(position, direction, radius)
            face = np.zeros(hit.size, np.uint8)
        row = np.full(hit.size, step, np.uint32)
        records.append((hit, row, local_time, face))
    return records, dt, n_steps * dt


def _reflect_disk(position, step, radius):
    target = position + step
    outside = np.flatnonzero(np.linalg.norm(target, axis=1) > radius)
    current = position[outside]
    displacement = step[outside]
    contact = np.zeros(outside.size)
    active = np.arange(outside.size)
    for _ in range(16):
        if not active.size:
            break
        direction = displacement / np.linalg.norm(displacement, axis=1)[:, None]
        radial = np.sum(current * direction, axis=1)
        distance = np.sqrt(np.maximum(0, radial ** 2 + radius ** 2 - np.sum(current ** 2, axis=1))) - radial
        normal = (current + distance[:, None] * direction) / radius
        remainder = displacement - distance[:, None] * direction
        overshoot = np.maximum(0, np.einsum("ij,ij->i", remainder, normal))
        contact[active] += 2 * overshoot
        current = radius * (1 - 4 * np.finfo(float).eps) * normal
        displacement = remainder - 2 * overshoot[:, None] * normal
        target[outside[active]] = current + displacement
        again = np.linalg.norm(target[outside[active]], axis=1) > radius
        current, displacement, active = current[again], displacement[again], active[again]
    else:
        if active.size:
            raise ValueError("disk_reflection_overflow")
    return target, outside, contact


def write_record(records, dt, duration, diffusivity, count, K, substrate):
    """Assemble banded contact from the independent encounter records."""
    walker, step, local_time, _ = (np.concatenate(parts) for parts in zip(*records))

    # Integrate each step of the cumulative contact against the sine basis.
    frequencies = np.pi * np.arange(1, K + 1)
    elapsed = (step + 0.5) * dt / duration
    bridge = np.empty((count, K))
    for k, frequency in enumerate(frequencies):
        coeff = local_time * np.cos(frequency * elapsed) * np.sqrt(2 * duration) / frequency
        bridge[:, k] = -np.bincount(walker, coeff, minlength=count)
    arrays = {
        "pos_x": np.zeros((count, 2)),
        "blt_start": np.zeros(count),
        "blt_endpoint": -np.bincount(walker, local_time, minlength=count),
        "blt_bridge_dst": bridge,
    }
    channels = dict(boundary_local_time={"T": duration, "K": K})
    block_steps = max(1, int(round(duration / (32 * dt))))
    meta = dict(substrate=substrate.to_dict(), compression=dict(channels=channels),
                walk_params=dict(diffusivity=diffusivity, T_max=duration,
                                 block={"h": block_steps * dt}, windows={"n": 1, "T": duration}))
    return ReplayPack(arrays, meta)


def walked_in(records, dt, diffusivity, count, times, kappa, tau, seed, *, initially_bound=False):
    """Run the binding transition during each reflecting physics step, advancing its physical clock."""
    rng = np.random.default_rng(seed)
    state = np.zeros((count, len(times)), bool)
    clock = rng.exponential(tau, count) if initially_bound else np.zeros(count)
    if initially_bound:
        state[:] = times[None, :] < clock[:, None]
    for step, (walker, _, contact, _) in enumerate(records):
        if not walker.size:
            continue
        x = kappa * contact / diffusivity
        accept = rng.random(walker.size) < -np.expm1(-x)
        w = walker[accept]
        end = clock[w] + (step + 1) * dt
        enter = end - rng.uniform(0, dt, w.size)
        leave = enter + rng.exponential(tau * np.exp(x[accept] / 2))
        clock[w] += np.maximum(leave - end, 0)
        state[w] |= (enter[:, None] <= times) & (times < leave[:, None])
    return state


def finite_volume_share(radius, diffusivity, kappa, tau, times, start, *, n_cells=96, dimension=1):
    """Conservative diffusion and reversible surface flux on a reflecting half-slab or disk."""
    edges = np.linspace(0, radius, n_cells + 1)
    width = edges[1]
    volume = np.diff(edges ** dimension) / dimension
    area = edges ** (dimension - 1)
    capacity = np.r_[volume, area[-1] * kappa * tau]
    conductance = np.r_[diffusivity * area[1:-1] / width,
                        area[-1] / (1 / kappa + width / (2 * diffusivity))]
    root = np.sqrt(capacity)
    i = np.arange(n_cells)
    cross = conductance / (root[i] * root[i + 1])
    diagonal = -(np.r_[conductance, 0.0] + np.r_[0.0, conductance]) / capacity
    rates, basis = np.linalg.eigh(np.diag(diagonal) + np.diag(cross, 1) + np.diag(cross, -1))
    free = np.r_[volume / volume.sum(), 0.0]
    bound = np.r_[np.zeros(n_cells), 1.0]
    distribution = {"free": free, "bound": bound, "equilibrium": capacity / capacity.sum()}[start]
    modes = basis.T @ (distribution / root)
    return (np.exp(np.outer(times, rates)) * modes) @ (basis[-1] * root[-1])
