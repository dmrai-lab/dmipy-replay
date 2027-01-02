"""One step of a walk inside plates (1), a tube (2) or a ball (3) of half width 1, mirrored at the wall, with no molecule drawn: an operator on functions of the radius."""
import numpy as np

#: the lengths our walks take, over sqrt(6 D dt), each with its chance: together the second, fourth and sixth moment of a Gaussian step
TWO_LENGTHS = ((np.sqrt((5 - np.sqrt(10)) / 3), 0.5 + 1 / np.sqrt(10)), (np.sqrt((5 + np.sqrt(10)) / 3), 0.5 - 1 / np.sqrt(10)))
ONE_LENGTH = ((1.0, 1.0),)


def flights(dims, length, nodes, angles):
    """``(r, [(weights, contact, cosine, values) of each node])``: from ``r`` every direction of a step, the contact it makes (twice what it overshoots, at each
    bounce), the cosine of the angle it turned about the middle, and the matrix that takes a function on the nodes to where it ends."""
    from scipy.interpolate import CubicSpline

    u, wu = np.polynomial.legendre.leggauss(angles if dims == 2 else angles ** 2 // 4)
    if dims == 2:
        turn = (np.arange(angles) + 0.5) * np.pi / angles
        across = length * np.sqrt(1 - u ** 2)[:, None]
        steps, weights = np.stack([(across * np.cos(turn)).ravel(), (across * np.sin(turn)).ravel()]), np.repeat(wu / 2 / angles, angles)
    else:
        steps, weights = np.stack([length * u, length * np.sqrt(1 - u ** 2) * (dims == 3)]), wu / 2
    r = np.sin(np.linspace(0, np.pi / 2, nodes))
    r[0] = 0.0
    basis, found = CubicSpline(r, np.eye(nodes)), []
    for start in r:
        here, move, met = np.stack([np.full(weights.size, start), np.zeros(weights.size)]), steps.copy(), np.zeros(weights.size)
        for _ in range(200):
            out = np.flatnonzero(((here + move) ** 2).sum(0) > 1 + 1e-14)
            if not out.size:
                break
            p, v = here[:, out], move[:, out]
            A, B, C = (v ** 2).sum(0), (p * v).sum(0), np.minimum((p ** 2).sum(0) - 1, 0)
            s = (np.sqrt(B ** 2 - A * C) - B) / A
            wall = p + s * v
            wall /= np.sqrt((wall ** 2).sum(0))
            rest = (1 - s) * v
            beyond = (rest * wall).sum(0)
            met[out] += 2 * beyond
            here[:, out], move[:, out] = wall, rest - 2 * beyond * wall
        end = here + move
        far = np.sqrt((end ** 2).sum(0))
        found.append((weights, met, end[0] / np.maximum(far, 1e-300), basis(np.minimum(far, 1))))
    return r, found


def mean_over_the_pore(dims, r, values):
    from scipy.interpolate import CubicSpline

    x, w = np.polynomial.legendre.leggauss(100)
    x, w = (x + 1) / 2, w / 2
    return dims * (w * x ** (dims - 1)) @ CubicSpline(r, values)(x)
