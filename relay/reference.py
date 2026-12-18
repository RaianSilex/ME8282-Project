from math import gamma

import numpy as np
from scipy.special import betainc


def trajectory(t, route):
    w = 2 * np.pi / route.period
    angle = w * np.asarray(t)
    s, c = np.sin(angle), np.cos(angle)
    s2, c2 = np.sin(2 * angle), np.cos(2 * angle)
    r = np.stack((route.x_radius * (1 - c), route.y_radius * s,
                  route.z_base + route.z_rise / 2 * (1 - c) + route.z_ripple * s2), axis=-1)
    v = w * np.stack((route.x_radius * s, route.y_radius * c,
                      route.z_rise / 2 * s + 2 * route.z_ripple * c2), axis=-1)
    a = w**2 * np.stack((route.x_radius * c, -route.y_radius * s,
                         route.z_rise / 2 * c - 4 * route.z_ripple * s2), axis=-1)
    return r, v, a


def validate_transfer(route, transfer):
    a, b = transfer.load
    c, d = transfer.unload
    if not 0 <= a < b <= c < d <= route.period:
        raise ValueError("Expected ordered, nonoverlapping transfer windows within one cycle.")
    if min(transfer.load_shape, transfer.unload_shape) < 3 or transfer.payload_fraction < 0:
        raise ValueError("Use beta shape >= 3 and a nonnegative payload.")


def _gate(phase, window):
    return (phase >= window[0]) & (phase < window[1])


def _pulse(phase, window, shape):
    duration = window[1] - window[0]
    u = np.clip((phase - window[0]) / duration, 0, 1)
    density = gamma(2 * shape) / gamma(shape)**2 * (u * (1 - u))**(shape - 1)
    return betainc(shape, shape, u), density / duration


def schedule(t, route, transfer, empty_mass):
    phase = np.mod(t, route.period)
    loaded, in_rate = _pulse(phase, transfer.load, transfer.load_shape)
    unloaded, out_rate = _pulse(phase, transfer.unload, transfer.unload_shape)
    payload = empty_mass * transfer.payload_fraction
    return (empty_mass + payload * (loaded - unloaded), payload * in_rate,
            payload * out_rate, _gate(phase, transfer.load), _gate(phase, transfer.unload))
