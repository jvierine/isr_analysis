"""Add provisional local parameter errors to an unchanged calibrated fit."""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.linalg import eigh


def read_json(path):
    with h5py.File(path) as f:
        return json.loads(bytes(f["json_utf8"][:]))


def precision_modes(normal):
    scale = np.sqrt(np.maximum(np.diag(normal), np.finfo(float).tiny))
    eigenvalue, vectors = eigh(normal / scale[:, None] / scale[None, :])
    measured = eigenvalue > 1e-9 * eigenvalue[-1]
    return scale, vectors[:, measured] / np.sqrt(eigenvalue[measured]), vectors[:, ~measured]


def propagate(gradient, modes):
    scale, measured, unresolved = modes
    gradient = gradient / scale
    error = np.linalg.norm(gradient @ measured, axis=1)
    unsupported = np.linalg.norm(gradient @ unresolved, axis=1) > 1e-4 * np.linalg.norm(gradient, axis=1)
    error[unsupported] = np.nan
    return error


def export(normal_path, calibrated_path, output):
    replay = read_json(normal_path)
    fit = read_json(calibrated_path)
    normal_by_beam = {b["id"]: b for b in replay["beams"]}
    assert set(normal_by_beam) == {b["id"] for b in fit["beams"]}
    locals_count = sum(b["local_count"] for b in normal_by_beam.values())
    normal = np.zeros((locals_count + 2, locals_count + 2))
    indices = {}
    start = 0
    for beam_id, b in normal_by_beam.items():
        count = b["local_count"]
        idx = np.r_[np.arange(start, start+count), locals_count, locals_count+1]
        indices[beam_id] = idx
        normal[np.ix_(idx, idx)] += np.array(b["normal"]).reshape(count+2, count+2) / b["residual_scale"]**2
        start += count
    modes = precision_modes(normal)
    tmp = output.with_suffix(".partial.h5")
    with h5py.File(calibrated_path) as original, h5py.File(tmp, "w") as target:
        for key, value in original.attrs.items():
            target.attrs[key] = value
        for key in original:
            original.copy(key, target)
        u = target.create_group("parameter_uncertainty")
        u.attrs.update(method="Local data-only Huber-weighted Jacobian; joint shared H and beam-specific spline controls",
                       qualification="Provisional one-sigma working estimates. Conditional on fixed gain, background and model; correlated ACF errors and nonlinear coverage not calibrated.",
                       fit_status=replay["status"], start_utc_s=fit["start_utc_s"])
        for b in fit["beams"]:
            beam_id = b["id"]
            saved = normal_by_beam[beam_id]
            idx = indices[beam_id]
            altitude = np.asarray(b["altitude_km"])
            n = len(altitude)
            assert len(saved["weights"]) == n
            g = u.create_group(beam_id)
            g.attrs.update(azimuth_deg=b["azimuth_deg"], elevation_deg=b["elevation_deg"],
                           replay_max_sigma=saved["replay_max_sigma"])
            g["altitude_km"] = altitude
            grad = np.zeros((n, len(normal)))
            for k, (source, name, unit) in enumerate((
                    ("ne_m3", "ne_std_m3", "m^-3"),
                    ("ti_k", "ti_std_k", "K"),
                    ("te_k", "te_std_k", "K"),
                    ("velocity_m_s", "velocity_los_std_m_s", "m/s"))):
                grad.fill(0)
                for row, weights in enumerate(saved["weights"]):
                    for control, weight in weights:
                        grad[row, idx[4*control+k]] = weight * (1000 if k == 3 else b[source][row])
                g[name] = propagate(grad, modes)
                g[name].attrs["units"] = unit
            grad.fill(0)
            grad[:, -2:] = saved["h_gradient"]
            h_std = propagate(grad, modes)
            prescribed = np.all(grad == 0, axis=1) & (np.asarray(b["h_fraction"]) == 0)
            h_std[prescribed] = np.nan
            h_std[np.all(grad == 0, axis=1)] = np.nan
            g["h_fraction_std"] = h_std
            g["h_fraction_prescribed"] = prescribed
    tmp.replace(output)


if __name__ == "__main__":
    export(*map(Path, sys.argv[1:]))
