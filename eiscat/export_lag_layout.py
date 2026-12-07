"""Export numerical EISCAT experiment tables for the native Rust analysis."""
import argparse
import hashlib
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat

MODES = {
    "bella-vhf": (28946, 2, "d15d3a843786a9ba2ee48f813850f218f7426ee29d31a5901bcbc106212793aa"),
    "beata23-uhf": (321319, 1, "72917a70dea0c3e94d7acd6fc42ff2f47059b6d20625a196d978dfb1891cf566"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    length, blocks, expected = MODES[args.mode]
    with args.source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"Unexpected response table SHA-256: {digest}")
    keys = ("ra", "ri", "nt", "h", "dt", "lag", "w", "ND", "bcs", "bac", "cal", "code")
    calibration_names = ["ch_gain", "vcg_Ap", "vc_group", "lp_vc", "lpg_lpdata", "lpg_lpstart", "lpg_lpend"]
    names = ["lpg_" + key for key in keys] + ["lpg_wom", "p_dtau", "p_om", "p_om0", "ch_fradar"] + calibration_names
    if h5py.is_hdf5(args.source):
        with h5py.File(args.source) as src:
            source = {key: src[key][:].T.squeeze() for key in names}
    else:
        source = loadmat(args.source, variable_names=names, squeeze_me=True)
    groups = len(source["lpg_ra"])
    arrays = {key: np.asarray(source["lpg_" + key]) for key in keys}
    kernel = source["lpg_wom"]
    if kernel.dtype.names == ("real", "imag"):
        kernel = kernel["real"] + 1j * kernel["imag"]
    if kernel.shape != (groups, np.size(source["p_om"])):
        raise ValueError("Unexpected response shape")
    end = arrays["ra"] + (arrays["nt"] - 1) * arrays["ri"]
    if np.any(arrays["ra"] < 0) or np.any(end >= length // blocks):
        raise ValueError("Response addresses extend outside the recorded block")
    # Each signal group can average several virtual receiver channels.
    ap0 = np.asarray(source["vcg_Ap"])[0]
    vc_to_group = np.asarray(source["vc_group"], dtype=int) - 1
    lp_to_vc = np.asarray(source["lp_vc"], dtype=int) - 1
    lp_order = np.asarray(source["lpg_lpdata"], dtype=int) - 1
    starts = np.asarray(source["lpg_lpstart"], dtype=int) - 1
    stops = np.asarray(source["lpg_lpend"], dtype=int)
    inverse_ap = np.full(groups, np.nan)
    for g in np.flatnonzero(arrays["bcs"] == 115):
        group_ids = vc_to_group[lp_to_vc[lp_order[starts[g]:stops[g]]]]
        if group_ids.size and np.all(group_ids >= 0):
            inverse_ap[g] = np.mean(1. / ap0[group_ids])
    with h5py.File(args.output, "x") as out:
        out.attrs.update(mode=args.mode, record_length=length, reference_sha256=digest,
                         schema="eiscat-lag-layout/v1", address_base=0)
        out["inverse_receiver_ap0"] = np.tile(inverse_ap, blocks)
        out["transmit_gain_linear"] = np.asarray(source["ch_gain"]).ravel()[0]
        out["frequency_hz"] = np.outer(source["p_om0"], source["p_om"]) / (2 * np.pi)
        out["radar_frequency_hz"] = source["ch_fradar"]
        out["lag_seconds"] = np.tile(arrays["lag"] * source["p_dtau"] * 1e-6, blocks)
        out["block"] = np.repeat(np.arange(blocks), groups)
        for key, arr in arrays.items():
            values = []
            for block in range(blocks):
                if key == "ra":
                    arr_block = arr + block * (length // blocks)
                elif key in ("cal", "bac"):
                    arr = arr.astype(np.int64)
                    arr_block = np.where(arr > 0, arr - 1 + block * groups, -1)
                else:
                    arr_block = arr
                values.append(arr_block)
            out[key] = np.concatenate(values)
        out["response_real"] = np.tile(kernel.real, (blocks, 1))
        out["response_imag"] = np.tile(kernel.imag, (blocks, 1))
        out.attrs["range_unit_m"] = source["p_dtau"] * 1e-6 * 299792458 / 2
    print(f"{args.mode}: {groups * blocks} groups across {blocks} block(s), {length} samples")


if __name__ == "__main__":
    main()
