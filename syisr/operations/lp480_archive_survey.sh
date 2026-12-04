#!/usr/bin/env bash
set -euo pipefail
code=${1:?}; output=${2:?}; baseline=${3:?}
cd "$code"
export PATH=$HOME/.cargo/bin:$PATH HDF5_DIR=${CONDA_ROOT:-/opt/conda}
export RUSTFLAGS="-C link-arg=-Wl,-rpath,${CONDA_ROOT:-/opt/conda}/lib"
export RAYON_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
CARGO_BUILD_JOBS=4 cargo build --release --locked --offline --manifest-path syisr/Cargo.toml --bin syisr_lp480_inventory
base=$(${CONDA_ROOT:-/opt/conda}/bin/conda run --no-capture-output -n base python -c 'import h5py,json,sys;f=h5py.File(sys.argv[1]);print(json.loads(bytes(f["json_utf8"][:]))["jobs"][0]["parts"][0]["file"])' "$baseline")
syisr/target/release/syisr_lp480_inventory ${DATA_ROOT:?set DATA_ROOT}/L0 "$base" "$output"
