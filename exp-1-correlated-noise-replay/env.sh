export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_VERBOSITY=error JAX_PLATFORMS=cpu
export PATH="$(realpath ../../envs/coul/bin):$PATH"
export MPLCONFIGDIR="$(realpath ../../cache)/coul_matplotlib"
