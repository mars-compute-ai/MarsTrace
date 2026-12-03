#!/bin/bash
# Builds libfa4.so (call fa4_run in-process) and fa4_driver. Needs only the CUDA toolkit.
set -e
cd "$(dirname "$0")"
CUDA=${CUDA_HOME:-/usr/local/cuda}
gcc -O2 -fPIC -shared -I"$CUDA/include" fa4_run.c fa4_fwd.o libcuda_dialect_runtime_static.a \
    -L"$CUDA/lib64" -lcudart -lcuda -lstdc++ -o libfa4.so
gcc -O2 driver.c -L. -lfa4 -Wl,-rpath,'$ORIGIN' -o fa4_driver
echo built libfa4.so fa4_driver
