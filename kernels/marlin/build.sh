#!/bin/bash
# kernels/marlin/build.sh -- regenerate the committed cubins from the
# vendored vLLM v0.36.0 sources. REQUIRES nvcc (CUDA 13.5+); NOT run by
# cargo or CI -- the cubins are committed artifacts (the mxf4-gemv
# discipline: any change to the vendored sources MUST be followed by this
# rebuild AND a commit of the regenerated cubins in the SAME commit).
#
# The tree is torch-free: scalar_type.hpp's STD_TORCH_CHECK (host-side
# validation only) resolves to the compat/ shim; the two repack kernels are
# extracted from the upstream *_marlin_repack.cu device sections (the
# 'namespace marlin { .. }  // namespace marlin' region) + explicit 4-bit
# instantiations, since the upstream instantiation sites are torch-coupled.
#
# Usage:  kernels/marlin/build.sh [nvcc]   (defaults to /usr/local/cuda/bin/nvcc)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
NVCC="${1:-/usr/local/cuda/bin/nvcc}"
CUOBJDUMP=$(dirname "$NVCC")/cuobjdump
OUT=$HERE/cubins
GEN=$HERE/.gen
rm -rf $GEN && mkdir -p $GEN/core $GEN/compat/torch/headeronly/util $OUT

[ -x "$NVCC" ] || { echo "nvcc not found at $NVCC" >&2; exit 1; }

# 1. the trimmed kernel generation (byte-faithful generator, module import,
#    our QUANT_CONFIGS: u4, u4b8, fe2m1f+e4m3 [NVFP4], fe2m1f+e8m0 [MXFP4]).
python3 "$HERE/gen_trimmed.py" "$GEN"
# fail-closed: the generation MUST land in $GEN (a glob-no-match compile
# loop once silently skipped the kernel TUs entirely)
ls "$GEN"/*kernel_*.cu >/dev/null 2>&1 \
  || { echo "generation produced no kernel TUs in $GEN" >&2; exit 1; }
[ -e "$GEN/kernel_selector.h" ] \
  || { echo "kernel_selector.h missing from $GEN" >&2; exit 1; }
cp $HERE/src/{marlin.cuh,marlin_dtypes.cuh,kernel.h,dequant.h,marlin_mma.h,marlin_template.h} $GEN/
cp $HERE/src/core/scalar_type.hpp $GEN/core/
cp $HERE/compat/torch/headeronly/util/Exception.h $GEN/compat/torch/headeronly/util/

# 2. the repack device sections (deterministic extraction + instantiation)
for rep in gptq awq; do
  sed -n '/^namespace marlin {/,/^}  \/\/ namespace marlin/p' \
      $HERE/${rep}_marlin_repack_upstream.cu > $GEN/${rep}_repack_device.cu
  head -1 $GEN/${rep}_repack_device.cu | grep -q 'namespace marlin {' \
      || { echo "repack extraction failed for $rep" >&2; exit 1; }
  { echo '#include "marlin.cuh"'; cat $GEN/${rep}_repack_device.cu; } \
      > $GEN/${rep}_repack_device_i.cu && mv $GEN/${rep}_repack_device_i.cu \
      $GEN/${rep}_repack_device.cu
  cat >> $GEN/${rep}_repack_device.cu <<EOF

namespace marlin {
// vendor-lift: explicit instantiation (4-bit classes only; the upstream
// CALL_IF site is torch-coupled). repack_threads = 256 (marlin.cuh).
template __global__ void ${rep}_marlin_repack_kernel<repack_threads, 4>(
    uint32_t const*, uint32_t*, int, int);
}  // namespace marlin
EOF
done

# 3. compile both org targets
for ARCH in sm_120a sm_121a; do
  for cu in $GEN/*kernel_*.cu $GEN/*_repack_device.cu; do
    base=$(basename "$cu" .cu)
    $NVCC -cubin -arch=$ARCH -std=c++17 \
          -I"$GEN" -I"$GEN/compat" \
          --expt-relaxed-constexpr --disable-warnings \
          -o "$OUT/$base.$ARCH.cubin" "$cu" &
    while [ "$(jobs -r | wc -l)" -ge 8 ]; do wait -n; done
  done
  wait
done

# 4. verify: native SASS + symbol presence (the byte-identity pins are the
#    marlin-fixtures probes, not this check)
n=$(ls $OUT/*.cubin | wc -l)
[ "$n" -eq 16 ] \
  || { echo "expected 16 cubins, built $n" >&2; exit 1; }
echo "built $n cubins into $OUT"
$CUOBJDUMP -sass $OUT/sm80_kernel_float16_u4b8_float16.sm_120a.cubin \
  | grep -q HMMA || { echo "no HMMA in sm_120a SASS" >&2; exit 1; }
$CUOBJDUMP -sass $OUT/sm80_kernel_float16_u4b8_float16.sm_121a.cubin \
  | grep -q HMMA || { echo "no HMMA in sm_121a SASS" >&2; exit 1; }
echo "native tensor-core SASS verified on both archs"
rm -rf $GEN
# the module-import generation leaves __pycache__ next to the vendored
# generate_kernels.py -- keep the tree clean
rm -rf "$HERE/src/__pycache__"
