import os
import shutil
import sys
from pathlib import Path

# Compiles the causal FlashAttention-4 forward kernel for a B300 (sm_103a) or B200 (sm_100a) without a
# GPU, exports it to C, and copies what the job sends into src/: the cubin, the object that
# embeds it, its header and the CuTeDSL runtime archive.
#
#   pip install flash-attn-4 nvidia-cutlass-dsl[cu13] torch
#   python compile_export.py [sm_103a|sm_100a]
ARCH = sys.argv[1] if len(sys.argv) > 1 else "sm_103a"
SM_COUNT = {"sm_100a": "148", "sm_103a": "148"}[ARCH]
HERE = Path(__file__).resolve().parent
DUMP = HERE / "build" / "dump"
EXPORT = HERE / "build" / "export"
SRC = HERE / "src"
BATCH, SEQLEN, HEADS, HEAD_DIM = 4, 8192, 16, 128

# The compiler options must be set before cutlass is imported; the dump directory must exist.
DUMP.mkdir(parents=True, exist_ok=True)
os.environ.update(
    {
        "CUTE_DSL_ARCH": ARCH,
        "CUTE_DSL_KEEP": "cubin",
        "CUTE_DSL_DUMP_DIR": str(DUMP),
        "CUTE_DSL_LINEINFO": "1",
        "FLASH_ATTENTION_ARCH": ARCH,
        "FLASH_ATTENTION_NUM_SMS": SM_COUNT,
        "FLASH_ATTENTION_FAKE_TENSOR": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
)

import cutlass  # noqa: E402
import cutlass.cute as cute  # noqa: E402
import cutlass.utils  # noqa: E402
import torch  # noqa: E402
from torch._subclasses.fake_tensor import FakeTensorMode  # noqa: E402


class GpuInfoWithoutGpu:
    """FA4's persistent (non-causal) scheduler asks the device for its SM count while compiling."""

    def __init__(self, *args, **kwargs) -> None:
        pass

    def get_device_multiprocessor_count(self) -> int:
        return int(SM_COUNT)


cutlass.utils.HardwareInfo = GpuInfoWithoutGpu
compile_original = cute.compile
make_stream_original = cute.runtime.make_fake_stream
list_compiled = []


def compile_for_c(*args, options: str = "", **kwargs):
    """FA4 compiles with TVM-FFI, whose export writes no C header, and passes Python objects
    that a C header cannot type. Compile without TVM-FFI, behind a thin entry that takes only
    the four tensors and the stream and closes over every other argument."""
    options = options.replace("--enable-tvm-ffi", "").strip()
    kernel, list_constant = args[0], list(args[5:-1])

    @cute.jit
    def fa4_fwd(m_q: cute.Tensor, m_k: cute.Tensor, m_v: cute.Tensor, m_o: cute.Tensor, stream):
        kernel(m_q, m_k, m_v, m_o, *list_constant, stream)

    compiled = compile_original(fa4_fwd, *args[1:5], args[-1], options=options, **kwargs)
    list_compiled.append(compiled)
    return compiled


cute.compile = compile_for_c
cute.runtime.make_fake_stream = lambda *args, use_tvm_ffi_env_stream=False, **kwargs: make_stream_original(*args, **kwargs)

from flash_attn.cute.interface import _flash_attn_fwd  # noqa: E402

with FakeTensorMode():
    q, k, v = (
        torch.empty(BATCH, SEQLEN, HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
        for _ in range(3)
    )
    _flash_attn_fwd(q, k, v, causal=True)

EXPORT.mkdir(parents=True, exist_ok=True)
list_compiled[-1].export_to_c(str(EXPORT), "fa4_fwd")
list_cubin = sorted(DUMP.glob(f"*{ARCH}.cubin"), key=lambda path: path.stat().st_mtime)
package = next(parent for parent in Path(cutlass.__file__).resolve().parents if parent.name == "nvidia_cutlass_dsl")
runtime = package / "cu13" / "lib" / "libcuda_dialect_runtime_static.a"
shutil.copy(list_cubin[-1], HERE / "fa4_fwd.cubin")
for path in (EXPORT / "fa4_fwd.o", EXPORT / "fa4_fwd.h", runtime):
    shutil.copy(path, SRC / path.name)
print(f"wrote fa4_fwd.cubin ({ARCH}) and src/fa4_fwd.o, src/fa4_fwd.h, src/{runtime.name}")
