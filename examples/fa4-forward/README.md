# FlashAttention-4 forward on a B300 or B200

The kernel and launch behind the timeline at the top of the repository's README: the causal
FA4 forward kernel at batch 4, seqlen 8192, 16 heads, head dim 128 on a B300, traced per warp role. You need no GPU to
prepare it.

## 1. Compile and export the kernel (no GPU)

```bash
pip install flash-attn-4 'nvidia-cutlass-dsl[cu13]' torch   # CUDA 13 toolkit (gcc, cudart) on the PATH
python compile_export.py sm_103a                              # sm_100a for a B200, and set hardware = "b200"
```

It writes `fa4_fwd.cubin` and, in `src/`, the object that embeds it (`fa4_fwd.o`), its
header and the CuTeDSL runtime archive. What it works around, so you can do the same for
another CuTeDSL kernel:

- `CUTE_DSL_ARCH`, `FLASH_ATTENTION_ARCH`, `FLASH_ATTENTION_NUM_SMS` and
  `FLASH_ATTENTION_FAKE_TENSOR` are set before `cutlass` is imported, and the inputs are
  torch `FakeTensorMode` tensors: nothing touches a device.
- `CUTE_DSL_DUMP_DIR` must exist before compiling, or the compiler fails to write the cubin.
- FA4's non-causal persistent scheduler asks the device for its SM count; the script answers 148.
- FA4 compiles with TVM-FFI, whose `export_to_c` writes no C header, and passes Python
  objects a header cannot type. The script compiles without TVM-FFI behind a thin
  `@cute.jit` entry that takes the four tensors and the stream and closes over the rest.

## 2. Check that the driver builds

```bash
bash src/build.sh        # libfa4.so (what the agent calls) and fa4_driver (a local check on a GPU)
marstrace check .        # offline: manifest, files, cubin target against the hardware
```

The header uses the CUDA runtime, so the library links `-lcudart -lcuda -lstdc++`.

## 3. Trace it

```bash
marstrace estimate .
marstrace submit . --wait
marstrace timeline marstrace-results/<job>/marstrace.json --by role
marstrace bubbles  marstrace-results/<job>/marstrace.json
```

The agent builds `src/` on the GPU host, loads `libfa4.so` and calls `fa4_run` inside its own
process: the tracer records kernels launched in its process, so a driver executable run on its
own cannot be traced. Send the library's sources, not only a built executable, and name the
entry function and its arguments in `intent`, as `marstrace.toml` does.
