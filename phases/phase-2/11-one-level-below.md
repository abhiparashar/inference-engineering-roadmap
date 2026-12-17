# 11 — One Level Below: PTX, SASS, and What Actually Ran

> **You'll be able to say:** "I don't guess what a kernel did. I can open its PTX and SASS and point at the instruction that proves tensor cores ran, that loads were 128 bits wide, or that registers spilled to local memory."

Habit 8 from [`HABITS.md`](../../HABITS.md): *learn the hardware one level below where you work. That's where the answers usually are.*

You work in PyTorch and Triton. One level below that is the code the GPU actually runs. [Lesson 8](08-profiling-in-practice.md) taught you to read *counters* (DRAM %, tensor-pipe %). This lesson teaches you to read the *instructions* behind those counters. You won't write this code. You only need to read enough to settle an argument.

Do this lesson after [lesson 10](10-exercises-and-artifacts.md), and come back to it in [`ENGINE.md`](../../ENGINE.md) M2 when you have a kernel of your own to inspect. Colab T4 is enough.

---

## The ladder

```mermaid
flowchart TD
    A[PyTorch op / torch.compile] --> B[Triton kernel or CUDA C++]
    B -->|Triton compiler or nvcc| C[PTX: virtual instructions,<br/>same for every NVIDIA GPU]
    C -->|ptxas| D[SASS: real machine code<br/>for one chip, e.g. sm_75 T4]
    D --> E[cubin file loaded by the driver]
```

| Word | Full name | What it is | Example |
|---|---|---|---|
| PTX | Parallel Thread Execution | NVIDIA's portable "virtual assembly". Readable, with unlimited virtual registers. | `ld.global.v4.f32` |
| SASS | Streaming ASSembler (NVIDIA's name for the native ISA) | The real instructions for one GPU generation, after register allocation and scheduling | `LDG.E.128` |
| `ptxas` | PTX assembler | Turns PTX into SASS. It does the real optimization, so PTX can look worse than what actually runs. | |
| cubin | CUDA binary | File containing SASS for one architecture | `add.cubin` |
| compute capability | `sm_XY` | Which chip generation the SASS targets | T4 = `sm_75`, A100 = `sm_80`, H100 = `sm_90` |
| register spill | | The kernel needs more registers than available, so values go to "local memory", which is really slow off-chip memory | SASS `STL` / `LDL` |

**The one trap:** PTX isn't what runs. `ptxas` can reorder, vectorize, and spill. When PTX and SASS disagree, **SASS is the truth.**

---

## The reading cheat sheet

You don't read SASS top to bottom. You `grep` it for a few mnemonics that answer specific questions.

| Question | Look for in SASS | PTX equivalent | Meaning |
|---|---|---|---|
| Are global loads vectorized? | `LDG.E.128` vs `LDG.E` | `ld.global.v4.*` | `.128` = 16 bytes per thread per load. Wide loads are what coalesced, bandwidth-friendly code looks like. |
| Did tensor cores run? | `HMMA` (Volta → Ada), `HGMMA` (Hopper) | `mma.sync` / `wgmma.mma_async` | Matrix tiles on tensor cores. No `HMMA` in a matmul = you're on CUDA cores. |
| CUDA-core math | `FFMA`, `FADD`, `FMUL` | `fma.rn.f32` | Normal floating-point math |
| Shared memory traffic | `LDS`, `STS`, `LDSM` | `ld.shared`, `ldmatrix` | Data staged in SRAM, as in FlashAttention-style tiling |
| Register spills | `STL`, `LDL` | `st.local`, `ld.local` | Bad. Usually from blocks that are too big or too much live state. |
| Reductions across a warp | `SHFL.BFLY` | `shfl.sync.bfly` | Butterfly shuffle, e.g. inside softmax or RMSNorm |
| `exp` in softmax | `MUFU.EX2` | `ex2.approx` | Special-function unit |
| Block-wide sync | `BAR.SYNC` | `bar.sync` | `__syncthreads()`. Too many = stalls on Barrier. |

---

## Getting the code out

### From a Triton kernel

Recent Triton versions return a handle from the launch, and `handle.asm` holds every stage of compilation. Triton's API changes between versions. If `asm` doesn't exist in yours, the same files are on disk under `~/.triton/cache/` (or `$TRITON_CACHE_DIR`), as `.ptx` and `.cubin` files.

```python
import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    # which block of the array this program instance handles
    pid = tl.program_id(0)
    # the element indices this program touches
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    # do not read past the end of the array
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


n = 1 << 24
x = torch.randn(n, device="cuda")
y = torch.randn(n, device="cuda")
out = torch.empty_like(x)
grid = (triton.cdiv(n, 1024),)

# launching returns a handle to the compiled kernel
handle = add_kernel[grid](x, y, out, n, BLOCK=1024)

# every compilation stage: ttir, ttgir, llir, ptx, cubin
print(handle.asm.keys())

# show only the global loads and stores in the PTX
ptx_text = handle.asm["ptx"]
for line in ptx_text.splitlines():
    if "ld.global" in line or "st.global" in line:
        print(line.strip())

# save the cubin so cuobjdump can disassemble it
with open("add.cubin", "wb") as f:
    f.write(handle.asm["cubin"])
```

Then, in a shell (on Colab, prefix with `!`):

```bash
cuobjdump -sass add.cubin | grep -E "LDG|STG"
```

### From `torch.compile`

`TORCH_LOGS="output_code" python my_script.py` prints the Triton source Inductor generated ([lesson 10](10-exercises-and-artifacts.md), exercise 12). The compiled cubins are in the Inductor cache directory it prints. Disassemble them the same way.

### From CUDA C++

```bash
nvcc -arch=sm_75 -ptx kernel.cu            # writes kernel.ptx
nvcc -arch=sm_75 -cubin kernel.cu          # writes kernel.cubin
cuobjdump -sass kernel.cubin
```

### From Nsight Compute: instructions with their stalls

```bash
ncu --set full --import-source yes -o prof python my_script.py
```

Open `prof.ncu-rep` in the Nsight Compute UI → **Source** page → SASS view. Each instruction shows how many stall samples landed on it. This is where counters (lesson 8) meet instructions (this lesson): "Long Scoreboard stalls" become "*this* `LDG` is the one everyone waits on". For CUDA C++ source-line mapping, compile with `-lineinfo`.

---

## Try it (Colab T4) — predict first, every time

Write each prediction in [`LAB-NOTEBOOK.md`](../../LAB-NOTEBOOK.md) before you look.

1. **Load width.** For the `add_kernel` above with `n = 1 << 24`: will the SASS use `LDG.E.128`? Predict, then check. Now launch with `n = (1 << 24) + 1`. Triton specializes kernels on whether integer arguments are divisible by 16. Predict whether the load width changes, check, and explain what you see.
2. **Tensor cores, proven by instruction.** Write (or reuse from [lesson 9](09-build-roofline-and-triton-kernel.md)) a small Triton matmul with `tl.dot`. Run it with FP16 inputs and grep the SASS for `HMMA`. Then run with FP32 inputs and full-precision dot (the argument is `input_precision="ieee"` in recent Triton; older versions use `allow_tf32=False`) and grep for `HMMA` and `FFMA` again. Relate this to the `sm__pipe_tensor_cycles_active` metric from lesson 8.
3. **Make it spill.** Write a row-wise reduction kernel (e.g. RMSNorm over one row per program), launch with `num_warps=1`, and keep doubling `BLOCK`. Recent Triton exposes `handle.n_regs` and `handle.n_spills`. Find the `BLOCK` where spills start, confirm `STL`/`LDL` appear in SASS, and measure the slowdown. Predict the cliff before you look.
4. **Your own engine.** Take the hottest kernel from your `my-engine` M2 trace. Run `ncu` with `--import-source yes` on it, open the Source page, and find the single SASS instruction with the most stall samples. Write one paragraph: what that instruction is, why it stalls, and which lesson's fix applies.

Commit the four answers and the grep output as part of your Phase 2 artifacts (`labs/phase2/`).

---

## Key takeaways

- The ladder: **PyTorch → Triton/CUDA → PTX → SASS.** SASS is what runs. PTX is a draft `ptxas` rewrites.
- You read SASS with `grep`, not top to bottom: `LDG.E.128` (wide loads), `HMMA`/`HGMMA` (tensor cores), `STL`/`LDL` (spills), `MUFU`, `SHFL`, `BAR`.
- `ncu` Source view joins counters to instructions. That's how "memory-bound" becomes "this load, at this line".
- Each answer here should be **predicted first**. Being surprised by the SASS is how you learn what the compiler does for you, and what it doesn't.

**Next:** back to [Phase 3 — Serving Fundamentals](../phase-3/README.md), with the M2 milestone in [`ENGINE.md`](../../ENGINE.md) done.
