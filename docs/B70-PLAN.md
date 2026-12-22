# Plan: LlamaHerder with an Intel Arc Pro B70 (mixed NVIDIA + Intel)

Written 2026-12-20, before the card swap on ag1.
Nothing in the code has been changed for it yet.

## Outcome (2026-12-20, implemented)

The RPC design above was built and measured, and replaced. Cydonia 24B Q6_K, generation / prompt tokens per second:

| Setup | Generation | Prompt |
|---|---|---|
| RTX 3080 Ti alone (CUDA), Patricide 12B Q6_K for comparison | 44.2 | 2355 |
| B70 alone, Vulkan (Mesa 25.2.8), Patricide 12B Q6_K | 9.1 (13.3 with GGML_VK_DISABLE_MMVQ=1) | 973 |
| B70 alone, SYCL (oneAPI 2026.2), Patricide 12B Q6_K | **55.0** | 2744 |
| B70 alone, SYCL, Cydonia 24B | 29.3 | 1472 |
| 3080 Ti CUDA + B70 SYCL over local RPC (two processes) | 7.7 | 1390 |
| **3080 Ti + B70 in one process (GGML_BACKEND_DL: CUDA + SYCL plugins)** | **31.8–32.1** | 1400 |
| Same, real chat through llama-server as LlamaHerder launches it | 30.8 | – |

What LlamaHerder does now:
- Server: `~/llama.cpp-new/build-dl-cuda/bin/llama-server` (llama.cpp 6a72ead81, dynamic backends; `libggml-sycl.so`
  from `build-dl-sycl` copied next to it). Config `server_env_script` = `~/llama.cpp-new/mixed-env.sh` (sources
  oneAPI 2026.2, ONEAPI_DEVICE_SELECTOR=level_zero:0, ZE_AFFINITY_MASK=0) is applied to the server process only.
- The NVIDIA LLM card is found by PCI bus id (config `llm_gpu_bus`, default the last NVIDIA card) and passed as
  CUDA_VISIBLE_DEVICES, so it is always CUDA0.
- Renderer running: `-dev CUDA0` (3080 Ti only; models over 12 GB spill to RAM through -ngl auto / --fit).
  Renderer closed a minute and server idle: `-dev CUDA0,SYCL0` (44 GB). Stopping the server returns all B70 memory.
- Remote RPC workers still work as before (no -dev is passed then). Two NVIDIA cards and no Intel card fall back
  to the old CUDA_VISIBLE_DEVICES sharing.
- VRAM readout adds the B70 (xpu-smi discovery) in shared mode.
- The February build in ~/llama.cpp is untouched (rollback: set config llama_server back to
  ~/llama.cpp/build/bin/llama-server and remove server_env_script).

Rebuild recipe (both from the same llama.cpp commit; the SYCL plugin must match the CUDA build's ggml):
    cmake -S . -B build-dl-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF \
      -DGGML_CPU_ALL_VARIANTS=ON -DGGML_CUDA=ON -DGGML_RPC=ON -DLLAMA_CURL=OFF -DCUDAToolkit_ROOT=/usr/local/cuda-13 \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=86 && cmake --build build-dl-cuda -j 20
    source /opt/intel/oneapi/2026.2/oneapi-vars.sh --force
    cmake -S . -B build-dl-sycl -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_CPU=OFF \
      -DGGML_SYCL=ON -DGGML_SYCL_F16=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
      -DLLAMA_BUILD_TESTS=OFF -DCMAKE_C_COMPILER=/opt/intel/oneapi/compiler/2026.2/bin/icx \
      -DCMAKE_CXX_COMPILER=/opt/intel/oneapi/compiler/2026.2/bin/icpx -DDNNL_DIR=/opt/intel/oneapi/dnnl/2026.1/lib/cmake/dnnl
    cmake --build build-dl-sycl -j 20 --target ggml-sycl && cp build-dl-sycl/bin/libggml-sycl.so build-dl-cuda/bin/
Note: use oneapi-vars.sh from /opt/intel/oneapi/2026.2, not the generic setvars.sh: installing oneDNN pulled in a
runtime-only 2026.3 compiler that "latest" now points at.

### Tuning, 2026-12-21

Cydonia 24B Q6_K, 3080 Ti + B70 in one process (llama-bench tg128 / pp512, then llama-server with a roleplay prompt at
temperature 0.8):

| Setting | Generation t/s | Prompt t/s |
|---|---|---|
| B70 alone | 29.2 | 1463 |
| Split by free memory (llama.cpp default, about 27% on the 3080 Ti) | 31.8 | 1392 |
| **-ts 1,1 (half on each card)** | **34.5** (llama-server: **34.2**) | 1299 |
| -ts 9,11 / 4,5 / 2,3 / 1,2 | 34.0 / 34.0 / 33.4 / 32.7 | 1317 / 1295 / 1314 / 1342 |
| -ts 11,9 / 3,2 (more on the 3080 Ti) | 34.2 / 33.3 | 1271 / 1266 |
| -ts 1,1 with KV cache q8_0 | 33.6 | 1198 |
| -ts 1,1 with -ub 1024 | 34.3 | 1259 |
| -fa off (default split) | 31.5 | 1323 |
| At 8K tokens of context: -ts 1,1 / B70 alone | 29.9 / 24.7 | – |
| Level Zero immediate command lists, SYCL graphs on/off | no change | no change |

Speculative decoding does not pay for this model: the Mistral-Small-3.1 0.5B draft (Q8_0, on the B70) is accepted
8-10% of the time on Cydonia's roleplay prose and drops generation to 29 t/s; n-gram lookup (ngram-mod) is accepted 2%
(34.0 t/s, no gain).

LlamaHerder now passes -ngl 999 and -ts in shared mode (`_shared_split`): half the layers on the 3080 Ti, less when
half of the weights plus KV cache would not fit its free VRAM minus 1.5 GB (config shared_cuda_share,
shared_cuda_reserve_gb); falls back to --fit when the model does not fit both cards. Splits it picks at 16K context:
Cydonia 24B 0.49, Phr00ty 32B Q5_K_S 0.40, Valkyrie 49B IQ3_XS 0.44, Vulpecula 70B IQ2_M 0.36 on the 3080 Ti.

Still to do: MoE expert offload (--n-cpu-moe) for big MoE models; RAM runs at 2133 (XMP off), turn on XMP at 2666.

## The change in hardware

| | Before | After the swap |
|---|---|---|
| CPU x16 slot (was 01:00.0) | RTX 3080 Ti, 12 GB, renderer card (CUDA 0) | **Intel Arc Pro B70, 32 GB** (not visible to CUDA or nvidia-smi) |
| Chipset x4 slot (was 06:00.0) | RTX 3080 Ti, 12 GB, LLM card (CUDA 1) | RTX 3080 Ti, 12 GB, LLM card, **now CUDA 0** and on a new PCI bus number |

WanGP (wgp.py, WanGP-XPU) moves to the B70. Wanted behaviour stays the same as today:
- WanGP running: the LLM uses the 3080 Ti only.
- WanGP closed for a minute and the server idle: the LLM spreads over the 3080 Ti **and the B70**.

Main model: a 24B at Q6 (about 20 GB of weights plus KV cache). It does not fit the 3080 Ti alone (it doesn't today
either while rendering); with the B70 added there is 12 + 32 = 44 GB.

## What breaks as the code stands (fix before first use after the swap)

1. **`LLM_GPU, RENDER_GPU = "1", "0"` and `os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")`** (top of llamaherder.py).
   After the swap there is only one NVIDIA card and it is CUDA 0. `CUDA_VISIBLE_DEVICES=1` then matches no GPU,
   so llama-server runs on the CPU or fails to start.
2. **`_gpu_want()` returns `"0,1"` when no renderer runs.** Both indices were NVIDIA cards; now "0" is the 3080 Ti and
   "1" does not exist. The B70 can never be reached through CUDA_VISIBLE_DEVICES.
3. **`gpu_count()` and `local_vram()` use nvidia-smi only**, so the B70 is invisible in counts and the VRAM readout.
4. **llama.cpp (~/llama.cpp) is from 2026-02-14 and built with CUDA + RPC only.** No SYCL or Vulkan backend, and it
   predates good B70 support.

Unchanged and fine: `renderer_running()` (detects wgp.py whichever card it uses), the 3-second
`_gpu_watch` handover, the one-minute grace period, `_server_busy()`.

## Design: mixed brands through LlamaHerder's own RPC mode

CUDA and Intel cannot share one PyTorch process, and a single llama.cpp process with both backends is possible
but less proven. LlamaHerder already has the right tool: **run the B70 as a local RPC worker**.

- Build a second llama.cpp for the B70 (SYCL or Vulkan, see below) in its own folder, e.g. ~/llama.cpp-xpu.
- Run its `rpc-server` on 127.0.0.1 only (never 0.0.0.0: RPC has no authentication), exposing only the B70.
  Use `workers/llama-worker.py --rpc-server ~/llama.cpp-xpu/build/bin/rpc-server` or start rpc-server directly.
- The CUDA llama-server (3080 Ti) adds `--rpc 127.0.0.1:<port>`. Cluster mode already does this and forces
  `-ngl 999`; use `--tensor-split` to weight the split by VRAM (about 12:32 minus headroom).
- Per token only activations cross the localhost link: cheap. Loading sends the B70's share of the weights over
  RPC once; rpc-server's cache option (`-c`) avoids resending on relaunch.

## Changes to make

1. **Pick the 3080 Ti by PCI bus id, not index.** Keep `CUDA_DEVICE_ORDER=PCI_BUS_ID`, find the NVIDIA card's index
   from `nvidia-smi --query-gpu=index,pci.bus_id`, or pin by UUID. Card numbers change whenever cards move.
   Keep the user override (`CUDA_VISIBLE_DEVICES` exported before launch).
2. **Replace the "0,1" both-cards mode with "3080 Ti + local B70 worker":**
   - renderer running: CUDA_VISIBLE_DEVICES = the 3080 Ti; no `--rpc` to the local B70; **local B70 worker stopped**
     so its VRAM is free before WanGP loads (stop it before or right after the relaunch, and confirm the memory
     came back).
   - renderer gone ≥ 60 s and server idle: start the local B70 worker, wait until it answers, relaunch llama-server
     with `--rpc 127.0.0.1:<port>` and full offload.
   - Keep remote RPC workers (other machines) working as now; the local B70 worker is one more address in the list.
3. **Handle "B70 not usable"** (driver not loaded, worker fails, WanGP holding memory): fall back to 3080 Ti only and
   say so in the log, as `_gpu_relaunch` does today.
4. **VRAM readout for the B70.** Options: `xpu-smi stats -d 0` (xpumanager from the kobuk-team PPA), or the xe
   driver's sysfs/DRM fdinfo. Show the cards separately ("3080 Ti 12 GB, B70 32 GB"), not one summed number.
5. **Rebuild llama.cpp**:
   - CUDA build: update to current master, same flags (GGML_CUDA, GGML_CUDA_FA, GGML_RPC).
   - B70 build: try both and benchmark the 24B Q6 (prompt processing and generation tokens/s):
     - Vulkan: `-DGGML_VULKAN=ON -DGGML_RPC=ON`. Simpler (needs libvulkan-dev, glslc and Mesa's Intel Vulkan driver).
     - SYCL: `-DGGML_SYCL=ON -DGGML_RPC=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx` with the oneAPI
       toolkit (`source /opt/intel/oneapi/setvars.sh` before building and before running rpc-server). Usually faster
       prompt processing.
   - Restrict the B70 build to the B70 only: `GGML_VK_VISIBLE_DEVICES` (Vulkan) or `ONEAPI_DEVICE_SELECTOR=level_zero:0`
     (SYCL). Check with `--list-devices` that the NVIDIA card does not show up in the Vulkan build.

## Order of work (after the B70 is installed and working)

1. Confirm the B70 under the xe driver and Intel's userspace installed (Wan2GP-XPU notes, docs/xpu/RESEARCH.md).
2. Fix item 1 so the 3080 Ti-only mode works again; test with the 24B (partial offload, as while rendering today).
3. Build the B70 llama.cpp, run rpc-server by hand, test a split by hand: 3080 Ti + B70, 24B Q6 fully on GPU.
4. Wire it into LlamaHerder (items 2–4), then test the handover both ways with wgp.py starting and stopping.
5. Benchmark Vulkan vs SYCL; keep the faster one.

## Risks

- Driver: open reports of B70 engine resets under sustained compute (intel/compute-runtime #1082); a vLLM report of
  dual-B70 faults on Ubuntu 24.04 with kernel 6.17 (vllm-project/vllm #41663). Watch `dmesg` during long runs.
- WanGP and the LLM must never hold the B70 at once: the handover must free the B70 before WanGP loads, or WanGP
  runs out of memory.
- A second B70 later (replacing the 3080 Ti) would make this simpler: one vendor, 64 GB. Decide after a few weeks
  of running this setup.
