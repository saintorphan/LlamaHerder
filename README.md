# LlamaHerder

A desktop launcher for llama.cpp's `llama-server` on Linux and Windows. Pick a model and LlamaHerder works out how much
context fits, which GPUs to use and how to split the model between them, then starts the server and shows
what it is doing. It runs a model on one card, on two NVIDIA cards, on an **NVIDIA card and an Intel Arc card
together in one process**, or across other machines through llama.cpp's RPC workers. It also steps aside for a
GPU renderer such as WanGP when that needs the card.

## Highlights

### NVIDIA + Intel Arc in one machine
- An NVIDIA card (CUDA) and an Intel Arc card (SYCL) serve one model together in a single llama-server
  process (llama.cpp dynamic backends), with no RPC between them. Detected automatically when llama-server
  lists both a CUDA and a SYCL device; one-card and two-NVIDIA machines are unaffected.
- **Calibrate GPU Split** (File menu): about a minute of `llama-bench` runs finds the share of layers on the
  NVIDIA card that generates fastest on your pair of cards and keeps it for every launch. A hint suggests it
  once when a new NVIDIA + Intel pair is found.
- Measured with Cydonia 24B Q6_K on an RTX 3080 Ti (PCIe x4) + Arc Pro B70:

  | Setup | Generation |
  |---|---|
  | Arc Pro B70 alone (SYCL) | 29.2 tokens/s |
  | Both cards, llama.cpp's default split | 30.8 tokens/s |
  | **Both cards, calibrated split** | **34.2 tokens/s** |
  | Both cards over local RPC (two processes) | 7.7 tokens/s |

  Build recipe and the full measurements: [docs/B70-PLAN.md](docs/B70-PLAN.md).

### Shares the GPUs with a renderer
- While WanGP or WanGP-XPU (`wgp.py`) runs, the LLM keeps to its own card; a minute after the renderer
  closes, and while the server is idle, it is relaunched across both cards. Checked every 3 seconds.

### Fits the model for you
- **Context size** choices are rated against your free VRAM (comfortable / tight / won't fit), using the
  KV cache size read from the model's GGUF header, and the size you pick is remembered per model.
- **KV cache types** F16, Q8_0, Q5_1, Q4_1, Q4_0, for about 2-4x the context in the same memory.
- **Partial offload**: models larger than your VRAM keep their remaining layers in system RAM (`--fit`).
- **Mixture-of-experts models** too big for VRAM keep their experts in RAM with a GPU cache
  (`--moe-cache-fit`).

### Runs across machines
- A **worker table** shows every RPC worker's status, latency, VRAM, battery and power source.
- **Generate Worker** writes a ready-to-run worker (`workers/llama-worker.py`: llama.cpp's `rpc-server`
  plus a health agent) for Linux, Windows or macOS; **Deploy via SSH** installs and starts it on a remote host.
- Launch connects every healthy worker automatically.

### Sampler profiles (File > Sampler)
- Sampling (temperature, top_k, top_p, min_p, typical_p, dynamic temperature, top_n_sigma, sampler order),
  penalties (repeat, frequency, presence, DRY, XTC), generation (max tokens, seed, mirostat, BOS/EOS,
  prompt caching, stop strings) and grammar (GBNF, JSON schema).
- Named profiles, and **model associations** that switch the profile when a model launches. The built-in
  "Default" profile is read-only.

### Chat
- The window is a chat with the running model: replies stream in, Stop ends one early.
- Chats are saved as you go (`~/.config/llamaherder/chats`, one JSON file each) and the last one reopens at start.
- **System prompts** are picked from a list above the chat. **Edit Prompts** adds, changes, copies and deletes them;
  each belongs to one model (in any version or quantization) or to every model, and each model starts new chats with
  the one used last. Every prompt is tied to a sampler profile, its own unless you choose another, starting from
  Default. **Edit Sampler** changes it, and it applies from the next message without relaunching the model.
- **Images**: drop or paste them into the message box, or use **Image...**. The model must be able to see: put its vision
  file next to it as `mmproj-<model name>.gguf` (e.g. `mmproj-Qwen4-35B-A3B-F16.gguf`) and it is loaded at launch.
  Large images are scaled down to 1600 pixels. Summaries of older messages keep what was said about an image, not the image.
- **Memory** holds a chat's system prompt, notes the model is always reminded of, and a running summary. When a chat
  fills three quarters of the context, the model summarizes the older messages and gets the summary in their place.
  The full text stays in the chat, and the summary can be edited.
- The controls and the server output are a panel over the chat. It is open at start and slides up when the
  model starts to answer; the bar at the top slides it up or down.

### Remembers what you used
- The last model is selected again at start. Context size, KV cache type and thinking (Auto or Off) are kept per model, and a model used
  for the first time starts with the last ones used in its family (same name and size, any version or quantization).
- Only one LlamaHerder runs at a time: starting it again brings up the open window.

### Server control
- Launch / switch model, stop, and unload (frees the VRAM of every llama-server on the machine).
- Live monitor of slots, prompt and generation tokens, and tokens per second; searchable server log;
  one click to the llama-server web UI. Minimizes to the system tray.

## Requirements

- **Linux**, or **Windows 11** (new, see below), for LlamaHerder itself. The RPC worker also runs on macOS.
- Python 3.10+ and PyQt5 (on Windows 5.15.11, not 5.15.12); on Windows also psutil.
- llama.cpp's `llama-server` (and `llama-bench` next to it for calibration). For NVIDIA + Intel in one
  process, a build with `GGML_BACKEND_DL=ON` and both the CUDA and SYCL backends; see
  [docs/B70-PLAN.md](docs/B70-PLAN.md).
- `nvidia-smi` for NVIDIA cards, `xpu-smi` for Intel VRAM readings on Linux (Windows asks `llama-server`).
- llama.cpp's `rpc-server` on each worker machine, for a cluster.

## Quick start

```bash
pip install PyQt5
python3 llamaherder.py
```

In **File > Options**, set your model directory and the path to `llama-server` (found automatically when it
is on your PATH), and add any RPC workers. Pick a model and a context size, and press **Launch**.
With an NVIDIA and an Intel card, run **File > Calibrate GPU Split** once.

### Windows, one NVIDIA card

1. Install the current NVIDIA driver and [Python](https://www.python.org/downloads/) 3.10 or newer (tick **Add python.exe
   to PATH**). The CUDA toolkit is not needed.
2. From **one** [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases) (the ones named `bXXXX`), download
   these two zips and extract both into `%USERPROFILE%\llama.cpp`, so that `llama-server.exe` is directly in that folder:
   - `llama-bXXXX-bin-win-cuda-13.5-x64.zip`
   - `cudart-llama-bin-win-cuda-13.5-x64.zip`
3. Put your `.gguf` models in `%USERPROFILE%\models`, or choose another folder in **File > Options**.
4. [Download LlamaHerder](https://github.com/saintorphan/LlamaHerder/archive/refs/heads/main.zip), extract it and
   double-click `launcher.cmd`. The first start installs PyQt5 and psutil.
   (If you install PyQt5 yourself, take 5.15.11: 5.15.12 crashes on Windows.) If the window does not appear, look in
   `%USERPROFILE%\.config\llamaherder\errors.log`.

### Windows, NVIDIA + Intel Arc

Not tested on a Windows machine with both cards yet. As above, but also extract `llama-bXXXX-bin-win-sycl-x64.zip` of the
same release into that folder and install the Intel Arc driver (oneAPI is not needed). `llama-server.exe --list-devices`
should then list both a `CUDA0` and a `SYCL0` card. `server_env_script` is not needed with these zips; for your own
oneAPI build it can name a `.bat` or `.cmd` file.

## Configuration

Settings live in `~/.config/llamaherder/config.json`, created on first run. Besides what the Options and
Sampler dialogs edit:

| Key | Meaning |
|---|---|
| `server_env_script` | Shell script (Windows: `.bat` / `.cmd`) run for the server process only (e.g. oneAPI for the SYCL backend) |
| `llm_gpu_bus` | PCI bus id of the NVIDIA card the LLM uses (default: the last NVIDIA card) |
| `shared_cuda_share` | Share of the layers on the NVIDIA card when both cards serve the model (calibration sets it) |
| `shared_cuda_reserve_gb` | VRAM left free on the NVIDIA card for compute buffers (default 1.5) |
| `cache_type_k`, `cache_type_v` | KV cache types |
| `parallel_slots` | llama-server slots (`-np`) |
| `renderer_processes` | Python scripts or modules that count as a running renderer (default `["wgp.py"]`) |

## License

GPL-3.0: free to use, change and share. Modified versions that are distributed must stay open source under
the same license. See [LICENSE](LICENSE).
