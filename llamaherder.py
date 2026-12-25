#!/usr/bin/env python3
"""Llama Cluster Launcher — PyQt5 GUI for llama.cpp RPC cluster inference."""

import base64
import faulthandler
import functools
import hashlib
import http.client
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import signal
import sys
import tempfile
import time
import urllib.request

# GPUs. The local llama-server lives on the LLM card; the renderer (WanGP / WanGP-XPU)
# owns the other one. While no renderer is running the server may use both (see
# LauncherWindow._gpu_watch). Two layouts are supported:
#   - NVIDIA LLM card + Intel card for the renderer (e.g. RTX 3080 Ti + Arc Pro B70):
#     the server is a llama.cpp build with dynamic backends (GGML_BACKEND_DL: CUDA and
#     SYCL plugins in one process) and the cards are chosen with -dev CUDA0[,SYCL0].
#     config "server_env_script" names a shell script sourced for the server process
#     (oneAPI runtime, ONEAPI_DEVICE_SELECTOR); on Windows a .bat/.cmd, not needed with the release zips.
#   - two NVIDIA cards (the old layout): chosen with CUDA_VISIBLE_DEVICES.
# The NVIDIA LLM card is found by PCI bus id (config "llm_gpu_bus", e.g. "09:00.0";
# default: the last NVIDIA card in bus order), because card numbers move when cards do.
# Override by exporting CUDA_VISIBLE_DEVICES before launching: that pins the
# server to exactly those cards and turns the automatic sharing off.
_GPU_USER_PINNED = "CUDA_VISIBLE_DEVICES" in os.environ
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
MODE_LLM, MODE_SHARED = "llm", "shared"     # the LLM card only / the LLM card plus the renderer's card

WINDOWS = platform.system() == "Windows"
EXE = ".exe" if WINDOWS else ""
MONO_FONT = "Consolas" if WINDOWS else "Monospace"
if WINDOWS:
    import psutil                           # process list and free RAM; Linux reads /proc
# No console window flashing up for every nvidia-smi call when started with pythonw
_NO_WINDOW = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if WINDOWS else {}
_run = functools.partial(subprocess.run, **_NO_WINDOW)

from PyQt5.QtCore import QBuffer, QEasingCurve, QEvent, Qt, QThread, QTimer, QVariantAnimation, pyqtSignal, QSize
from PyQt5.QtGui import (
    QColor, QFont, QIcon, QImage, QImageReader, QPainter, QPalette, QPixmap, QTextCharFormat, QTextCursor, QTextDocument,
)
from PyQt5.QtNetwork import QLocalServer, QLocalSocket
from PyQt5.QtWidgets import (
    QAction, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QFileDialog, QFormLayout, QFrame, QGroupBox, QHBoxLayout, QHeaderView,
    QInputDialog, QLabel, QLineEdit, QListWidget, QMainWindow, QMenu, QMessageBox,
    QPlainTextEdit, QPushButton, QScrollArea, QSpinBox, QSplitter, QSystemTrayIcon,
    QTabWidget, QTableWidget, QTableWidgetItem, QTextEdit, QVBoxLayout,
    QWidget,
)

# ── Configuration ────────────────────────────────────────────────────────────

CONFIG_DIR = os.path.expanduser("~/.config/llamaherder")
CONFIG_FILE = os.path.join(CONFIG_DIR, "config.json")
_OLD_WORKERS_FILE = os.path.join(CONFIG_DIR, "workers.json")

_DEFAULT_SAMPLER_PROFILE = {
    # Sampling
    "temperature": 0.8,
    "top_k": 40,
    "top_p": 0.95,
    "min_p": 0.05,
    "typical_p": 1.0,
    "dynatemp_range": 0.0,
    "dynatemp_exponent": 1.0,
    "top_n_sigma": -1.0,
    "samplers": "penalties;dry;top_n_sigma;top_k;typ_p;top_p;min_p;xtc;temperature",
    # Penalties
    "repeat_penalty": 1.1,
    "repeat_last_n": 64,
    "frequency_penalty": 0.0,
    "presence_penalty": 0.0,
    "penalize_nl": True,
    "dry_multiplier": 0.0,
    "dry_base": 1.75,
    "dry_allowed_length": 2,
    "dry_penalty_last_n": -1,
    "xtc_probability": 0.0,
    "xtc_threshold": 0.1,
    # Generation
    "n_predict": -1,
    "seed": -1,
    "mirostat": 0,
    "mirostat_tau": 5.0,
    "mirostat_eta": 0.1,
    "use_bos": True,
    "ignore_eos": False,
    "cache_prompt": True,
    "stop": "",
    # Chat template: blank = auto (model's own, or ChatML if the GGUF has none);
    # otherwise a llama.cpp built-in name (chatml, mistral-v7-tekken, llama3, ...)
    "chat_template": "",
    # Grammar
    "grammar": "",
    "json_schema": "",
}

_DEFAULT_CONFIG = {
    "workers": [],                 # RPC workers, added in File > Options
    "model_dir": "~/models",
    "llama_server": "~/llama.cpp/llama-server.exe" if WINDOWS else "~/llama.cpp/build/bin/llama-server",
    "agent_port": 50053,
    "server_port": 8080,
    "local_name": f"{socket.gethostname()} (local)",
    "parallel_slots": 1,
    "theme": "dark",
    "sampler_profiles": {"Default": dict(_DEFAULT_SAMPLER_PROFILE)},
    "active_sampler_profile": "Default",
    "model_profile_map": {},
    "cache_type_k": "f16",
    "cache_type_v": "f16",
    # Python scripts or modules (python -m) that count as a running GPU renderer; WanGP and WanGP-XPU are wgp.py
    "renderer_processes": ["wgp.py"],
}

# KV cache quantization: llama-server -ctk/-ctv types and their approximate size
# relative to f16 (q8_0 ≈ half the cache → ~2× context; q4 ≈ a quarter). Quantizing
# the V cache requires Flash Attention, so the launch passes -fa when either is set.
_KV_CACHE_TYPES = [
    ("F16", "f16"), ("Q8_0", "q8_0"), ("Q5_1", "q5_1"),
    ("Q4_1", "q4_1"), ("Q4_0", "q4_0"),
]
_KV_BYTES_FACTOR = {"f16": 1.0, "q8_0": 0.53, "q5_1": 0.40, "q4_1": 0.31, "q4_0": 0.28}

PING_INTERVAL_MS = 2000
SERVER_POLL_INTERVAL_MS = 1000

# Approximate VRAM needed for model weights (GB). Used for cluster suggestions.
MODEL_SIZES = [
    ("1B Q4",    0.8),
    ("3B Q4",    2.0),
    ("7B Q4",    4.5),
    ("7B Q8",    8.0),
    ("13B Q4",   8.0),
    ("13B Q8",  14.0),
    ("27B Q4",  16.0),
    ("27B Q6",  21.0),
    ("27B Q8",  28.0),
    ("32B Q4",  19.0),
    ("32B Q6",  25.0),
    ("32B Q8",  33.0),
    ("34B Q4",  20.0),
    ("34B Q8",  36.0),
    ("70B Q2",  27.0),
    ("70B Q4",  42.0),
    ("70B Q6",  55.0),
    ("70B Q8",  72.0),
    ("120B Q2", 45.0),
    ("120B Q4", 72.0),
    ("405B Q2", 150.0),
    ("405B Q4", 240.0),
]


# ── Sampler tab layout & CLI flag mapping ─────────────────────────────────────

# Human-readable labels for sampler fields, grouped by tab
_SAMPLER_TABS = {
    "Sampling": [
        ("temperature", "Temperature"),
        ("top_k", "Top-K"),
        ("top_p", "Top-P"),
        ("min_p", "Min-P"),
        ("typical_p", "Typical-P"),
        ("dynatemp_range", "Dynamic Temp Range"),
        ("dynatemp_exponent", "Dynamic Temp Exponent"),
        ("top_n_sigma", "Top-N Sigma"),
        ("samplers", "Sampler Order"),
    ],
    "Penalties": [
        ("repeat_penalty", "Repeat Penalty"),
        ("repeat_last_n", "Repeat Last N"),
        ("frequency_penalty", "Frequency Penalty"),
        ("presence_penalty", "Presence Penalty"),
        ("penalize_nl", "Penalize Newlines"),
        ("dry_multiplier", "DRY Multiplier"),
        ("dry_base", "DRY Base"),
        ("dry_allowed_length", "DRY Allowed Length"),
        ("dry_penalty_last_n", "DRY Penalty Last N"),
        ("xtc_probability", "XTC Probability"),
        ("xtc_threshold", "XTC Threshold"),
    ],
    "Generation": [
        ("n_predict", "Max Tokens (n_predict)"),
        ("seed", "Seed (-1 = random)"),
        ("mirostat", "Mirostat (0/1/2)"),
        ("mirostat_tau", "Mirostat Tau"),
        ("mirostat_eta", "Mirostat Eta"),
        ("use_bos", "Add BOS Token"),
        ("ignore_eos", "Ignore EOS Token"),
        ("cache_prompt", "Cache Prompt"),
        ("stop", "Stop Strings (one per line)"),
        ("chat_template", "Chat Template (blank = auto)"),
    ],
    "Grammar": [
        ("grammar", "GBNF Grammar"),
        ("json_schema", "JSON Schema"),
    ],
}

# Map config keys → llama-server CLI flags
_LAST_N_KEYS = ("dry_penalty_last_n", "repeat_last_n")   # -1: the whole context

_SAMPLER_FLAGS = {
    "temperature": "--temp",
    "top_k": "--top-k",
    "top_p": "--top-p",
    "min_p": "--min-p",
    "typical_p": "--typical",
    "repeat_penalty": "--repeat-penalty",
    "repeat_last_n": "--repeat-last-n",
    "frequency_penalty": "--frequency-penalty",
    "presence_penalty": "--presence-penalty",
    "mirostat": "--mirostat",
    "mirostat_tau": "--mirostat-ent",
    "mirostat_eta": "--mirostat-lr",
    "seed": "--seed",
    "n_predict": "--n-predict",
    "dynatemp_range": "--dynatemp-range",
    "dynatemp_exponent": "--dynatemp-exp",
    "top_n_sigma": "--top-nsigma",
    "dry_multiplier": "--dry-multiplier",
    "dry_base": "--dry-base",
    "dry_allowed_length": "--dry-allowed-length",
    "dry_penalty_last_n": "--dry-penalty-last-n",
    "xtc_probability": "--xtc-probability",
    "xtc_threshold": "--xtc-threshold",
    "samplers": "--samplers",
    "ignore_eos": "--ignore-eos",
}
# Note: cache_prompt and penalize_nl are handled specially in _on_launch
# since they use --no-cache-prompt (negated) and have no standalone CLI flag

# What turns a sampler off. Sent for fields switched off in a profile that goes with a chat message: leaving them out
# would bring back the values the server was launched with.
_SAMPLER_OFF = {
    "top_k": 0, "top_p": 1.0, "min_p": 0.0, "typical_p": 1.0, "dynatemp_range": 0.0, "top_n_sigma": -1.0,
    "repeat_penalty": 1.0, "frequency_penalty": 0.0, "presence_penalty": 0.0, "dry_multiplier": 0.0,
    "xtc_probability": 0.0, "mirostat": 0, "seed": -1, "n_predict": -1, "ignore_eos": False,
}


def sampler_request(profile, n_ctx):
    """A sampler profile as fields of a completion request. The chat template is not among them: it is set at launch."""
    enabled = profile.get("_enabled", {})
    body = {}
    for key in _SAMPLER_FLAGS:
        value = profile.get(key, _DEFAULT_SAMPLER_PROFILE.get(key))
        if not enabled.get(key, True):
            if key in _SAMPLER_OFF:
                body[key] = _SAMPLER_OFF[key]
        elif key == "samplers":
            names = [n.strip() for n in str(value or "").split(";") if n.strip()]
            if names:
                body[key] = names
        elif key in _LAST_N_KEYS and isinstance(value, (int, float)) and value < 0:
            body[key] = n_ctx                       # -1 means the whole context, which the server does not accept
        elif isinstance(value, (int, float)):       # not what somebody left empty or mistyped
            body[key] = value
    if enabled.get("cache_prompt", True):
        body["cache_prompt"] = bool(profile.get("cache_prompt", True))
    stop = [line.strip() for line in str(profile.get("stop") or "").splitlines() if line.strip()]
    if stop and enabled.get("stop", True):
        body["stop"] = stop
    grammar, schema = str(profile.get("grammar") or "").strip(), str(profile.get("json_schema") or "").strip()
    if grammar and enabled.get("grammar", True):
        body["grammar"] = grammar
    elif schema and enabled.get("json_schema", True):
        try:
            body["json_schema"] = json.loads(schema)
        except ValueError:
            raise ChatError("The JSON schema in this prompt's sampler profile is not valid JSON.")
    return body


def tie_prompts(config):
    """Give every system prompt without a sampler profile its own one, named after it and starting as Default.
    True when something changed."""
    profiles = config.setdefault("sampler_profiles", {"Default": dict(_DEFAULT_SAMPLER_PROFILE)})
    changed = False
    for prompt in config.get("system_prompts") or []:
        if prompt.get("sampler") in profiles:
            continue
        name, n = prompt["name"], 2
        while name in profiles or name.lower() == "default":
            name, n = f"{prompt['name']} {n}", n + 1
        profiles[name] = dict(profiles.get("Default", _DEFAULT_SAMPLER_PROFILE))
        prompt["sampler"] = name
        changed = True
    return changed


# Fields that are multiline text areas
_MULTILINE_FIELDS = {"stop", "grammar", "json_schema"}

# Fields that are boolean checkboxes
_BOOL_FIELDS = {"penalize_nl", "use_bos", "ignore_eos", "cache_prompt"}


_CMD_POLYGLOT_HEADER = """\
0<0# : ^
\"\"\"
@echo off
where python >nul 2>&1 && (python "%~f0" %* & exit /b)
where python3 >nul 2>&1 && (python3 "%~f0" %* & exit /b)
where py >nul 2>&1 && (py -3 "%~f0" %* & exit /b)
echo Python not found. Install from https://python.org
pause
exit /b 1
\"\"\"
"""


def _load_config():
    """Load unified config, migrating from old workers.json if needed."""
    os.makedirs(CONFIG_DIR, exist_ok=True)

    # Migration: old workers.json (bare list) → new config format
    if not os.path.exists(CONFIG_FILE) and os.path.exists(_OLD_WORKERS_FILE):
        try:
            with open(_OLD_WORKERS_FILE, "r") as f:
                data = json.load(f)
            if isinstance(data, list):
                config = dict(_DEFAULT_CONFIG)
                config["workers"] = data
                _save_config(config)
                return config
        except (json.JSONDecodeError, OSError):
            pass

    if not os.path.exists(CONFIG_FILE):
        config = dict(_DEFAULT_CONFIG)
        config["workers"] = list(_DEFAULT_CONFIG["workers"])
        _save_config(config)
        return config

    try:
        with open(CONFIG_FILE, "r") as f:
            config = json.load(f)
    except (json.JSONDecodeError, OSError):
        config = {}

    # Fill missing keys from defaults
    for key, default_val in _DEFAULT_CONFIG.items():
        if key not in config:
            config[key] = default_val if not isinstance(default_val, list) else list(default_val)

    if tie_prompts(config):
        _save_config(config)
    return config


def _save_config(config):
    """Persist full config dict to config file."""
    os.makedirs(CONFIG_DIR, exist_ok=True)
    try:
        with open(CONFIG_FILE, "w") as f:
            json.dump(config, f, indent=2)
    except OSError as e:
        # Deferred warning — caller may show QMessageBox if app is running
        print(f"Warning: could not save config: {e}", file=sys.stderr)


def _discover_llama_server(configured_path):
    """Find llama-server binary. Returns (path, found_bool)."""
    expanded = os.path.expanduser(configured_path)
    if os.path.isfile(expanded) and os.access(expanded, os.X_OK):
        return expanded, True

    which_path = shutil.which("llama-server")
    if which_path:
        return which_path, True

    common = [
        os.path.expanduser("~/llama.cpp/build/bin/llama-server"),
        "/usr/local/bin/llama-server",
        "/usr/bin/llama-server",
        os.path.expanduser("~/.local/bin/llama-server"),
    ]
    if WINDOWS:
        common = [os.path.expanduser(p) for p in (
            "~/llama.cpp/llama-server.exe",
            "~/llama.cpp/build/bin/Release/llama-server.exe",
            "~/llama.cpp/build/bin/llama-server.exe",
        )]
    for p in common:
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p, True

    return expanded, False


# ─────────────────────────────────────────────────────────────────────────────


def renderer_running(names):
    """True while a Python process runs one of `names` (config "renderer_processes": scripts or -m modules)."""
    if WINDOWS:
        for proc in psutil.process_iter(["name"]):
            if "python" not in (proc.info["name"] or "").lower():
                continue
            try:
                argv = proc.cmdline()
            except (psutil.Error, OSError):
                continue
            if any(re.split(r"[\\/]", a)[-1] in names for a in argv[1:4]):
                return True
        return False
    wanted = {os.fsencode(n) for n in names}
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                argv = f.read().split(b"\0")
        except OSError:
            continue
        if not argv or b"python" not in os.path.basename(argv[0]):
            continue
        if any(os.path.basename(a) in wanted for a in argv[1:4]):
            return True
    return False


def nvidia_cards():
    """[(index, bus id like "09:00.0")] of every NVIDIA card in PCI bus order; [] without nvidia-smi."""
    try:
        r = _run(
            ["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if r.returncode != 0:
        return []
    cards = []
    for line in r.stdout.strip().splitlines():
        idx, _, bus = (p.strip() for p in line.partition(","))
        if idx.isdigit():
            cards.append((idx, bus.lower()[-7:]))   # "00000000:09:00.0" -> "09:00.0"
    return cards


def gpu_count():
    """Number of NVIDIA GPUs in this machine (0 when nvidia-smi is unavailable)."""
    return len(nvidia_cards())


def llm_cuda_index(config):
    """CUDA index of the NVIDIA card the LLM lives on: the one at config "llm_gpu_bus",
    else the last NVIDIA card in bus order. None when there is no NVIDIA card."""
    cards = nvidia_cards()
    want = str(config.get("llm_gpu_bus", "") or "").lower()[-7:]
    for idx, bus in cards:
        if want and bus == want:
            return idx
    return cards[-1][0] if cards else None


def env_from_script(path):
    """Environment after sourcing a shell script, as a dict; {} when there is none or it fails."""
    path = os.path.expanduser(path or "")
    if not path or not os.path.isfile(path):
        return {}
    if WINDOWS:
        if not path.lower().endswith((".bat", ".cmd")):
            return {}
        try:                                # /u: "set" writes UTF-16, so non-English paths survive
            r = _run(f'cmd /d /u /s /c "call "{os.path.normpath(path)}" >nul 2>&1 & set"', capture_output=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            return {}
        pairs = (line.partition("=") for line in r.stdout.decode("utf-16-le", errors="replace").splitlines())
        return {k.upper(): v for k, sep, v in pairs if sep and k}   # upper case, as os.environ has them on Windows
    try:
        r = _run(["bash", "-c", 'source "$1" >/dev/null 2>&1; env -0', "_", path],
                           capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return {}
    env = {}
    for item in r.stdout.split(b"\0"):
        k, sep, v = item.partition(b"=")
        if sep and k:
            env[k.decode(errors="replace")] = v.decode(errors="replace")
    return env


def server_devices(server_path, env):
    """Devices a llama-server build can see, as [(name, description, total_mb, free_mb)], e.g.
    ("SYCL0", "Intel(R) Arc(TM) Pro B70 Graphics", 32656, 32562); [] when it cannot say."""
    try:
        r = _run([server_path, "--list-devices"], capture_output=True, text=True,
                 timeout=60, env=env)
    except (OSError, subprocess.SubprocessError):
        return []
    return [(name, desc, int(total), int(free)) for name, desc, total, free in re.findall(
        r"^\s+([A-Za-z]+\d+): (.*) \((\d+) MiB, (\d+) MiB free\)", r.stdout + r.stderr, re.M)]


# The Intel card of a mixed pair: its llama.cpp device name, and what asking llama-server about it takes (Windows)
INTEL_CARD = {"dev": "SYCL0", "server": None, "env": None, "read": None, "at": 0.0}


def intel_card_from_server(max_age=0.0):
    """(name, description, total_mb, free_mb) of the Intel card as llama-server lists it, at most max_age seconds
    old, or None. Used on Windows, where xpu-smi may be missing or number an integrated GPU first."""
    if INTEL_CARD["read"] is None or time.monotonic() - INTEL_CARD["at"] > max_age:
        devices = server_devices(INTEL_CARD["server"], INTEL_CARD["env"]) if INTEL_CARD["server"] else []
        INTEL_CARD["read"] = next((d for d in devices if d[0] == INTEL_CARD["dev"]), None)
        INTEL_CARD["at"] = time.monotonic()
    return INTEL_CARD["read"]


def intel_vram(max_age=0.0):
    """(free_mb, total_mb) of the Intel GPU via xpu-smi (Windows: llama-server, at most max_age s old), or (None, None)."""
    if WINDOWS:
        card = intel_card_from_server(max_age)
        return (card[3], card[2]) if card else (None, None)
    try:
        r = _run(["xpu-smi", "discovery", "-d", "0", "-j"],
                           capture_output=True, text=True, timeout=5)
        d = json.loads(r.stdout) if r.returncode == 0 else {}
        total = int(d["memory_physical_size_byte"]) // (1024 * 1024)
        free = int(d["memory_free_size_byte"]) // (1024 * 1024)
        return free, total
    except Exception:
        return None, None


VRAM_VIEW = {"cuda": None, "intel": False}   # what the VRAM readout counts: these CUDA ids (None: CUDA_VISIBLE_DEVICES), and the Intel card or not


def local_vram():
    """VRAM (free_mb, total_mb) of the cards the local server uses, or (None, None).

    Sums the NVIDIA cards in VRAM_VIEW["cuda"] (nvidia-smi) and, in shared mode, the Intel card (xpu-smi).
    """
    total_free = total_total = 0
    ids = VRAM_VIEW["cuda"] if VRAM_VIEW["cuda"] is not None else os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        result = _run(
            ["nvidia-smi",
             *(["--id=" + ids] if ids else []),
             "--query-gpu=memory.free,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            for line in result.stdout.strip().splitlines():
                parts = line.split(",")
                if len(parts) >= 2:
                    total_free += int(parts[0].strip())
                    total_total += int(parts[1].strip())
    except Exception:
        pass
    if VRAM_VIEW["intel"]:
        free, total = intel_vram(max_age=20)     # polled every 2 s
        if total:
            total_free += free
            total_total += total
    if total_total > 0:
        return total_free, total_total
    return None, None


def gguf_metadata_string(path, wanted_key):
    """Read one string value from a GGUF file's metadata header, or None.

    Minimal reader (no gguf package needed): walks the key/value section and
    seeks past everything else, including the large tokenizer arrays.
    """
    import struct
    scalar = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def read(f, fmt):
        return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

    def skip_value(f, vtype):
        if vtype in scalar:
            f.seek(scalar[vtype], 1)
        elif vtype == 8:  # string
            f.seek(read(f, "Q"), 1)
        elif vtype == 9:  # array
            item_type, count = read(f, "I"), read(f, "Q")
            if item_type in scalar:
                f.seek(scalar[item_type] * count, 1)
            else:
                for _ in range(count):
                    skip_value(f, item_type)
        else:
            raise ValueError(f"unknown GGUF value type {vtype}")

    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return None
            read(f, "I")  # version
            read(f, "Q")  # tensor count
            for _ in range(read(f, "Q")):
                key = f.read(read(f, "Q")).decode("utf-8", "replace")
                vtype = read(f, "I")
                if key == wanted_key and vtype == 8:
                    return f.read(read(f, "Q")).decode("utf-8", "replace")
                skip_value(f, vtype)
    except (OSError, ValueError, struct.error):
        pass
    return None


_KV_ELEM_BYTES = {"f16": 2.0, "q8_0": 34 / 32, "q5_1": 24 / 32, "q4_1": 20 / 32, "q4_0": 18 / 32}


def gguf_metadata(path, keys):
    """Values of the wanted GGUF metadata keys as a dict: numbers, strings and small number arrays.
    Same minimal reader as gguf_metadata_string; keys that are absent are left out."""
    import struct
    fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    wanted, found = set(keys), {}

    def read(f, code):
        return struct.unpack("<" + code, f.read(struct.calcsize("<" + code)))[0]

    def value(f, vtype, keep):
        if vtype in fmt:
            return read(f, fmt[vtype])
        if vtype == 8:
            n = read(f, "Q")
            if keep:
                return f.read(n).decode("utf-8", "replace")
            f.seek(n, 1)
            return None
        if vtype == 9:
            item, count = read(f, "I"), read(f, "Q")
            if item in fmt:
                if keep and count <= 4096:
                    return [read(f, fmt[item]) for _ in range(count)]
                f.seek(struct.calcsize("<" + fmt[item]) * count, 1)
                return None
            for _ in range(count):
                value(f, item, False)
            return None
        raise ValueError(f"unknown GGUF value type {vtype}")

    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return found
            read(f, "I")  # version
            read(f, "Q")  # tensor count
            for _ in range(read(f, "Q")):
                key = f.read(read(f, "Q")).decode("utf-8", "replace")
                v = value(f, read(f, "I"), key in wanted)
                if key in wanted:
                    found[key] = v
                    if len(found) == len(wanted):
                        break
    except (OSError, ValueError, struct.error):
        pass
    return found


def gguf_model_info(path):
    """{"arch", "experts", "kv_elems_per_token"} from a GGUF header. kv_elems_per_token (K plus V values
    cached per token over all layers) is None when the header does not say enough, e.g. MLA models."""
    arch = gguf_metadata(path, ["general.architecture"]).get("general.architecture")
    if not arch:
        return {}
    k = lambda s: f"{arch}.{s}"
    m = gguf_metadata(path, [k("block_count"), k("embedding_length"), k("attention.head_count"),
                             k("attention.head_count_kv"), k("attention.key_length"),
                             k("attention.value_length"), k("expert_count"), k("attention.kv_lora_rank")])
    info = {"arch": arch, "experts": m.get(k("expert_count")) or 0, "kv_elems_per_token": None}
    n_layer, embd, n_head = m.get(k("block_count")), m.get(k("embedding_length")), m.get(k("attention.head_count"))
    if not n_layer or m.get(k("attention.kv_lora_rank")):
        return info
    if isinstance(n_head, list):
        n_head = max(n_head) or None
    kl = m.get(k("attention.key_length")) or (embd // n_head if embd and n_head else None)
    vl = m.get(k("attention.value_length")) or kl
    hkv = m.get(k("attention.head_count_kv"), n_head)
    heads = hkv if isinstance(hkv, list) else [hkv] * n_layer
    if kl and heads and all(isinstance(h, int) for h in heads):
        info["kv_elems_per_token"] = sum(heads) * (kl + vl)
    return info


def local_ram_available_mb():
    """Return available system RAM (MemAvailable on Linux) in MB, or None if unavailable."""
    if WINDOWS:
        return psutil.virtual_memory().available // (1024 * 1024)
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


# System RAM held back for the OS/desktop when spilling model layers out of VRAM.
SOLO_RAM_RESERVE_GB = 4.0


class WorkerPinger(QThread):
    """Background thread that TCP-pings each worker every few seconds."""

    results = pyqtSignal(list, int)  # [(host, port, name, alive, latency_ms), ...], generation

    def __init__(self, workers, agent_port, generation, parent=None):
        super().__init__(parent)
        self.workers = workers
        self._agent_port = agent_port
        self._generation = generation
        self._running = True

    def run(self):
        while self._running:
            statuses = []
            for host, port, name in self.workers:
                if host == "local":
                    statuses.append((host, port, name, True, 0.0))
                else:
                    alive, latency = self._ping(host, port)
                    # RPC port busy (server holding connection) — check agent port
                    if not alive:
                        alive, latency = self._ping(host, self._agent_port)
                    statuses.append((host, port, name, alive, latency))
            self.results.emit(statuses, self._generation)
            self.msleep(PING_INTERVAL_MS)

    def stop(self):
        self._running = False
        self.wait()

    @staticmethod
    def _ping(host, port, timeout=1.0):
        try:
            t0 = time.monotonic()
            with socket.create_connection((host, port), timeout=timeout):
                latency = (time.monotonic() - t0) * 1000
            return True, round(latency, 1)
        except (OSError, socket.timeout):
            return False, 0.0


class WorkerAgentPoller(QThread):
    """Polls worker-agent HTTP endpoints + local nvidia-smi for VRAM/battery."""

    results = pyqtSignal(dict, int)  # {host: {vram_free_mb, vram_total_mb, ...}}, generation

    def __init__(self, workers, agent_port, generation, parent=None):
        super().__init__(parent)
        self.workers = workers
        self._agent_port = agent_port
        self._generation = generation
        self._running = True

    def run(self):
        cache = {}
        while self._running:
            info = {}
            for host, _port, _name in self.workers:
                if host == "local":
                    free, total = local_vram()
                    data = {
                        "vram_free_mb": free,
                        "vram_total_mb": total,
                        "battery_pct": None,
                        "power_source": "AC",
                    }
                else:
                    data = self._query(host, self._agent_port)
                # Keep last good data if this poll returned empty
                if data:
                    cache[host] = data
                info[host] = cache.get(host, {})
            self.results.emit(info, self._generation)
            self.msleep(PING_INTERVAL_MS)

    def stop(self):
        self._running = False
        self.wait()

    @staticmethod
    def _query(host, agent_port):
        # Quick TCP check first — avoids slow urllib timeout on unreachable hosts
        try:
            with socket.create_connection((host, agent_port), timeout=0.5):
                pass
        except (OSError, socket.timeout):
            return {}
        try:
            req = urllib.request.Request(f"http://{host}:{agent_port}/")
            with urllib.request.urlopen(req, timeout=1) as resp:
                return json.loads(resp.read())
        except Exception:
            return {}


class ServerMonitor(QThread):
    """Polls llama-server /slots endpoint for inference activity."""

    slots_updated = pyqtSignal(list)
    server_health = pyqtSignal(str)

    def __init__(self, base_url="http://localhost:8080", parent=None):
        super().__init__(parent)
        self.base_url = base_url
        self._running = True

    def run(self):
        while self._running:
            try:
                req = urllib.request.Request(f"{self.base_url}/slots")
                with urllib.request.urlopen(req, timeout=2) as resp:
                    slots = json.loads(resp.read())
                self.slots_updated.emit(slots)
                self.server_health.emit("ok")
            except Exception:
                self.slots_updated.emit([])
                self.server_health.emit("loading")
            self.msleep(SERVER_POLL_INTERVAL_MS)

    def stop(self):
        self._running = False
        self.wait()


def model_family(name):
    """What the quantizations and versions of one model share: its name up to and including the size
    ("TheDrummer_Cydonia-24B-v4.3-Q6_K.gguf" -> "thedrummer_cydonia-24b"), else the name without the quantization."""
    base = re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", name, flags=re.I)
    m = re.match(r".+?[-_. ]\d+(\.\d+)?B(?![A-Za-z0-9])", base, re.I)
    return (m.group(0) if m else re.sub(r"[-_.](UD-)?(I?Q\d\w*|B?F(16|32))$", "", base, flags=re.I)).lower()


def find_mmproj(model_path):
    """The vision file (mmproj) lying next to a model, found by name: mmproj-<model name>.gguf. None without one."""
    folder, name = os.path.split(model_path)
    try:
        names = sorted(f for f in os.listdir(folder) if is_mmproj(f))
    except OSError:
        return None
    for f in names:
        if model_family(re.sub(r"[-_.]?mmproj[-_.]?", "", f, flags=re.I)) == model_family(name):
            return os.path.join(folder, f)
    return None


def is_mmproj(name):
    return "mmproj" in name.lower() and name.lower().endswith(".gguf")


def gguf_total_bytes(path):
    """Bytes of a GGUF model, every shard of a split one (name-00001-of-00003.gguf) counted."""
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", path)
    if not m:
        return os.path.getsize(path)
    base, n = path[:m.start()], int(m.group(2))
    return sum(os.path.getsize(f"{base}-{i:05d}-of-{n:05d}.gguf") for i in range(1, n + 1))


def gpu_signature(llm_idx):
    """"NVIDIA name + Intel name" of a mixed pair: a calibrated split belongs to this pair of cards."""
    names = []
    try:
        out = _run(["nvidia-smi", "--id=" + str(llm_idx), "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=5).stdout.strip()
        names.append(out.splitlines()[0] if out else "?")
    except Exception:
        names.append("?")
    if WINDOWS:
        card = intel_card_from_server(max_age=3600)
        return " + ".join(names + [card[1] if card else "?"])
    try:
        r = _run(["xpu-smi", "discovery", "-d", "0", "-j"], capture_output=True, text=True, timeout=5)
        names.append(json.loads(r.stdout).get("device_name", "?"))
    except Exception:
        names.append("?")
    return " + ".join(names)


class SplitCalibrator(QThread):
    """Generation speed of a model split between the NVIDIA card (CUDA0) and the Intel card (SYCL0) at a few
    shares of the layers on the NVIDIA card (llama-bench, 64 tokens, best of 2). Emits {share: tokens/s or None}."""

    progress = pyqtSignal(str)
    done = pyqtSignal(object)

    def __init__(self, bench, model, shares, env):
        super().__init__()
        self.bench, self.model, self.shares, self.env = bench, model, shares, env

    def run(self):
        results = {}
        for n, share in enumerate(self.shares, 1):
            if self.isInterruptionRequested():
                break
            self.progress.emit(f"Calibrating {n}/{len(self.shares)}: {share:.0%} of the layers on the NVIDIA card...")
            cmd = [self.bench, "-m", self.model, "-dev", f"CUDA0/{INTEL_CARD['dev']}", "-ngl", "99", "-fa", "1",
                   "-ts", f"{share:.2f}/{1 - share:.2f}", "-p", "0", "-n", "64", "-r", "2", "-o", "json"]
            try:
                r = _run(cmd, env=self.env, capture_output=True, text=True, timeout=900)
                rows = json.loads(r.stdout) if r.returncode == 0 else []
                results[share] = max((row.get("avg_ts", 0) for row in rows), default=0) or None
            except Exception:
                results[share] = None
            tps = results[share]
            self.progress.emit(f"  {share:.0%} on the NVIDIA card: " + (f"{tps:.1f} tokens/s" if tps else "failed (out of memory?)"))
        self.done.emit(results)


class LogReader(QThread):
    """Reads a subprocess pipe and emits lines for the log panel."""

    line_ready = pyqtSignal(str)

    def __init__(self, pipe, parent=None):
        super().__init__(parent)
        self.pipe = pipe
        self._running = True

    def run(self):
        try:
            for line in iter(self.pipe.readline, b""):
                if not self._running:
                    break
                text = line.decode("utf-8", errors="replace").rstrip()
                if text:
                    self.line_ready.emit(text)
        except (ValueError, OSError):
            pass  # pipe closed

    def stop(self):
        self._running = False
        self.wait(2000)


# ── Worker Input Dialog ──────────────────────────────────────────────────────

class _WorkerInputDialog(QDialog):
    """Small dialog to add or edit a single worker entry."""

    def __init__(self, parent=None, name="", ip="", port=50052):
        super().__init__(parent)
        self.setWindowTitle("Worker")
        layout = QFormLayout(self)

        self.name_edit = QLineEdit(name)
        self.ip_edit = QLineEdit(ip)
        self.port_spin = QSpinBox()
        self.port_spin.setRange(1, 65535)
        self.port_spin.setValue(port)

        layout.addRow("Name:", self.name_edit)
        layout.addRow("IP:", self.ip_edit)
        layout.addRow("RPC Port:", self.port_spin)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def values(self):
        return self.name_edit.text().strip(), self.ip_edit.text().strip(), self.port_spin.value()


# ── Options Dialog (Tabbed) ──────────────────────────────────────────────────

class OptionsDialog(QDialog):
    """Tabbed dialog for workers, paths, ports, and theme settings."""

    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Options")
        self.setMinimumWidth(560)
        self.config = dict(config)  # working copy
        self.config["workers"] = [dict(r) for r in config.get("workers", [])]

        layout = QVBoxLayout(self)

        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)

        # ── Tab 1: Workers ──
        workers_tab = QWidget()
        wl = QVBoxLayout(workers_tab)

        self.table = QTableWidget(len(self.config["workers"]), 3)
        self.table.setHorizontalHeaderLabels(["Name", "IP", "RPC Port"])
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.verticalHeader().setVisible(False)
        self._populate_table()
        wl.addWidget(self.table)

        btn_row = QHBoxLayout()
        add_btn = QPushButton("Add")
        add_btn.clicked.connect(self._on_add)
        edit_btn = QPushButton("Edit")
        edit_btn.clicked.connect(self._on_edit)
        remove_btn = QPushButton("Remove")
        remove_btn.clicked.connect(self._on_remove)
        btn_row.addWidget(add_btn)
        btn_row.addWidget(edit_btn)
        btn_row.addWidget(remove_btn)
        btn_row.addStretch()
        wl.addLayout(btn_row)

        self.tabs.addTab(workers_tab, "Workers")

        # ── Tab 2: Paths & Ports ──
        paths_tab = QWidget()
        fl = QFormLayout(paths_tab)

        # Model directory
        model_row = QHBoxLayout()
        self.model_dir_edit = QLineEdit(config.get("model_dir", "~/models"))
        model_browse = QPushButton("Browse...")
        model_browse.setFixedWidth(80)
        model_browse.clicked.connect(self._browse_model_dir)
        model_row.addWidget(self.model_dir_edit)
        model_row.addWidget(model_browse)
        fl.addRow("Model directory:", model_row)

        # llama-server path
        server_row = QHBoxLayout()
        self.server_path_edit = QLineEdit(config.get("llama_server", ""))
        server_browse = QPushButton("Browse...")
        server_browse.setFixedWidth(80)
        server_browse.clicked.connect(self._browse_server_path)
        server_row.addWidget(self.server_path_edit)
        server_row.addWidget(server_browse)
        fl.addRow("llama-server path:", server_row)

        # Agent port
        self.agent_port_spin = QSpinBox()
        self.agent_port_spin.setRange(1, 65535)
        self.agent_port_spin.setValue(config.get("agent_port", 50053))
        fl.addRow("Agent port:", self.agent_port_spin)

        # Server listen port
        self.server_port_spin = QSpinBox()
        self.server_port_spin.setRange(1, 65535)
        self.server_port_spin.setValue(config.get("server_port", 8080))
        fl.addRow("Server listen port:", self.server_port_spin)

        # Local machine name
        self.local_name_edit = QLineEdit(config.get("local_name", f"{socket.gethostname()} (local)"))
        fl.addRow("Local machine name:", self.local_name_edit)

        # Parallel slots
        self.parallel_spin = QSpinBox()
        self.parallel_spin.setRange(1, 64)
        self.parallel_spin.setValue(config.get("parallel_slots", 1))
        fl.addRow("Parallel slots:", self.parallel_spin)

        # Theme
        self.theme_combo = QComboBox()
        self.theme_combo.addItems(["dark", "light"])
        current_theme = config.get("theme", "dark")
        idx = self.theme_combo.findText(current_theme)
        if idx >= 0:
            self.theme_combo.setCurrentIndex(idx)
        fl.addRow("Theme:", self.theme_combo)

        self.tabs.addTab(paths_tab, "Paths && Ports")

        # ── Dialog buttons ──
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._apply_and_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _populate_table(self):
        workers = self.config["workers"]
        self.table.setRowCount(len(workers))
        for row, r in enumerate(workers):
            self.table.setItem(row, 0, QTableWidgetItem(r["name"]))
            self.table.setItem(row, 1, QTableWidgetItem(r["ip"]))
            item = QTableWidgetItem(str(r["port"]))
            item.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(row, 2, item)

    def _on_add(self):
        dlg = _WorkerInputDialog(self)
        if dlg.exec_() == QDialog.Accepted:
            name, ip, port = dlg.values()
            if not ip:
                QMessageBox.warning(self, "Invalid", "IP address is required.")
                return
            self.config["workers"].append({"ip": ip, "port": port, "name": name or ip})
            self._populate_table()

    def _on_edit(self):
        row = self.table.currentRow()
        if row < 0:
            return
        r = self.config["workers"][row]
        dlg = _WorkerInputDialog(self, name=r["name"], ip=r["ip"], port=r["port"])
        if dlg.exec_() == QDialog.Accepted:
            name, ip, port = dlg.values()
            if not ip:
                QMessageBox.warning(self, "Invalid", "IP address is required.")
                return
            self.config["workers"][row] = {"ip": ip, "port": port, "name": name or ip}
            self._populate_table()

    def _on_remove(self):
        row = self.table.currentRow()
        if row < 0:
            return
        name = self.config["workers"][row].get("name", "this worker")
        reply = QMessageBox.question(
            self, "Confirm Remove",
            f"Remove worker \"{name}\"?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            del self.config["workers"][row]
            self._populate_table()

    def _browse_model_dir(self):
        d = QFileDialog.getExistingDirectory(
            self, "Select Model Directory",
            os.path.expanduser(self.model_dir_edit.text()),
        )
        if d:
            self.model_dir_edit.setText(d)

    def _browse_server_path(self):
        f, _ = QFileDialog.getOpenFileName(
            self, "Select llama-server Binary",
            os.path.expanduser(self.server_path_edit.text()),
        )
        if f:
            self.server_path_edit.setText(f)

    def _apply_and_accept(self):
        self.config["model_dir"] = self.model_dir_edit.text().strip() or "~/models"
        self.config["llama_server"] = self.server_path_edit.text().strip()
        self.config["agent_port"] = self.agent_port_spin.value()
        self.config["server_port"] = self.server_port_spin.value()
        self.config["local_name"] = self.local_name_edit.text().strip() or f"{socket.gethostname()} (local)"
        self.config["parallel_slots"] = self.parallel_spin.value()
        self.config["theme"] = self.theme_combo.currentText()
        self.accept()


# ── Sampler Dialog ────────────────────────────────────────────────────────────

class SamplerDialog(QDialog):
    """Tabbed dialog for sampler settings with profile CRUD and model associations."""

    def __init__(self, config, model_list=None, parent=None, profile=None):
        """profile: the one to open for editing; the profile used for launching then stays as it is."""
        super().__init__(parent)
        self._editing = profile
        self.setWindowTitle("Sampler Settings")
        self.setMinimumSize(540, 600)
        self.config = dict(config)
        self._model_list = model_list or []

        # Ensure sampler config keys exist
        if "sampler_profiles" not in self.config:
            self.config["sampler_profiles"] = {"Default": dict(_DEFAULT_SAMPLER_PROFILE)}
        profiles = self.config["sampler_profiles"]
        if "Default" not in profiles:
            profiles["Default"] = dict(_DEFAULT_SAMPLER_PROFILE)
        if "active_sampler_profile" not in self.config:
            self.config["active_sampler_profile"] = "Default"
        if "model_profile_map" not in self.config:
            self.config["model_profile_map"] = {}

        layout = QVBoxLayout(self)

        # ── Profile selector row ──
        profile_row = QHBoxLayout()
        profile_row.addWidget(QLabel("Profile:"))
        self.profile_combo = QComboBox()
        self.profile_combo.setMinimumWidth(160)
        self._refresh_profile_combo()
        self.profile_combo.currentTextChanged.connect(self._on_profile_changed)
        profile_row.addWidget(self.profile_combo, 1)

        new_btn = QPushButton("New")
        new_btn.setFixedWidth(55)
        new_btn.clicked.connect(self._on_new_profile)
        profile_row.addWidget(new_btn)

        self.save_btn = QPushButton("Save")
        self.save_btn.setFixedWidth(55)
        self.save_btn.clicked.connect(self._on_save_profile)
        profile_row.addWidget(self.save_btn)

        self.rename_btn = QPushButton("Rename")
        self.rename_btn.setFixedWidth(65)
        self.rename_btn.clicked.connect(self._on_rename_profile)
        profile_row.addWidget(self.rename_btn)

        self.delete_btn = QPushButton("Delete")
        self.delete_btn.setFixedWidth(60)
        self.delete_btn.clicked.connect(self._on_delete_profile)
        profile_row.addWidget(self.delete_btn)

        layout.addLayout(profile_row)

        # ── Tabbed settings area ──
        self.tabs = QTabWidget()
        self._fields = {}   # key → QLineEdit / QCheckBox / QTextEdit
        self._toggles = {}  # key → QCheckBox (enable/disable toggle)

        for tab_name, fields in _SAMPLER_TABS.items():
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            container = QWidget()
            form = QFormLayout(container)
            form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)

            for key, label in fields:
                default_val = _DEFAULT_SAMPLER_PROFILE.get(key, "")
                if key in _BOOL_FIELDS:
                    widget = QCheckBox()
                    widget.setChecked(bool(default_val))
                elif key in _MULTILINE_FIELDS:
                    widget = QTextEdit()
                    widget.setMaximumHeight(100)
                    widget.setPlainText(str(default_val) if default_val else "")
                else:
                    widget = QLineEdit(str(default_val))

                # Enable/disable toggle checkbox
                toggle = QCheckBox()
                toggle.setChecked(True)
                toggle.setToolTip(f"Enable/disable {label}")
                toggle.toggled.connect(lambda checked, w=widget: w.setEnabled(checked))
                self._toggles[key] = toggle

                row_layout = QHBoxLayout()
                row_layout.addWidget(toggle)
                row_layout.addWidget(widget, 1)

                self._fields[key] = widget
                form.addRow(label + ":", row_layout)

            scroll.setWidget(container)
            self.tabs.addTab(scroll, tab_name)

        # ── Model Associations tab ──
        assoc_widget = QWidget()
        assoc_layout = QVBoxLayout(assoc_widget)
        assoc_layout.addWidget(QLabel(
            "Assign sampler profiles to models. When a model is launched,\n"
            "its assigned profile will be used automatically."
        ))

        self.assoc_table = QTableWidget(0, 3)
        self.assoc_table.setHorizontalHeaderLabels(["Model", "Profile", ""])
        hdr = self.assoc_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.assoc_table.verticalHeader().setVisible(False)
        self.assoc_table.setEditTriggers(QTableWidget.NoEditTriggers)
        assoc_layout.addWidget(self.assoc_table)

        assoc_btn_row = QHBoxLayout()
        add_assoc_btn = QPushButton("Add Association")
        add_assoc_btn.clicked.connect(self._on_add_association)
        assoc_btn_row.addWidget(add_assoc_btn)
        assoc_btn_row.addStretch()
        assoc_layout.addLayout(assoc_btn_row)

        self.tabs.addTab(assoc_widget, "Model Associations")

        layout.addWidget(self.tabs)

        # ── Dialog buttons ──
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._apply_and_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        # Load the active profile into fields
        self._populate_fields(self.config["active_sampler_profile"])
        self._populate_assoc_table()
        self._update_default_protection()
        if profile:
            self.profile_combo.setCurrentText(profile)

    # ── Profile combo helpers ──

    def _refresh_profile_combo(self):
        self.profile_combo.blockSignals(True)
        self.profile_combo.clear()
        profiles = self.config["sampler_profiles"]
        # Always put Default first
        self.profile_combo.addItem("Default")
        for name in sorted(profiles.keys()):
            if name != "Default":
                self.profile_combo.addItem(name)
        active = self.config.get("active_sampler_profile", "Default")
        idx = self.profile_combo.findText(active)
        if idx >= 0:
            self.profile_combo.setCurrentIndex(idx)
        self.profile_combo.blockSignals(False)

    def _update_default_protection(self):
        is_default = self.profile_combo.currentText() == "Default"
        self.save_btn.setEnabled(not is_default)
        self.delete_btn.setEnabled(not is_default)
        self.rename_btn.setEnabled(not is_default)
        # Make fields and toggles read-only for Default
        for key, widget in self._fields.items():
            toggle = self._toggles.get(key)
            if is_default:
                if toggle:
                    toggle.setEnabled(False)
                if isinstance(widget, QCheckBox):
                    widget.setEnabled(False)
                elif isinstance(widget, QTextEdit):
                    widget.setReadOnly(True)
                else:
                    widget.setReadOnly(True)
            else:
                if toggle:
                    toggle.setEnabled(True)
                    enabled = toggle.isChecked()
                else:
                    enabled = True
                if isinstance(widget, QCheckBox):
                    widget.setEnabled(enabled)
                elif isinstance(widget, QTextEdit):
                    widget.setReadOnly(not enabled)
                    widget.setEnabled(enabled)
                else:
                    widget.setReadOnly(not enabled)
                    widget.setEnabled(enabled)

    def _populate_fields(self, profile_name):
        profiles = self.config["sampler_profiles"]
        profile = profiles.get(profile_name, _DEFAULT_SAMPLER_PROFILE)
        enabled_map = profile.get("_enabled", {})
        for key, widget in self._fields.items():
            val = profile.get(key, _DEFAULT_SAMPLER_PROFILE.get(key, ""))
            if isinstance(widget, QCheckBox):
                widget.setChecked(bool(val))
            elif isinstance(widget, QTextEdit):
                widget.setPlainText(str(val) if val else "")
            else:
                widget.setText(str(val))
            # Restore enabled/disabled toggle (default to enabled)
            toggle = self._toggles.get(key)
            if toggle:
                toggle.setChecked(enabled_map.get(key, True))

    def _read_fields(self):
        """Read all field values, returning a dict with properly typed values."""
        result = {}
        enabled_map = {}
        for key, widget in self._fields.items():
            toggle = self._toggles.get(key)
            if toggle:
                enabled_map[key] = toggle.isChecked()
            if isinstance(widget, QCheckBox):
                result[key] = widget.isChecked()
            elif isinstance(widget, QTextEdit):
                result[key] = widget.toPlainText().strip()
            else:
                text = widget.text().strip()
                # Try to parse as number
                if key not in _MULTILINE_FIELDS:
                    try:
                        result[key] = int(text)
                        continue
                    except ValueError:
                        pass
                    try:
                        result[key] = float(text)
                        continue
                    except ValueError:
                        pass
                result[key] = text
        result["_enabled"] = enabled_map
        return result

    # ── Profile CRUD ──

    def _on_profile_changed(self, name):
        if not name:
            return
        self._populate_fields(name)
        self._update_default_protection()

    def _on_new_profile(self):
        name, ok = QInputDialog.getText(self, "New Profile", "Profile name:")
        if not ok or not name.strip():
            return
        name = name.strip()
        if name.lower() == "default":
            QMessageBox.warning(self, "Reserved Name",
                                "Cannot create a profile named 'Default'.")
            return
        if name in self.config["sampler_profiles"]:
            QMessageBox.warning(self, "Duplicate",
                                f"Profile '{name}' already exists.")
            return
        # Clone current field values into new profile
        self.config["sampler_profiles"][name] = self._read_fields()
        self._refresh_profile_combo()
        self.profile_combo.setCurrentText(name)

    def _on_save_profile(self):
        name = self.profile_combo.currentText()
        if name == "Default":
            QMessageBox.warning(self, "Protected",
                                "The Default profile cannot be overwritten.")
            return
        self.config["sampler_profiles"][name] = self._read_fields()
        QMessageBox.information(self, "Saved", f"Profile '{name}' saved.")

    def _on_rename_profile(self):
        old_name = self.profile_combo.currentText()
        if old_name == "Default":
            return
        new_name, ok = QInputDialog.getText(self, "Rename Profile",
                                            "New name:", text=old_name)
        if not ok or not new_name.strip():
            return
        new_name = new_name.strip()
        if new_name.lower() == "default":
            QMessageBox.warning(self, "Reserved Name",
                                "Cannot rename to 'Default'.")
            return
        if new_name in self.config["sampler_profiles"]:
            QMessageBox.warning(self, "Duplicate",
                                f"Profile '{new_name}' already exists.")
            return
        profiles = self.config["sampler_profiles"]
        profiles[new_name] = profiles.pop(old_name)
        # Update model associations
        model_map = self.config.get("model_profile_map", {})
        for model, prof in list(model_map.items()):
            if prof == old_name:
                model_map[model] = new_name
        for prompt in self.config.get("system_prompts") or []:
            if prompt.get("sampler") == old_name:
                prompt["sampler"] = new_name
        if self.config.get("active_sampler_profile") == old_name:
            self.config["active_sampler_profile"] = new_name
        self._refresh_profile_combo()
        self.profile_combo.setCurrentText(new_name)
        self._populate_assoc_table()

    def _on_delete_profile(self):
        name = self.profile_combo.currentText()
        if name == "Default":
            QMessageBox.warning(self, "Protected",
                                "The Default profile cannot be deleted.")
            return
        users = [p["name"] for p in self.config.get("system_prompts") or [] if p.get("sampler") == name]
        reply = QMessageBox.question(
            self, "Delete Profile",
            f"Delete profile '{name}'?" + (f"\nThese system prompts go back to Default: {', '.join(users)}" if users else ""),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return
        for prompt in self.config.get("system_prompts") or []:
            if prompt.get("sampler") == name:
                prompt["sampler"] = "Default"
        del self.config["sampler_profiles"][name]
        # Clean up model associations pointing to this profile
        model_map = self.config.get("model_profile_map", {})
        for model in [m for m, p in model_map.items() if p == name]:
            del model_map[model]
        if self.config.get("active_sampler_profile") == name:
            self.config["active_sampler_profile"] = "Default"
        self._refresh_profile_combo()
        self.profile_combo.setCurrentText("Default")
        self._populate_assoc_table()

    # ── Model Associations ──

    def _populate_assoc_table(self):
        model_map = self.config.get("model_profile_map", {})
        self.assoc_table.setRowCount(len(model_map))
        for row, (model, profile) in enumerate(sorted(model_map.items())):
            self.assoc_table.setItem(row, 0, QTableWidgetItem(model))
            self.assoc_table.setItem(row, 1, QTableWidgetItem(profile))
            remove_btn = QPushButton("Remove")
            remove_btn.clicked.connect(lambda checked, m=model: self._remove_association(m))
            self.assoc_table.setCellWidget(row, 2, remove_btn)

    def _on_add_association(self):
        if not self._model_list:
            QMessageBox.information(self, "No Models",
                                    "No models found. Add models to your model directory first.")
            return
        model, ok = QInputDialog.getItem(
            self, "Select Model", "Model:", self._model_list, 0, False)
        if not ok or not model:
            return
        profile_names = list(self.config["sampler_profiles"].keys())
        profile, ok = QInputDialog.getItem(
            self, "Select Profile", "Sampler profile:", profile_names, 0, False)
        if not ok or not profile:
            return
        self.config.setdefault("model_profile_map", {})[model] = profile
        self._populate_assoc_table()

    def _remove_association(self, model):
        model_map = self.config.get("model_profile_map", {})
        if model in model_map:
            del model_map[model]
        self._populate_assoc_table()

    # ── Apply ──

    def _apply_and_accept(self):
        name = self.profile_combo.currentText()
        # Auto-save current edits if not Default
        if name != "Default":
            self.config["sampler_profiles"][name] = self._read_fields()
        if not self._editing:
            self.config["active_sampler_profile"] = name
        self.accept()


# ── Generate Worker Dialog ────────────────────────────────────────────────────

class GenerateWorkerDialog(QDialog):
    """Dialog to generate a pre-configured worker script for any OS."""

    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Generate Worker Script")
        self.setMinimumWidth(400)
        self._config = config

        layout = QFormLayout(self)

        # Worker selector
        self.worker_combo = QComboBox()
        for w in config.get("workers", []):
            self.worker_combo.addItem(w.get("name", w["ip"]), w)
        self.worker_combo.currentIndexChanged.connect(self._on_worker_changed)
        layout.addRow("Worker:", self.worker_combo)

        # RPC Port
        self.rpc_port_spin = QSpinBox()
        self.rpc_port_spin.setRange(1, 65535)
        layout.addRow("RPC Port:", self.rpc_port_spin)

        # Agent Port
        self.agent_port_spin = QSpinBox()
        self.agent_port_spin.setRange(1, 65535)
        self.agent_port_spin.setValue(config.get("agent_port", 50053))
        layout.addRow("Agent Port:", self.agent_port_spin)

        # Target OS
        self.os_combo = QComboBox()
        self.os_combo.addItems(["Auto-detect", "Windows", "Linux", "macOS"])
        layout.addRow("Target OS:", self.os_combo)

        # Buttons
        btn_row = QHBoxLayout()
        save_btn = QPushButton("Save As...")
        save_btn.clicked.connect(self._on_save)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(save_btn)
        btn_row.addWidget(cancel_btn)
        layout.addRow(btn_row)

        # Initialize ports from first worker
        self._on_worker_changed(0)

    def _on_worker_changed(self, index):
        data = self.worker_combo.currentData()
        if data:
            self.rpc_port_spin.setValue(data.get("port", 50052))

    def _on_save(self):
        target_os = self.os_combo.currentText()
        if target_os == "Auto-detect":
            target_os = platform.system()
            if target_os == "Darwin":
                target_os = "macOS"

        # Read template
        template_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "workers", "llama-worker.py"
        )
        try:
            with open(template_path, "r", encoding="utf-8") as f:
                content = f.read()
        except OSError as e:
            QMessageBox.critical(self, "Error", f"Could not read template:\n{e}")
            return

        # Substitute ports
        content = content.replace(
            "DEFAULT_RPC_PORT = 50052",
            f"DEFAULT_RPC_PORT = {self.rpc_port_spin.value()}",
        )
        content = content.replace(
            "DEFAULT_AGENT_PORT = 50053",
            f"DEFAULT_AGENT_PORT = {self.agent_port_spin.value()}",
        )

        if target_os == "Windows":
            # Strip shebang, prepend polyglot header, save as .cmd
            if content.startswith("#!/"):
                content = content[content.index("\n") + 1:]
            content = _CMD_POLYGLOT_HEADER + content
            default_name = "llama-worker.cmd"
            filter_str = "CMD Script (*.cmd);;All Files (*)"
        else:
            default_name = "llama-worker.py"
            filter_str = "Python Script (*.py);;All Files (*)"

        path, _ = QFileDialog.getSaveFileName(
            self, "Save Worker Script", default_name, filter_str,
        )
        if not path:
            return

        try:
            with open(path, "w", newline="\n", encoding="utf-8") as f:
                f.write(content)
            if target_os != "Windows":
                os.chmod(path, 0o755)
            QMessageBox.information(
                self, "Success",
                f"Worker script saved to:\n{path}\n\n"
                f"RPC port: {self.rpc_port_spin.value()}\n"
                f"Agent port: {self.agent_port_spin.value()}\n"
                f"Target OS: {target_os}",
            )
            self.accept()
        except OSError as e:
            QMessageBox.critical(self, "Error", f"Could not save file:\n{e}")


# ── SSH Deploy Thread ─────────────────────────────────────────────────────────

class SSHDeployThread(QThread):
    """Background thread that deploys worker script to a remote machine via SSH."""

    log_line = pyqtSignal(str)
    finished_signal = pyqtSignal(bool, str)

    _SSH_OPTS = [
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=10",
        "-o", "StrictHostKeyChecking=accept-new",
    ]

    def __init__(self, host, username, key_file, rpc_port, agent_port,
                 remote_path, template_path, parent=None):
        super().__init__(parent)
        self._host = host
        self._username = username
        self._key_file = key_file
        self._rpc_port = rpc_port
        self._agent_port = agent_port
        self._remote_path = remote_path
        self._template_path = template_path

    def _ssh_base(self):
        cmd = ["ssh"] + self._SSH_OPTS
        if self._key_file:
            cmd += ["-i", self._key_file]
        cmd.append(f"{self._username}@{self._host}")
        return cmd

    def _run_cmd(self, cmd, description):
        self.log_line.emit(f"  $ {' '.join(cmd)}")
        try:
            result = _run(
                cmd, capture_output=True, text=True, timeout=30,
            )
            if result.stdout.strip():
                self.log_line.emit(f"  {result.stdout.strip()}")
            if result.stderr.strip():
                self.log_line.emit(f"  {result.stderr.strip()}")
            return result
        except subprocess.TimeoutExpired:
            self.log_line.emit(f"  TIMEOUT: {description}")
            return None
        except FileNotFoundError:
            self.log_line.emit(f"  ERROR: command not found")
            return None

    def run(self):
        try:
            # Step 1: Detect remote OS
            self.log_line.emit("[1/6] Detecting remote OS...")
            result = self._run_cmd(self._ssh_base() + ["uname", "-s"], "uname")
            if not result or result.returncode != 0:
                self.finished_signal.emit(False, "Failed to connect or detect OS")
                return

            uname = result.stdout.strip()
            if uname.startswith(("MINGW", "MSYS", "CYGWIN")):
                remote_os = "Windows"
            elif uname == "Darwin":
                remote_os = "macOS"
            else:
                remote_os = "Linux"
            self.log_line.emit(f"  Remote OS: {remote_os} ({uname})")

            # Step 2: Read template and substitute ports
            self.log_line.emit("[2/6] Preparing worker script...")
            try:
                with open(self._template_path, "r", encoding="utf-8") as f:
                    content = f.read()
            except OSError as e:
                self.finished_signal.emit(False, f"Cannot read template: {e}")
                return

            content = content.replace(
                "DEFAULT_RPC_PORT = 50052",
                f"DEFAULT_RPC_PORT = {self._rpc_port}",
            )
            content = content.replace(
                "DEFAULT_AGENT_PORT = 50053",
                f"DEFAULT_AGENT_PORT = {self._agent_port}",
            )

            if remote_os == "Windows":
                if content.startswith("#!/"):
                    content = content[content.index("\n") + 1:]
                content = _CMD_POLYGLOT_HEADER + content

            self.log_line.emit(f"  Ports: RPC={self._rpc_port}, Agent={self._agent_port}")

            # Step 3: Write to temp file
            suffix = ".cmd" if remote_os == "Windows" else ".py"
            tmp = tempfile.NamedTemporaryFile(
                mode="w", suffix=suffix, delete=False, newline="\n", encoding="utf-8",
            )
            tmp.write(content)
            tmp.close()

            # Step 4: Kill existing worker on remote
            self.log_line.emit("[3/6] Stopping existing worker (if any)...")
            self._run_cmd(
                self._ssh_base() + ["pkill", "-f", "llama-worker", "||", "true"],
                "pkill",
            )

            # Step 5: SCP file to remote
            self.log_line.emit(f"[4/6] Uploading to {self._remote_path}...")
            scp_cmd = ["scp"] + self._SSH_OPTS
            if self._key_file:
                scp_cmd += ["-i", self._key_file]
            scp_cmd += [tmp.name, f"{self._username}@{self._host}:{self._remote_path}"]
            result = self._run_cmd(scp_cmd, "scp")
            os.unlink(tmp.name)
            if not result or result.returncode != 0:
                self.finished_signal.emit(False, "SCP upload failed")
                return

            # Step 6: chmod +x (non-Windows)
            if remote_os != "Windows":
                self.log_line.emit("[5/6] Setting executable permission...")
                self._run_cmd(
                    self._ssh_base() + ["chmod", "+x", self._remote_path],
                    "chmod",
                )
            else:
                self.log_line.emit("[5/6] Skipped chmod (Windows)")

            # Step 7: Start worker
            self.log_line.emit("[6/6] Starting worker...")
            if remote_os == "Windows":
                start_cmd = self._ssh_base() + [
                    f"start /B python {self._remote_path}",
                ]
            else:
                start_cmd = self._ssh_base() + [
                    f"nohup python3 {self._remote_path} > /dev/null 2>&1 &",
                ]
            self._run_cmd(start_cmd, "start worker")

            self.finished_signal.emit(True, f"Worker deployed to {self._host}")

        except Exception as e:
            self.finished_signal.emit(False, str(e))


# ── Deploy SSH Dialog ─────────────────────────────────────────────────────────

class DeploySSHDialog(QDialog):
    """Dialog to deploy a worker script to a remote machine via SSH."""

    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Deploy Worker via SSH")
        self.setMinimumWidth(520)
        self.setMinimumHeight(400)
        self._config = config
        self._deploy_thread = None

        layout = QVBoxLayout(self)

        form = QFormLayout()

        # Worker selector
        self.worker_combo = QComboBox()
        for w in config.get("workers", []):
            self.worker_combo.addItem(
                f"{w.get('name', w['ip'])}  ({w['ip']})", w,
            )
        self.worker_combo.currentIndexChanged.connect(self._on_worker_changed)
        form.addRow("Worker:", self.worker_combo)

        # RPC Port
        self.rpc_port_spin = QSpinBox()
        self.rpc_port_spin.setRange(1, 65535)
        form.addRow("RPC Port:", self.rpc_port_spin)

        # Agent Port
        self.agent_port_spin = QSpinBox()
        self.agent_port_spin.setRange(1, 65535)
        self.agent_port_spin.setValue(config.get("agent_port", 50053))
        form.addRow("Agent Port:", self.agent_port_spin)

        # SSH Username
        self.username_edit = QLineEdit(os.environ.get("USER", ""))
        form.addRow("SSH Username:", self.username_edit)

        # SSH Key File
        key_row = QHBoxLayout()
        default_key = os.path.expanduser("~/.ssh/id_rsa")
        if not os.path.isfile(default_key):
            ed25519 = os.path.expanduser("~/.ssh/id_ed25519")
            if os.path.isfile(ed25519):
                default_key = ed25519
        self.key_edit = QLineEdit(default_key)
        key_browse = QPushButton("Browse...")
        key_browse.setFixedWidth(80)
        key_browse.clicked.connect(self._browse_key)
        key_row.addWidget(self.key_edit)
        key_row.addWidget(key_browse)
        form.addRow("SSH Key File:", key_row)

        # Remote Path
        self.remote_path_edit = QLineEdit("~/llama-worker.py")
        form.addRow("Remote Path:", self.remote_path_edit)

        layout.addLayout(form)

        # Buttons
        btn_row = QHBoxLayout()
        self.test_btn = QPushButton("Test Connection")
        self.test_btn.clicked.connect(self._on_test)
        self.deploy_btn = QPushButton("Deploy")
        self.deploy_btn.clicked.connect(self._on_deploy)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(self.test_btn)
        btn_row.addWidget(self.deploy_btn)
        btn_row.addWidget(self.cancel_btn)
        layout.addLayout(btn_row)

        # Log area
        self.log_area = QTextEdit()
        self.log_area.setReadOnly(True)
        self.log_area.setFont(QFont(MONO_FONT, 9))
        self.log_area.setStyleSheet(
            "QTextEdit { background-color: #1e1e1e; color: #dcdcdc; }"
        )
        layout.addWidget(self.log_area)

        # Initialize from first worker
        self._on_worker_changed(0)

    def _on_worker_changed(self, index):
        data = self.worker_combo.currentData()
        if data:
            self.rpc_port_spin.setValue(data.get("port", 50052))

    def _browse_key(self):
        f, _ = QFileDialog.getOpenFileName(
            self, "Select SSH Key",
            os.path.expanduser("~/.ssh/"),
        )
        if f:
            self.key_edit.setText(f)

    def _get_host(self):
        data = self.worker_combo.currentData()
        return data["ip"] if data else ""

    def _on_test(self):
        host = self._get_host()
        username = self.username_edit.text().strip()
        key_file = self.key_edit.text().strip()
        if not host or not username:
            self.log_area.append("ERROR: Worker and username are required.")
            return

        self.log_area.append(f"Testing connection to {username}@{host}...")
        cmd = ["ssh",
               "-o", "BatchMode=yes",
               "-o", "ConnectTimeout=10",
               "-o", "StrictHostKeyChecking=accept-new"]
        if key_file:
            cmd += ["-i", key_file]
        cmd += [f"{username}@{host}", "echo", "ok"]

        try:
            result = _run(cmd, capture_output=True, text=True, timeout=15)
            if result.returncode == 0 and "ok" in result.stdout:
                self.log_area.append("  Connection successful!")
            else:
                self.log_area.append(f"  Connection failed (code {result.returncode})")
                if result.stderr.strip():
                    self.log_area.append(f"  {result.stderr.strip()}")
        except subprocess.TimeoutExpired:
            self.log_area.append("  Connection timed out.")
        except FileNotFoundError:
            self.log_area.append("  ERROR: ssh command not found.")

    def _on_deploy(self):
        host = self._get_host()
        username = self.username_edit.text().strip()
        key_file = self.key_edit.text().strip()
        remote_path = self.remote_path_edit.text().strip()
        if not host or not username or not remote_path:
            self.log_area.append("ERROR: Worker, username, and remote path are required.")
            return

        template_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "workers", "llama-worker.py"
        )
        if not os.path.isfile(template_path):
            self.log_area.append(f"ERROR: Template not found at {template_path}")
            return

        self.log_area.clear()
        self.log_area.append(f"Deploying to {username}@{host}:{remote_path}")
        self.log_area.append("")

        # Disable buttons during deploy
        self.test_btn.setEnabled(False)
        self.deploy_btn.setEnabled(False)

        self._deploy_thread = SSHDeployThread(
            host=host,
            username=username,
            key_file=key_file,
            rpc_port=self.rpc_port_spin.value(),
            agent_port=self.agent_port_spin.value(),
            remote_path=remote_path,
            template_path=template_path,
            parent=self,
        )
        self._deploy_thread.log_line.connect(self._on_log_line)
        self._deploy_thread.finished_signal.connect(self._on_deploy_finished)
        self._deploy_thread.start()

    def _on_log_line(self, text):
        self.log_area.append(text)
        sb = self.log_area.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _on_deploy_finished(self, success, message):
        self.test_btn.setEnabled(True)
        self.deploy_btn.setEnabled(True)
        self.log_area.append("")
        if success:
            self.log_area.append(f"SUCCESS: {message}")
        else:
            self.log_area.append(f"FAILED: {message}")


# ── Theme ────────────────────────────────────────────────────────────────────

def _apply_theme(app, theme_name):
    """Apply dark or light Fusion theme to the application."""
    app.setStyle("Fusion")
    if theme_name == "dark":
        p = QPalette()
        p.setColor(QPalette.Window, QColor(53, 53, 53))
        p.setColor(QPalette.WindowText, Qt.white)
        p.setColor(QPalette.Base, QColor(35, 35, 35))
        p.setColor(QPalette.AlternateBase, QColor(53, 53, 53))
        p.setColor(QPalette.ToolTipBase, QColor(25, 25, 25))
        p.setColor(QPalette.ToolTipText, Qt.white)
        p.setColor(QPalette.Text, Qt.white)
        p.setColor(QPalette.Button, QColor(53, 53, 53))
        p.setColor(QPalette.ButtonText, Qt.white)
        p.setColor(QPalette.BrightText, Qt.red)
        p.setColor(QPalette.Link, QColor(42, 130, 218))
        p.setColor(QPalette.Highlight, QColor(42, 130, 218))
        p.setColor(QPalette.HighlightedText, QColor(35, 35, 35))
        p.setColor(QPalette.Disabled, QPalette.Text, QColor(127, 127, 127))
        p.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(127, 127, 127))
        app.setPalette(p)
    else:
        app.setPalette(app.style().standardPalette())


# ── Help Window (non-blocking) ────────────────────────────────────────────────

class HelpWindow(QDialog):
    """Non-modal scrollable README viewer."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("LlamaHerder Help")
        self.setMinimumSize(620, 500)
        self.resize(680, 600)
        self.setModal(False)

        layout = QVBoxLayout(self)

        self.text_view = QTextEdit()
        self.text_view.setReadOnly(True)
        self.text_view.setFont(QFont(MONO_FONT, 10))

        # Load README.md from the same directory as the script
        readme_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "README.md")
        try:
            with open(readme_path, "r", encoding="utf-8") as f:
                content = f.read()
            self.text_view.setMarkdown(content)
        except OSError:
            self.text_view.setPlainText("README.md not found.")

        layout.addWidget(self.text_view)

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.close)
        layout.addWidget(close_btn)


# ── Chat ─────────────────────────────────────────────────────────────────────

# Saved chats: one JSON file each, readable by the user only. The full text always stays in the file; "summarized" says
# how many of the first messages the model now gets as "summary" instead.
CHATS_DIR = os.path.join(CONFIG_DIR, "chats")


def new_chat_data(system=""):
    now = time.time()
    return {"id": time.strftime("%Y%m%d-%H%M%S-") + os.urandom(3).hex(), "title": "", "created": now, "updated": now,
            "system": system, "prompt": "", "sampler": "", "notes": "", "summary": "", "summarized": 0, "messages": []}


# ── Images in chats ──
# A message lists its images by file name; the files are in a folder named after the chat.

IMAGE_MAX_SIDE = 1600       # larger ones are scaled down: enough to read a screenshot, about 1,500 tokens


def image_folder(chat):
    return os.path.join(CHATS_DIR, chat["id"])


def store_image(image, folder):
    """Write a QImage and return its file name. PNG, or JPEG when that would be large (photos)."""
    os.makedirs(folder, mode=0o700, exist_ok=True)
    for kind, quality in (("PNG", -1), ("JPEG", 90)):
        buffer = QBuffer()
        buffer.open(QBuffer.WriteOnly)
        if kind == "JPEG" and image.hasAlphaChannel():
            break
        image.save(buffer, kind, quality)
        data = bytes(buffer.data())
        if len(data) < 1_500_000:
            break
    name = hashlib.sha256(data).hexdigest()[:16] + (".png" if data[:4] == b"\x89PNG" else ".jpg")
    with open(os.path.join(folder, name), "wb") as f:
        f.write(data)
    return name


def image_tokens(path):
    """Roughly what an image takes of the context: one token per 28 x 28 pixels, what common vision models use at most."""
    size = QImageReader(path).size()
    return size.width() * size.height() // 784 + 16 if size.isValid() else 0


def load_chats():
    """Every readable saved chat, the one used last first. "_mtime" is the file's state, not part of the chat."""
    chats = []
    try:
        names = os.listdir(CHATS_DIR)
    except OSError:
        return chats
    for name in names:
        if not name.endswith(".json"):
            continue
        path = os.path.join(CHATS_DIR, name)
        try:
            mtime = os.stat(path).st_mtime_ns
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            chat = dict(new_chat_data(), **data)
            chat["id"] = name[:-5]
            chat["messages"] = [dict({"role": m["role"], "content": m["content"]},
                                     **({"images": [os.path.basename(i) for i in m["images"]]} if m.get("images") else {}))
                                for m in chat["messages"]]
            chat["summarized"] = max(0, min(int(chat["summarized"]), len(chat["messages"])))
            chat["_mtime"] = mtime
            chats.append(chat)
        except (OSError, ValueError, KeyError, TypeError):
            print(f"Warning: skipped unreadable chat {path}", file=sys.stderr)
    return sorted(chats, key=lambda c: c["updated"], reverse=True)


def save_chat(chat):
    """Write a chat. If another LlamaHerder window changed the file meanwhile, this one is saved as a copy instead.
    Raises OSError."""
    os.makedirs(CHATS_DIR, mode=0o700, exist_ok=True)
    path = os.path.join(CHATS_DIR, chat["id"] + ".json")
    if os.path.exists(path) and os.stat(path).st_mtime_ns != chat.get("_mtime"):
        images = image_folder(chat)
        chat["id"] = new_chat_data()["id"]
        if os.path.isdir(images):
            shutil.copytree(images, image_folder(chat))
        chat["title"] += " (copy)"
        path = os.path.join(CHATS_DIR, chat["id"] + ".json")
    fd, tmp = tempfile.mkstemp(dir=CHATS_DIR, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({k: v for k, v in chat.items() if not k.startswith("_")}, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
    except OSError:
        os.unlink(tmp)
        raise
    chat["_mtime"] = os.stat(path).st_mtime_ns


class ChatError(Exception):
    """A request the server refused; the text is for the user."""


class ChatThread(QThread):
    """Gets one reply from the llama-server, sampled with the given profile, or without one as the server was launched.

    A conversation that fills FULL of the context is condensed until its newest messages take KEEP of it: the model
    folds the older ones into the running summary. That happens after a reply, or before one when it is needed at once
    (e.g. the model was launched with a smaller context). Condensing much at a time is on purpose: the prompt cache
    is lost each time, so trimming a little per message would make every message slow."""

    FULL, KEEP = 0.75, 0.4

    token = pyqtSignal(str, bool)           # text, True while it is the model's reasoning
    replied = pyqtSignal(object)            # the reply is complete; llama-server's timings or None
    condensing = pyqtSignal()
    condensed = pyqtSignal(str, int)        # new summary, messages it now covers from the start of the chat
    done = pyqtSignal(str)                  # error, "" when fine

    def __init__(self, port, chat, profile=None, parent=None):
        super().__init__(parent)
        self._port, self._profile = port, profile
        self._system, self._notes, self._summary = chat["system"].strip(), chat["notes"].strip(), chat["summary"].strip()
        self._covered = chat["summarized"]
        self._live = list(chat["messages"][self._covered:])
        self._images = image_folder(chat)
        self._sees = False                  # whether the model takes images
        self._conn = None
        self._stopped = False
        self._counts = {}

    def stop(self):
        """End it from the GUI thread: closing the connection makes llama-server stop generating."""
        self._stopped = True
        sock = self._conn.sock if self._conn else None
        if sock:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def run(self):
        error = ""
        try:
            props = json.loads(self._open("GET", "/props").read())
            self._n_ctx = int(props["default_generation_settings"]["n_ctx"])
            self._sees = bool((props.get("modalities") or {}).get("vision"))
            if self._live[-1].get("images") and not self._sees:
                raise ChatError("The running model can't see images. Launch one that can, with its mmproj file next to "
                                "it in the model folder (see the README), or remove the image.")
            sampling = sampler_request(self._profile, self._n_ctx) if self._profile else {}
            self._condense()
            reply, timings = self._generate(self._head() + [self._sent(m) for m in self._live], self.token.emit, sampling)
            if not self._stopped:
                self.replied.emit(timings)
                if reply:
                    self._live.append({"role": "assistant", "content": reply})
                    self._condense()
        except ChatError as e:
            error = str(e)
        except ConnectionRefusedError:
            error = "No server is running. Launch a model first."
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError) as e:
            error = f"Connection to the server was lost ({e or type(e).__name__})."
        finally:
            if self._conn:
                self._conn.close()
        self.done.emit("" if self._stopped else error)

    # -- what the model is sent --

    def _head(self):
        parts = [self._system]
        if self._notes:
            parts.append("Facts to keep in mind:\n" + self._notes)
        if self._summary:
            parts.append("Summary of the conversation before the messages below:\n" + self._summary)
        text = "\n\n".join(p for p in parts if p)
        return [{"role": "system", "content": text}] if text else []

    def _tokens(self, text):
        if text not in self._counts:
            self._counts[text] = len(json.loads(self._open("POST", "/tokenize", {"content": text}).read())["tokens"])
        return self._counts[text]

    def _size(self, messages):
        images = sum(image_tokens(os.path.join(self._images, i)) for m in messages for i in m.get("images", ())) \
            if self._sees else 0
        return images + sum(self._tokens(m["content"]) + 8 for m in messages)   # 8: the template's own tokens, roughly

    def _sent(self, message):
        """A message as the server takes it, its images included when the model can see them."""
        images = message.get("images")
        if not images:
            return {"role": message["role"], "content": message["content"]}
        parts = []
        for name in images:
            try:
                with open(os.path.join(self._images, name), "rb") as f:
                    data = base64.b64encode(f.read()).decode() if self._sees else None
            except OSError:
                data = None
            parts.append({"type": "image_url", "image_url": {
                "url": f"data:image/{'png' if name.endswith('.png') else 'jpeg'};base64,{data}"}} if data
                else {"type": "text", "text": "[an image that is not available now]\n"})
        if message["content"]:
            parts.append({"type": "text", "text": message["content"]})
        return {"role": message["role"], "content": parts}

    def _condense(self):
        if self._size(self._head() + self._live) <= self._n_ctx * self.FULL:
            return
        self.condensing.emit()
        while len(self._live) > 2 and not self._stopped:
            room = self._n_ctx * self.KEEP - self._size(self._head())
            if self._size(self._live) <= room:
                break
            # whole exchanges, oldest first, as many as fit one summarizing request; the newest message always stays
            old, used = 0, 0
            while old + 2 < len(self._live) and self._size(self._live[old:]) > room:
                pair = self._size(self._live[old:old + 2])
                if old and used + pair > self._n_ctx * 0.5:
                    break
                old, used = old + 2, used + pair
            if not old:
                break
            self._summary = self._summarize(self._live[:old])
            if self._stopped:
                return
            self._live = self._live[old:]
            self._covered += old
            self.condensed.emit(self._summary, self._covered)

    def _summarize(self, messages):
        limit = min(1000, self._n_ctx // 10)
        budget = int(self._n_ctx * 0.6)
        lines = []
        for m in messages:
            text, size = m["content"], self._tokens(m["content"])
            if size > budget // len(messages) and size > self._n_ctx // 8:     # one huge message: keep its start and end
                half = int(len(text) * (budget / len(messages)) / size / 2)
                text = text[:half] + "\n[...]\n" + text[-half:]
            if m.get("images"):             # the summary keeps what was said about them
                text = f"[showed {len(m['images'])} image(s)] {text}"
            lines.append(("USER: " if m["role"] == "user" else "ASSISTANT: ") + text)
        ask = ("Below is the older part of a conversation or story between USER and ASSISTANT. Write a summary that "
               "replaces it, so the conversation can go on without it.\n"
               "Keep: names and who they are, relationships, places, decisions, promises, open threads, the user's stated "
               "wishes, and how things stand at the end. Keep the order of events. State only what is in the text. "
               f"Plain prose, at most {int(limit * 0.6)} words, no introduction and no comments.\n\n")
        if self._summary:
            ask += f"SUMMARY OF WHAT CAME BEFORE (merge it into the new summary):\n{self._summary}\n\n"
        ask += "CONVERSATION:\n" + "\n\n".join(lines) + "\n\nWrite the summary now."
        text, _timings = self._generate([{"role": "user", "content": ask}], None, {
            "max_tokens": limit * 2, "temperature": 0.3, "repeat_penalty": 1.0, "dry_multiplier": 0.0,
            "xtc_probability": 0.0,
            "chat_template_kwargs": {"enable_thinking": False}})
        if not text.strip() and not self._stopped:
            raise ChatError("The older messages could not be summarized, so nothing was changed. Try again, or launch "
                            "with a larger context.")
        return text.strip()

    # -- talking to the server --

    def _open(self, method, path, body=None):
        """The response to a request; ChatError when the server refuses it."""
        if self._conn:
            self._conn.close()
        self._conn = http.client.HTTPConnection("127.0.0.1", self._port, timeout=600)
        self._conn.connect()                # 600 s: a long prompt can take minutes before the first token
        if self._stopped:
            raise ChatError("")
        self._conn.request(method, path, None if body is None else json.dumps(body), {"Content-Type": "application/json"})
        resp = self._conn.getresponse()
        if resp.status == 200:
            return resp
        text = resp.read().decode("utf-8", errors="replace")
        if resp.status == 503:
            raise ChatError("The model is still loading. Try again in a moment.")
        try:
            err = json.loads(text)["error"]
            if err.get("type") == "exceed_context_size_error":
                raise ChatError("This is too long for the model's context, even with the older messages summarized. "
                                "Shorten it, or launch with a larger context.")
            text = err.get("message", text)
        except (ValueError, KeyError, TypeError, AttributeError):
            pass
        raise ChatError(text[:300] or f"Server error {resp.status}")

    def _generate(self, messages, on_token, options=None):
        """(text, timings) of a streamed completion; on_token(text, is_reasoning) as it arrives."""
        resp = self._open("POST", "/v1/chat/completions", dict({"messages": messages, "stream": True}, **(options or {})))
        reply, timings = [], None
        for raw in resp:
            if self._stopped:
                break
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                return "".join(reply), timings
            event = json.loads(data)
            if "error" in event:
                err = event["error"]
                raise ChatError((err.get("message") if isinstance(err, dict) else str(err)) or "Server error")
            timings = event.get("timings") or timings
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                if delta.get("reasoning_content") and on_token:
                    on_token(delta["reasoning_content"], True)
                if delta.get("content"):
                    reply.append(delta["content"])
                    if on_token:
                        on_token(delta["content"], False)
        if self._stopped:
            return "".join(reply), timings
        raise ChatError("The server stopped before the reply was finished.")


class ChatInput(QPlainTextEdit):
    """Message box: Enter sends, Shift+Enter starts a new line. Images can be dropped or pasted into it."""

    submitted = pyqtSignal()
    images = pyqtSignal(list)               # QImages, or paths of files

    @staticmethod
    def _image_files(mime):
        known = {bytes(f).decode() for f in QImageReader.supportedImageFormats()}
        paths = [u.toLocalFile() for u in mime.urls() if u.isLocalFile()]
        return [p for p in paths if os.path.splitext(p)[1][1:].lower() in known]

    def canInsertFromMimeData(self, mime):
        return mime.hasImage() or bool(self._image_files(mime)) or super().canInsertFromMimeData(mime)

    def insertFromMimeData(self, mime):
        """Called for both paste and drop."""
        files = self._image_files(mime)
        if files:
            self.images.emit(files)
        elif mime.hasImage() and not mime.text().strip():   # with text it is e.g. a table cell copied as both
            self.images.emit([QImage(mime.imageData())])
        else:
            super().insertFromMimeData(mime)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and not event.modifiers() & Qt.ShiftModifier:
            self.submitted.emit()
        else:
            super().keyPressEvent(event)


class PromptsDialog(QDialog):
    """Add, edit, copy and delete the saved system prompts of one model family and those for every model.

    Works on a copy: read .prompts after it was accepted. A prompt is {"name", "text", "family", "sampler"}; family ""
    = every model, sampler = its sampler profile, "" = give it a new one of its own (see tie_prompts)."""

    def __init__(self, prompts, family, current=None, profiles=(), parent=None):
        super().__init__(parent)
        self.setWindowTitle("System Prompts")
        self.resize(760, 480)
        self._family = family
        self.prompts = [dict(p) for p in prompts]
        self.selected = None                # the prompt that was selected on Save

        layout = QVBoxLayout(self)
        body = QHBoxLayout()
        left = QVBoxLayout()
        self.list = QListWidget()
        self.list.currentRowChanged.connect(self._show)
        left.addWidget(self.list, 1)
        buttons = QHBoxLayout()
        for text, slot in (("New", self._new), ("Copy", self._copy), ("Delete", self._delete)):
            button = QPushButton(text)
            button.setAutoDefault(False)
            button.clicked.connect(slot)
            buttons.addWidget(button)
            if text != "New":
                button.setObjectName("needs_prompt")
        left.addLayout(buttons)
        body.addLayout(left, 1)

        self.editor = QWidget()
        form = QVBoxLayout(self.editor)
        form.setContentsMargins(0, 0, 0, 0)
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Name")
        self.name_edit.textEdited.connect(self._edited)
        form.addWidget(self.name_edit)
        self.text_edit = QPlainTextEdit()
        self.text_edit.setPlaceholderText("What the model is told, e.g. who it is and how it should answer")
        self.text_edit.textChanged.connect(self._edited)
        form.addWidget(self.text_edit, 1)
        self.all_check = QCheckBox("Use with every model")
        self.all_check.setToolTip(f"Off: only with {family or 'this model'}, in any version or quantization")
        self.all_check.clicked.connect(self._edited)
        form.addWidget(self.all_check)
        sampler_row = QHBoxLayout()
        sampler_row.addWidget(QLabel("Sampler profile:"))
        self.sampler_combo = QComboBox()
        self.sampler_combo.addItem("Its own, starting from Default", "")
        for name in profiles:
            self.sampler_combo.addItem(name, name)
        self.sampler_combo.activated.connect(self._edited)
        sampler_row.addWidget(self.sampler_combo, 1)
        form.addLayout(sampler_row)
        body.addWidget(self.editor, 2)
        layout.addLayout(body, 1)

        box = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        box.accepted.connect(self._save)
        box.rejected.connect(self.reject)
        layout.addWidget(box)
        self._fill(next((p for p in self._visible() if p == current), None))

    def _visible(self):
        return [p for p in self.prompts if p["family"] in ("", self._family)]

    def _current(self):
        row = self.list.currentRow()
        return self._visible()[row] if row >= 0 else None

    def _fill(self, select=None):
        visible = self._visible()
        self.list.blockSignals(True)
        self.list.clear()
        self.list.addItems([p["name"] or "(no name)" for p in visible])
        self.list.setCurrentRow(next((i for i, p in enumerate(visible) if p is select), 0 if visible else -1))
        self.list.blockSignals(False)
        self._show()

    def _show(self, _row=None):
        prompt = self._current()
        self.editor.setEnabled(prompt is not None)
        for button in self.findChildren(QPushButton, "needs_prompt"):
            button.setEnabled(prompt is not None)
        prompt = prompt or {"name": "", "text": "", "family": "", "sampler": ""}
        self.text_edit.blockSignals(True)
        self.name_edit.setText(prompt["name"])
        self.text_edit.setPlainText(prompt["text"])
        self.all_check.setChecked(not prompt["family"])
        self.sampler_combo.setCurrentIndex(max(0, self.sampler_combo.findData(prompt.get("sampler", ""))))
        self.text_edit.blockSignals(False)

    def _edited(self, *_):
        prompt = self._current()
        if prompt:
            prompt.update(name=self.name_edit.text(), text=self.text_edit.toPlainText(),
                          family="" if self.all_check.isChecked() else self._family,
                          sampler=self.sampler_combo.currentData())
            self.list.currentItem().setText(prompt["name"] or "(no name)")

    def _add(self, prompt):
        self.prompts.append(prompt)
        self._fill(prompt)
        self.name_edit.setFocus()
        self.name_edit.selectAll()

    def _new(self):
        self._add({"name": "New prompt", "text": "", "family": self._family, "sampler": ""})

    def _copy(self):
        prompt = self._current()
        self._add(dict(prompt, name=prompt["name"] + " (copy)", sampler=""))

    def _delete(self):
        prompt = self._current()
        if QMessageBox.question(self, "Delete Prompt", f"Delete \"{prompt['name']}\"? Chats that use it keep its text.") == QMessageBox.Yes:
            self.prompts = [p for p in self.prompts if p is not prompt]
            self._fill()

    def _save(self):
        for p in self.prompts:
            p["name"] = p["name"].strip() or " ".join(p["text"].split())[:30] or "New prompt"
        self.selected = self._current()
        self.accept()


class ChatPanel(QWidget):
    """Saved conversations with the model the local llama-server is running."""

    reply_started = pyqtSignal()
    edit_sampler = pyqtSignal(str)          # name of the profile to edit

    def __init__(self, get_port, recall, remember, header, parent=None):
        """recall(key) / remember(key, value) read and write the config."""
        super().__init__(parent)
        self._get_port, self._recall, self._remember = get_port, recall, remember
        self._reply = ""
        self._thinking = False
        self._thread = None
        self._chats = load_chats()
        self._family = ""                   # of the loaded (else the selected) model, see set_model

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.split = QSplitter(Qt.Vertical)     # drag the bar above the message box to make it taller
        self.split.setChildrenCollapsible(False)
        self.split.setHandleWidth(8)
        outer.addWidget(self.split)

        upper = QWidget()
        layout = QVBoxLayout(upper)
        layout.setSpacing(4)
        layout.setContentsMargins(9, 9, 9, 0)
        top = QHBoxLayout()
        top.addWidget(header)
        self.picker = QComboBox()
        self.picker.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.picker.activated.connect(lambda i: self.open_chat(self._chats[i]))
        top.addWidget(self.picker, 1)
        self.new_btn = QPushButton("New Chat")
        self.new_btn.clicked.connect(self.new_chat)
        self.rename_btn = QPushButton("Rename")
        self.rename_btn.clicked.connect(self._rename)
        self.delete_btn = QPushButton("Delete")
        self.delete_btn.clicked.connect(self._delete)
        self.memory_btn = QPushButton("Memory")
        self.memory_btn.setCheckable(True)
        for button in (self.new_btn, self.rename_btn, self.delete_btn, self.memory_btn):
            top.addWidget(button)
        layout.addLayout(top)

        prompt_row = QHBoxLayout()
        prompt_row.addWidget(QLabel("System prompt:"))
        self.prompt_combo = QComboBox()
        self.prompt_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.prompt_combo.activated.connect(self._pick_prompt)
        prompt_row.addWidget(self.prompt_combo, 1)
        self.prompt_btn = QPushButton("Edit Prompts...")
        self.prompt_btn.clicked.connect(self._edit_prompts)
        prompt_row.addWidget(self.prompt_btn)
        self.sampler_btn = QPushButton("Edit Sampler...")
        self.sampler_btn.clicked.connect(lambda: self.edit_sampler.emit(self.chat["sampler"]))
        prompt_row.addWidget(self.sampler_btn)
        layout.addLayout(prompt_row)

        self.memory = QWidget()
        form = QFormLayout(self.memory)
        form.setContentsMargins(0, 0, 0, 0)
        self.system_edit, self.notes_edit, self.summary_edit = QPlainTextEdit(), QPlainTextEdit(), QPlainTextEdit()
        for label, edit, height, hint in (
                ("System prompt:", self.system_edit, 60, "Used by this chat only. Pick or save prompts above"),
                ("Notes:", self.notes_edit, 80, "Facts the model is always reminded of: names, setting, rules"),
                ("Summary:", self.summary_edit, 120, "Written by the model when the chat outgrows its context. You can correct it")):
            edit.setFixedHeight(height)
            edit.setTabChangesFocus(True)
            edit.setPlaceholderText(hint)
            edit.textChanged.connect(self._memory_edited)
            form.addRow(label, edit)
        self.memory.setVisible(False)
        self.memory_btn.toggled.connect(self.memory.setVisible)
        layout.addWidget(self.memory)

        self.view = QTextEdit()
        self.view.setReadOnly(True)
        self.view.setFont(QFont("sans-serif", 11))
        self.view.setPlaceholderText("Launch a model, then type below to talk to it.")
        layout.addWidget(self.view, 1)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        lower = QWidget()
        lower_layout = QVBoxLayout(lower)
        lower_layout.setContentsMargins(9, 0, 9, 9)
        self._attached = []                 # QImages to go with the next message
        self.thumbs = QWidget()
        self.thumb_row = QHBoxLayout(self.thumbs)
        self.thumb_row.setContentsMargins(0, 0, 0, 0)
        self.thumb_row.setAlignment(Qt.AlignLeft)
        self.thumbs.setVisible(False)
        lower_layout.addWidget(self.thumbs)
        row = QHBoxLayout()
        lower_layout.addLayout(row, 1)
        self.input = ChatInput()
        self.input.setFont(QFont("sans-serif", 11))
        self.input.setMinimumHeight(56)
        self.input.setPlaceholderText("Message (Enter sends, Shift+Enter for a new line). Drop or paste images here")
        self.input.images.connect(self.attach)
        self.input.submitted.connect(self.send)
        row.addWidget(self.input, 1)
        self.image_btn = QPushButton("Image...")
        self.image_btn.setFixedSize(72, 56)
        self.image_btn.clicked.connect(self._pick_images)
        row.addWidget(self.image_btn, 0, Qt.AlignBottom)
        self.send_btn = QPushButton("Send")
        self.send_btn.setFixedSize(72, 56)
        self.send_btn.clicked.connect(self._send_or_stop)
        row.addWidget(self.send_btn, 0, Qt.AlignBottom)

        self.split.addWidget(upper)
        self.split.addWidget(lower)
        self.split.setStretchFactor(0, 1)       # resizing the window resizes the conversation, not the message box
        self.split.setStretchFactor(1, 0)
        self.split.setSizes([700, 90])

        self._save_timer = QTimer(self)         # memory edits are saved once typing pauses
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(800)
        self._save_timer.timeout.connect(self._save)
        self.chat = None
        last = self._recall("last_chat")
        chat = next((c for c in self._chats if c["id"] == last), None)
        if chat:
            self.open_chat(chat)
        else:
            self.new_chat()

    # -- chats --

    def _flush(self):
        if self._save_timer.isActive():
            self._save_timer.stop()
            self._save()

    def _save(self):
        """Save the open chat. A chat nobody has written in yet is not kept."""
        if not (self.chat["messages"] or self.chat["notes"].strip()):
            return
        try:
            save_chat(self.chat)
        except OSError as e:
            self._say(f"This chat could not be saved: {e}", error=True)
        self._remember("last_chat", self.chat["id"])
        self._fill_picker()

    def _fill_picker(self):
        self.picker.clear()
        for chat in self._chats:
            self.picker.addItem(chat["title"] or "New chat")
        self.picker.setCurrentIndex(next(i for i, c in enumerate(self._chats) if c is self.chat))

    def open_chat(self, chat):
        if self._thread or chat is self.chat:
            return
        if self.chat:
            self._flush()
            if not self.chat["messages"] and not self.chat["notes"].strip():
                self._chats = [c for c in self._chats if c is not self.chat]
        self.chat = chat
        self._show_memory()
        self.view.clear()
        for i, m in enumerate(chat["messages"]):
            if i and i == chat["summarized"]:
                self._write("\n\n\u2014 the messages above reach the model as the summary (see Memory) \u2014", "#888")
            self._heading(*(("You", "#3498db") if m["role"] == "user" else ("Model", "#2ecc71")))
            self._write_message(m)
        if chat["messages"] and chat["messages"][-1]["role"] == "user":     # closed before the reply came
            self._take_back()
        self._say("")
        self._remember("last_chat", chat["id"])
        self._fill_picker()
        QTimer.singleShot(0, lambda: self.view.verticalScrollBar().setValue(self.view.verticalScrollBar().maximum()))

    def new_chat(self):
        if self._thread:
            return
        chat = new_chat_data(self._default_prompt())
        self._chats.insert(0, chat)
        self.open_chat(chat)
        self.input.setFocus()

    def _rename(self):
        title, ok = QInputDialog.getText(self, "Rename Chat", "Name:", text=self.chat["title"])
        if ok and title.strip():
            self.chat["title"] = title.strip()
            self._save()
            self._fill_picker()

    def _delete(self):
        name = self.chat["title"] or "New chat"
        if QMessageBox.question(self, "Delete Chat", f"Delete \"{name}\" for good?") != QMessageBox.Yes:
            return
        self._save_timer.stop()
        try:
            shutil.rmtree(image_folder(self.chat), ignore_errors=True)
            os.unlink(os.path.join(CHATS_DIR, self.chat["id"] + ".json"))
        except FileNotFoundError:
            pass
        except OSError as e:
            self._say(f"This chat could not be deleted: {e}", error=True)
            return
        self._chats = [c for c in self._chats if c is not self.chat]
        self.chat = None
        if self._chats:
            self.open_chat(self._chats[0])
        else:
            self.new_chat()

    # -- system prompts: a chat has its own copy of the text; the saved ones are in the config --

    def _prompts(self):
        return self._recall("system_prompts") or []

    def _default_prompt(self):
        """Text a new chat starts with: the prompt used last with this model family."""
        return (self._recall("last_system_prompt") or {}).get(self._family, "")

    def set_model(self, name):
        """The model being talked to: decides which saved prompts are offered."""
        family = model_family(name) if name else ""
        if family == self._family or self._thread:
            return
        before = self._default_prompt()
        self._family = family
        if not self.chat["messages"] and self.chat["system"] == before:     # an untouched new chat follows the model
            self.system_edit.setPlainText(self._default_prompt())
        self._fill_prompts()

    def _fill_prompts(self):
        """List the prompts and find the chat's own among them by its text (by name too when two have the same text)."""
        self.prompt_combo.clear()
        self.prompt_combo.addItem("None", {"name": "", "text": "", "sampler": ""})
        for p in self._prompts():
            if p["family"] in ("", self._family):
                self.prompt_combo.addItem(p["name"], p)
        same = [i for i in range(self.prompt_combo.count()) if self.prompt_combo.itemData(i)["text"] == self.chat["system"]]
        if same:
            i = next((i for i in same if self.prompt_combo.itemData(i)["name"] == self.chat["prompt"]), same[0])
            prompt = self.prompt_combo.itemData(i)
            self.chat.update(prompt=prompt["name"], sampler=prompt.get("sampler", ""))
        else:                               # changed for this chat: it keeps the sampler profile it had
            self.prompt_combo.addItem("Custom (this chat only)", dict(self.chat, text=self.chat["system"], name=self.chat["prompt"]))
            i = self.prompt_combo.count() - 1
        self.prompt_combo.setCurrentIndex(i)
        sampler = self.chat["sampler"]
        self.sampler_btn.setEnabled(bool(self._profile()) and not self._thread)
        self.sampler_btn.setToolTip(f"Sampler profile of this prompt: {sampler}" if self._profile()
                                    else "Without a saved prompt the chat uses the settings the model was launched with")

    def _profile(self):
        """The sampler profile that goes with the chat's prompt; None = what the server was launched with."""
        return (self._recall("sampler_profiles") or {}).get(self.chat["sampler"]) if self.chat["sampler"] else None

    def _use_prompt(self, prompt):
        self._remember("last_system_prompt", dict(self._recall("last_system_prompt") or {}, **{self._family: prompt["text"]}))
        self.chat.update(prompt=prompt["name"], sampler=prompt.get("sampler", ""))
        if prompt["text"] != self.chat["system"]:
            self.system_edit.setPlainText(prompt["text"])   # saves the chat through _memory_edited
        else:
            self._save_timer.start()

    def _pick_prompt(self, _index):
        self._use_prompt(self.prompt_combo.currentData())
        self._fill_prompts()

    def _edit_prompts(self):
        dialog = PromptsDialog(self._prompts(), self._family, self.prompt_combo.currentData(),
                               list(self._recall("sampler_profiles") or {}), self)
        if dialog.exec_() != QDialog.Accepted:
            return
        config = {"system_prompts": dialog.prompts, "sampler_profiles": dict(self._recall("sampler_profiles") or {})}
        tie_prompts(config)
        # A deleted prompt takes its profile along if that was never changed and nothing else uses it.
        profiles = config["sampler_profiles"]
        in_use = {p["sampler"] for p in dialog.prompts} | set((self._recall("model_profile_map") or {}).values())
        in_use |= {"Default", self._recall("active_sampler_profile")}
        for name in {p.get("sampler") for p in self._prompts()} - in_use:
            if profiles.get(name) == profiles.get("Default"):
                profiles.pop(name, None)
        self._remember("sampler_profiles", profiles)
        self._remember("system_prompts", config["system_prompts"])
        if dialog.selected:                 # what was being edited is what this chat goes on with
            self._use_prompt(dialog.selected)
        self._fill_prompts()

    def refresh(self):
        """The config was changed elsewhere."""
        self._fill_prompts()

    def _show_memory(self):
        for edit, key in ((self.system_edit, "system"), (self.notes_edit, "notes"), (self.summary_edit, "summary")):
            edit.blockSignals(True)
            edit.setPlainText(self.chat[key])
            edit.blockSignals(False)
        self._fill_prompts()

    def _memory_edited(self):
        self.chat.update(system=self.system_edit.toPlainText(), notes=self.notes_edit.toPlainText(),
                         summary=self.summary_edit.toPlainText())
        self._fill_prompts()
        self._save_timer.start()

    # -- conversation --

    def input_area_height(self):
        """Height of the message box with the status line above it."""
        return self.split.sizes()[1] + self.split.handleWidth() + self.status.sizeHint().height() + 6

    def _say(self, text, error=False):
        self.status.setText(text)
        self.status.setStyleSheet("color: #e74c3c;" if error else "")

    def _write(self, text, color=None, bold=False):
        """Append text; follow it only when the view is already at the bottom, so scrolling back is not undone."""
        bar = self.view.verticalScrollBar()
        follow = bar.value() >= bar.maximum() - 4
        fmt = QTextCharFormat()
        fmt.setForeground(QColor(color) if color else self.view.palette().text())
        fmt.setFontWeight(QFont.Bold if bold else QFont.Normal)
        cursor = QTextCursor(self.view.document())
        cursor.movePosition(QTextCursor.End)
        cursor.insertText(text, fmt)
        if follow:
            bar.setValue(bar.maximum())

    def _heading(self, text, color):
        self._write(("" if self.view.document().isEmpty() else "\n\n") + text + "\n", color, True)

    def _busy(self, busy):
        self.send_btn.setText("Stop" if busy else "Send")
        for widget in (self.picker, self.prompt_combo, self.prompt_btn, self.sampler_btn, self.new_btn, self.rename_btn, self.delete_btn, self.memory):
            widget.setEnabled(not busy)

    def _send_or_stop(self):
        if self._thread:
            self._thread.stop()
        else:
            self.send()

    def _pick_images(self):
        kinds = " ".join("*." + bytes(f).decode() for f in QImageReader.supportedImageFormats())
        files, _ = QFileDialog.getOpenFileNames(self, "Add Images", "", f"Images ({kinds})")
        self.attach(files)

    def attach(self, images):
        """Add images (QImages or file paths) to the message being written."""
        failed = []
        for image in images:
            if isinstance(image, str):
                reader = QImageReader(image)
                reader.setAutoTransform(True)       # photos: turned the way they were taken
                path, image = image, reader.read()
                if image.isNull():
                    failed.append(os.path.basename(path))
            if not image.isNull():
                if max(image.width(), image.height()) > IMAGE_MAX_SIDE:
                    image = image.scaled(IMAGE_MAX_SIDE, IMAGE_MAX_SIDE, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                self._attached.append(image)
        self._show_attached()
        if failed:
            self._say("Not a readable image: " + ", ".join(failed), error=True)

    def _show_attached(self):
        while self.thumb_row.count():
            self.thumb_row.takeAt(0).widget().deleteLater()
        for image in self._attached:
            button = QPushButton()
            button.setIcon(QIcon(QPixmap.fromImage(image.scaled(72, 54, Qt.KeepAspectRatio, Qt.SmoothTransformation))))
            button.setIconSize(QSize(72, 54))
            button.setFixedSize(82, 62)
            button.setToolTip("Click to remove")
            button.clicked.connect(lambda _checked, i=image: self._detach(i))
            self.thumb_row.addWidget(button)
        self.thumbs.setVisible(bool(self._attached))

    def _detach(self, image):
        self._attached = [i for i in self._attached if i is not image]
        self._show_attached()

    def _write_message(self, message):
        """A message's images and text, below its heading."""
        for name in message.get("images", ()):
            image = QImage(os.path.join(image_folder(self.chat), name))
            if image.isNull():
                self._write("[image missing]\n", "#888")
                continue
            if image.width() > 360 or image.height() > 270:
                image = image.scaled(360, 270, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            cursor = QTextCursor(self.view.document())
            cursor.movePosition(QTextCursor.End)
            cursor.insertImage(image)
            self._write("\n")
        self._write(message["content"])

    def _take_back(self):
        """Put the last message, which got no reply, back into the message box."""
        message = self.chat["messages"].pop()
        if not self.input.toPlainText():
            self.input.setPlainText(message["content"])
        images = [QImage(os.path.join(image_folder(self.chat), name)) for name in message.get("images", ())]
        self._attached = [i for i in images if not i.isNull()] + self._attached
        self._show_attached()

    def send(self):
        text = self.input.toPlainText().strip()
        if not (text or self._attached) or self._thread:
            return
        message = {"role": "user", "content": text}
        try:
            if self._attached:
                message["images"] = [store_image(i, image_folder(self.chat)) for i in self._attached]
        except OSError as e:
            self._say(f"The image could not be saved: {e}", error=True)
            return
        self.input.clear()
        self._attached = []
        self._show_attached()
        self._save_timer.stop()
        self.chat["messages"].append(message)
        self.chat["title"] = self.chat["title"] or " ".join(text.split())[:48] or "Image"
        self.chat["updated"] = time.time()
        self._save()
        self._heading("You", "#3498db")
        self._write_message(message)
        self._heading("Model", "#2ecc71")
        self.view.verticalScrollBar().setValue(self.view.verticalScrollBar().maximum())
        self._reply, self._thinking = "", False
        self._say("Waiting for the model...")
        self._busy(True)
        self._thread = ChatThread(self._get_port(), self.chat, self._profile(), self)
        self._thread.token.connect(self._on_token)
        self._thread.replied.connect(self._on_replied)
        self._thread.condensing.connect(lambda: self._say("The chat is filling the context: summarizing the older messages..."))
        self._thread.condensed.connect(self._on_condensed)
        self._thread.done.connect(self._on_done)
        self._thread.start()

    def _on_token(self, text, thinking):
        if not self._reply and not self._thinking:
            self.reply_started.emit()
        if not thinking:
            if self._thinking:
                self._write("\n\n")
            self._reply += text
        self._thinking = thinking
        self._say("Thinking..." if thinking else "Replying...")
        self._write(text, "#888" if thinking else None)

    def _keep_reply(self):
        if self._reply:
            self.chat["messages"].append({"role": "assistant", "content": self._reply})
            self.chat["updated"] = time.time()
            self._reply = ""
            self._save()

    def _on_replied(self, timings):
        self._keep_reply()
        speed = (timings or {}).get("predicted_per_second")
        self._say(f"{timings.get('predicted_n', 0)} tokens, {speed:.1f} t/s" if speed else "")

    def _on_condensed(self, summary, covered):
        self.chat.update(summary=summary, summarized=covered)
        self._show_memory()
        self._save()
        self._say("Older messages are now summarized. The full text stays in the chat; see Memory for the summary.")

    def _on_done(self, error):
        self._thread.wait()
        self._thread.deleteLater()
        self._thread = None
        self._keep_reply()                  # stopped or broken off: what arrived is kept
        if self.chat["messages"][-1]["role"] == "user":     # nothing came back: hand the message back
            self._take_back()
            self._write("(no reply)", "#888")
            self._save()
        if error:
            self._say(error, error=True)
        elif self.status.text().endswith("..."):
            self._say("Stopped.")
        self._busy(False)

    def shutdown(self):
        if self._thread:
            self._thread.done.disconnect()
            self._thread.stop()
            self._thread.wait(3000)
            self._thread = None
            self._keep_reply()
        self._flush()


# ── Sliding panel ────────────────────────────────────────────────────────────

class SlidePanel(QWidget):
    """A page with a panel over it that slides up out of the way and back down. The bar above both stays put."""

    def __init__(self, page, panel, page_keeps, parent=None):
        """page_keeps(): px at the bottom of the page the panel leaves free, as far as its own minimum height allows."""
        super().__init__(parent)
        self._page_keeps = page_keeps
        self._panel = panel
        self._shown = 1.0                   # 0 = up, 1 = down
        self.is_open = True
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.bar = QPushButton()
        self.bar.setFixedHeight(28)
        self.bar.clicked.connect(lambda: self.set_open(not self.is_open))
        layout.addWidget(self.bar)
        layout.addWidget(page, 1)
        panel.setParent(self)
        panel.setAutoFillBackground(True)
        panel.setFrameShape(QFrame.StyledPanel)
        panel.installEventFilter(self)
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(180)
        self._anim.setEasingCurve(QEasingCurve.OutCubic)
        self._anim.valueChanged.connect(self._slide)
        self._label()

    def set_open(self, is_open):
        if is_open == self.is_open:
            return
        self.is_open = is_open
        self._label()
        self._anim.stop()
        self._anim.setStartValue(self._shown)
        self._anim.setEndValue(1.0 if is_open else 0.0)
        self._anim.start()

    def _label(self):
        self.bar.setText("\u25b2  Hide Controls and Server Output" if self.is_open
                         else "\u25bc  Show Controls and Server Output")

    def _slide(self, shown):
        self._shown = shown
        self._place()

    def _place(self, *_):
        top = self.bar.height()
        room = self.height() - top
        height = min(room, max(room - self._page_keeps(), self._panel.minimumSizeHint().height()))
        self._panel.setGeometry(0, top - round(height * (1 - self._shown)), self.width(), height)
        self._panel.setVisible(self._shown > 0)
        self._panel.raise_()
        self.bar.raise_()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._place()

    def eventFilter(self, obj, event):
        if event.type() == QEvent.LayoutRequest:    # e.g. the inference monitor appeared
            self._place()
        return super().eventFilter(obj, event)


# ── Main Window ──────────────────────────────────────────────────────────────

class LauncherWindow(QMainWindow):
    def __init__(self, config=None):
        super().__init__()
        self.server_proc = None
        self.server_monitor = None
        self.log_reader = None
        self._connected_workers = []
        self._agent_data = {}
        self._worker_generation = 0
        self._tray_exiting = False
        self._tray_notified = False
        # GPU sharing with the renderer: both cards while it is closed, the LLM card only while it runs
        self._launched_model = ""
        self._gpu_launched = None          # MODE_LLM / MODE_SHARED the running server was started with
        self._renderer_gone_since = None

        self._config = config if config is not None else _load_config()
        self._remotes = self._config.get("workers", [])
        self._llama_server_path, self._llama_server_found = _discover_llama_server(
            self._config.get("llama_server", "")
        )
        self._init_gpus()

        self._rebuild_workers()
        self._init_ui()
        self._setup_tray()
        QTimer.singleShot(1500, self._calibration_hint)
        self._start_pinger()
        self._start_agent_poller()

        if self._gpu_auto:
            self._gpu_timer = QTimer(self)
            self._gpu_timer.timeout.connect(self._gpu_watch)
            self._gpu_timer.start(3000)
            self._gpu_watch()

        if not self._llama_server_found:
            QTimer.singleShot(500, self._warn_no_server)

    def _warn_no_server(self):
        QMessageBox.warning(
            self, "llama-server Not Found",
            f"Could not find llama-server at:\n{self._llama_server_path}\n\n"
            "You can set the correct path in File > Options.",
        )

    def _rebuild_workers(self):
        """Rebuild self.workers from local + loaded remotes."""
        local_name = self._config.get("local_name", f"{socket.gethostname()} (local)")
        self.workers = [("local", 0, local_name)] + [
            (r["ip"], r["port"], r["name"]) for r in self._remotes
        ]

    # ── UI ────────────────────────────────────────────────────────────────

    def _init_ui(self):
        self.setWindowTitle("LlamaHerder Cluster Manager")
        self.setMinimumWidth(1100)
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1100, screen.width()), min(900, screen.height()))

        # ── Menu bar ──
        menu_bar = self.menuBar()
        file_menu = menu_bar.addMenu("File")

        options_action = QAction("Options", self)
        options_action.triggered.connect(self._open_options)
        file_menu.addAction(options_action)

        sampler_action = QAction("Sampler", self)
        sampler_action.triggered.connect(lambda: self._open_sampler())
        file_menu.addAction(sampler_action)

        calibrate_action = QAction("Calibrate GPU Split...", self)
        calibrate_action.triggered.connect(self._open_calibrate)
        file_menu.addAction(calibrate_action)

        file_menu.addSeparator()

        exit_action = QAction("Exit", self)
        exit_action.triggered.connect(self._tray_exit)
        file_menu.addAction(exit_action)

        # ── Workers menu ──
        workers_menu = menu_bar.addMenu("Workers")

        gen_worker_action = QAction("Generate Worker...", self)
        gen_worker_action.triggered.connect(self._open_generate_worker)
        workers_menu.addAction(gen_worker_action)

        deploy_ssh_action = QAction("Deploy via SSH...", self)
        deploy_ssh_action.triggered.connect(self._open_deploy_ssh)
        workers_menu.addAction(deploy_ssh_action)

        # ── Help button (direct action, no dropdown) ──
        help_action = QAction("Help", self)
        help_action.triggered.connect(self._open_help)
        menu_bar.addAction(help_action)

        central = QWidget()
        self.setCentralWidget(central)
        outer = QHBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)

        # The chat fills the window; the controls and the server output slide down over it
        self.chat = ChatPanel(lambda: self._config.get("server_port", 8080), lambda key: self._config.get(key),
                              self._remember_value, self._make_label("Chat"))
        panel = QFrame()
        panel_layout = QHBoxLayout(panel)
        panel_layout.setContentsMargins(0, 0, 0, 0)
        splitter = QSplitter(Qt.Horizontal)
        panel_layout.addWidget(splitter)
        self.slide = SlidePanel(self.chat, panel, self.chat.input_area_height)
        self.chat.split.splitterMoved.connect(self.slide._place)
        self.chat.edit_sampler.connect(self._open_sampler)
        self.chat.reply_started.connect(lambda: self.slide.set_open(False))     # it would cover the reply
        outer.addWidget(self.slide)

        # ── Left panel (controls) ──
        left_widget = QWidget()
        self.main_layout = QVBoxLayout(left_widget)
        self.main_layout.setSpacing(6)
        self.main_layout.setContentsMargins(6, 6, 6, 6)

        # ── Right panel (server log) ──
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setSpacing(4)
        right_layout.addWidget(self._make_label("Server Output"))

        # Log search bar
        search_row = QHBoxLayout()
        self.log_search_edit = QLineEdit()
        self.log_search_edit.setPlaceholderText("Search log...")
        self.log_search_edit.textChanged.connect(self._log_search_reset)
        self.log_search_edit.returnPressed.connect(self._log_search_next)
        search_prev_btn = QPushButton("Prev")
        search_prev_btn.setFixedWidth(50)
        search_prev_btn.clicked.connect(self._log_search_prev)
        search_next_btn = QPushButton("Next")
        search_next_btn.setFixedWidth(50)
        search_next_btn.clicked.connect(self._log_search_next)
        search_row.addWidget(self.log_search_edit)
        search_row.addWidget(search_prev_btn)
        search_row.addWidget(search_next_btn)
        right_layout.addLayout(search_row)

        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setFont(QFont(MONO_FONT, 9))
        self.log_view.setStyleSheet(
            "QTextEdit { background-color: #1e1e1e; color: #dcdcdc; }"
        )
        right_layout.addWidget(self.log_view)

        splitter.addWidget(left_widget)
        splitter.addWidget(right_widget)
        splitter.setSizes([550, 550])

        # Worker status table — 7 columns
        self.main_layout.addWidget(self._make_label("RPC Workers"))
        self.table = QTableWidget(len(self.workers), 7)
        self.table.setHorizontalHeaderLabels(
            ["Host", "Port", "Status", "Latency", "VRAM", "Battery", "Power"]
        )
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.Stretch)
        for col in range(1, 7):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.NoSelection)
        self.table.verticalHeader().setVisible(False)
        self._resize_worker_table()
        self._populate_worker_table()
        self.main_layout.addWidget(self.table)

        # Model + Context headers
        header_row = QHBoxLayout()
        header_row.addWidget(self._make_label("Model"), 1)
        ctx_header = self._make_label("Context")
        ctx_header.setFixedWidth(80)
        header_row.addWidget(ctx_header)
        kv_header = self._make_label("KV Cache")
        kv_header.setFixedWidth(80)
        header_row.addWidget(kv_header)
        think_header = self._make_label("Thinking")
        think_header.setFixedWidth(80)
        header_row.addWidget(think_header)
        spacer_label = QLabel("")
        spacer_label.setFixedWidth(80)
        header_row.addWidget(spacer_label)
        self.main_layout.addLayout(header_row)

        # Model dropdown, Context dropdown, Refresh — one line, matched to Launch height
        selector_row = QHBoxLayout()
        self.model_combo = QComboBox()
        self.model_combo.setFixedHeight(36)
        self.model_combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)
        self.model_combo.activated.connect(self._remember_model)
        selector_row.addWidget(self.model_combo, 1)
        self.ctx_combo = QComboBox()
        self.ctx_combo.setFixedHeight(36)
        self.ctx_combo.setFixedWidth(80)
        self.ctx_combo.currentIndexChanged.connect(self._update_overhead)
        # `activated` fires only on user picks, not programmatic changes — so we
        # keep a context the user chose but re-pick the best fit otherwise.
        self._ctx_user_chosen = False
        self.ctx_combo.activated.connect(self._on_ctx_user_pick)
        selector_row.addWidget(self.ctx_combo)
        self.kv_combo = QComboBox()
        self.kv_combo.setFixedHeight(36)
        self.kv_combo.setFixedWidth(80)
        self.kv_combo.setToolTip(
            "KV cache precision. F16 = full quality. Q8_0 ≈ half the KV memory "
            "(~2× context) with negligible quality loss. Q4_* save more but can hurt "
            "coherence. Any non-F16 type auto-enables Flash Attention."
        )
        for _kv_label, _kv_val in _KV_CACHE_TYPES:
            self.kv_combo.addItem(_kv_label, _kv_val)
        _kv_idx = self.kv_combo.findData(self._config.get("cache_type_k", "f16"))
        if _kv_idx >= 0:
            self.kv_combo.setCurrentIndex(_kv_idx)
        # Connect AFTER setting the initial index so construction doesn't fire a save.
        self.kv_combo.currentIndexChanged.connect(self._on_kv_type_changed)
        selector_row.addWidget(self.kv_combo)
        self.think_combo = QComboBox()
        self.think_combo.setFixedHeight(36)
        self.think_combo.setFixedWidth(80)
        self.think_combo.setToolTip(
            "Auto: a model that can think before it answers does so. Off: it answers straight away. "
            "Applies from the next launch, to every app that uses the chat endpoint."
        )
        self.think_combo.addItem("Auto", "auto")
        self.think_combo.addItem("Off", "off")
        self.think_combo.activated.connect(
            lambda _i: self._remember_settings(thinking=self.think_combo.currentData()))
        selector_row.addWidget(self.think_combo)
        refresh_btn = QPushButton("Refresh")
        refresh_btn.setFixedWidth(80)
        refresh_btn.setFixedHeight(36)
        refresh_btn.clicked.connect(self._scan_models)
        selector_row.addWidget(refresh_btn)
        self.main_layout.addLayout(selector_row)

        # Estimated Overhead line
        self.overhead_label = QLabel("")
        self.overhead_label.setFont(QFont("sans-serif", 11, QFont.Bold))
        self.main_layout.addWidget(self.overhead_label)

        # Recommendation (below overhead)
        self.cluster_rec_label = QLabel("")
        self.cluster_rec_label.setWordWrap(True)
        self.cluster_rec_label.setFont(QFont("sans-serif", 11, QFont.Bold))
        self.cluster_rec_label.setStyleSheet("color: #2ecc71;")
        self.main_layout.addWidget(self.cluster_rec_label)

        # Status row (label + browser button)
        status_row = QHBoxLayout()
        self.status_label = QLabel("")
        self.status_label.setAlignment(Qt.AlignCenter)
        status_row.addWidget(self.status_label, 1)
        self.browser_btn = QPushButton("Launch Browser")
        self.browser_btn.setFixedWidth(120)
        self.browser_btn.setFixedHeight(28)
        self.browser_btn.setVisible(False)
        self.browser_btn.clicked.connect(self._open_browser)
        status_row.addWidget(self.browser_btn)
        self.main_layout.addLayout(status_row)

        # Action buttons
        btn_row = QHBoxLayout()
        self.launch_btn = QPushButton("Launch")
        self.launch_btn.setFixedHeight(36)
        self.launch_btn.clicked.connect(self._on_launch_clicked)
        btn_row.addWidget(self.launch_btn)

        self.unload_btn = QPushButton("Unload")
        self.unload_btn.setFixedHeight(36)
        self.unload_btn.setToolTip("Kill all llama-server processes to free VRAM")
        self.unload_btn.clicked.connect(self._on_unload)
        btn_row.addWidget(self.unload_btn)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setFixedHeight(36)
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._on_stop)
        btn_row.addWidget(self.stop_btn)

        exit_btn = QPushButton("Exit")
        exit_btn.setFixedHeight(36)
        exit_btn.clicked.connect(self._tray_exit)
        btn_row.addWidget(exit_btn)
        self.main_layout.addLayout(btn_row)

        # ── Inference monitor panel (hidden until Launch) ────────────────
        self.monitor_frame = QFrame()
        self.monitor_frame.setFrameShape(QFrame.StyledPanel)
        self.monitor_frame.setVisible(False)
        mon = QVBoxLayout(self.monitor_frame)

        mon.addWidget(self._make_label("Inference Monitor"))

        self.server_status_label = QLabel("Waiting for server...")
        self.server_status_label.setAlignment(Qt.AlignCenter)
        mon.addWidget(self.server_status_label)

        self.slots_table = QTableWidget(0, 5)
        self.slots_table.setHorizontalHeaderLabels(
            ["Slot", "State", "Prompt", "Tokens", "Speed"]
        )
        shdr = self.slots_table.horizontalHeader()
        shdr.setSectionResizeMode(2, QHeaderView.Stretch)
        for col in (0, 1, 3, 4):
            shdr.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        self.slots_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.slots_table.setSelectionMode(QTableWidget.NoSelection)
        self.slots_table.verticalHeader().setVisible(False)
        mon.addWidget(self.slots_table)

        self.worker_load_label = QLabel("")
        self.worker_load_label.setWordWrap(True)
        mon.addWidget(self.worker_load_label)

        self.main_layout.addWidget(self.monitor_frame)
        self.main_layout.addStretch(1)

        self._scan_models()

    def _remember_value(self, key, value):
        if self._config.get(key) != value:
            self._config[key] = value
            _save_config(self._config)

    # ── Log search ────────────────────────────────────────────────────────

    def _log_search_reset(self):
        cursor = self.log_view.textCursor()
        cursor.movePosition(cursor.Start)
        self.log_view.setTextCursor(cursor)

    def _log_search_next(self):
        text = self.log_search_edit.text()
        if not text:
            return
        if not self.log_view.find(text):
            # Wrap around
            cursor = self.log_view.textCursor()
            cursor.movePosition(cursor.Start)
            self.log_view.setTextCursor(cursor)
            self.log_view.find(text)

    def _log_search_prev(self):
        text = self.log_search_edit.text()
        if not text:
            return
        if not self.log_view.find(text, QTextDocument.FindBackward):
            # Wrap around
            cursor = self.log_view.textCursor()
            cursor.movePosition(cursor.End)
            self.log_view.setTextCursor(cursor)
            self.log_view.find(text, QTextDocument.FindBackward)

    # ── System tray ──────────────────────────────────────────────────────

    @staticmethod
    def _make_tray_icon(color):
        """Create a simple colored circle icon for the tray."""
        pix = QPixmap(32, 32)
        pix.fill(Qt.transparent)
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setBrush(QColor(color))
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(2, 2, 28, 28)
        painter.end()
        return QIcon(pix)

    def _setup_tray(self):
        """Create system tray icon if available."""
        self._tray = None
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return

        self._tray = QSystemTrayIcon(self._make_tray_icon("#e74c3c"), self)
        self._tray.setToolTip("LlamaHerder")
        self._tray.activated.connect(self._tray_activated)

        menu = QMenu()
        show_action = menu.addAction("Show/Hide")
        show_action.triggered.connect(self._toggle_visibility)
        menu.addSeparator()
        exit_action = menu.addAction("Exit")
        exit_action.triggered.connect(self._tray_exit)
        self._tray.setContextMenu(menu)
        self._tray.show()

    def _tray_activated(self, reason):
        if reason == QSystemTrayIcon.DoubleClick:
            self._toggle_visibility()

    def bring_to_front(self):
        self.setWindowState(self.windowState() & ~Qt.WindowMinimized)
        self.show()
        self.raise_()
        self.activateWindow()

    def _toggle_visibility(self):
        if self.isVisible():
            self.hide()
        else:
            self.show()
            self.activateWindow()

    def _tray_exit(self):
        self._tray_exiting = True
        self.close()

    def _sync_chat_model(self):
        """Tell the chat which model it talks to: the running one, else the selected one."""
        self.chat.set_model(self._launched_model if self.server_proc
                            else self._model_name() if self.model_combo.isEnabled() else "")

    def _update_tray_icon(self, server_running):
        self._sync_chat_model()
        if self._tray:
            color = "#2ecc71" if server_running else "#e74c3c"
            self._tray.setIcon(self._make_tray_icon(color))

    # ── Worker table helpers ─────────────────────────────────────────────

    def _resize_worker_table(self, expanded=False):
        # +1 for the summary row
        n_rows = len(self.workers) + 1
        h = 36 + n_rows * 32
        self.table.setMinimumHeight(h)
        if expanded:
            self.table.setMaximumHeight(16777215)  # QWIDGETSIZE_MAX
        else:
            self.table.setMaximumHeight(h)

    def _populate_worker_table(self):
        n_workers = len(self.workers)
        self.table.setRowCount(n_workers + 1)  # +1 for summary row
        for row, (host, port, name) in enumerate(self.workers):
            self.table.setItem(row, 0, QTableWidgetItem(name))
            port_text = str(port) if host != "local" else "--"
            self.table.setItem(row, 1, self._centered(port_text))
            self.table.setItem(row, 2, self._status_dot(host == "local"))
            latency_text = "0 ms" if host == "local" else "--"
            self.table.setItem(row, 3, self._centered(latency_text))
            self.table.setItem(row, 4, self._centered("--"))
            self.table.setItem(row, 5, self._centered("--"))
            self.table.setItem(row, 6, self._centered("--"))
        # Summary row
        self._update_vram_summary_row()
        self._resize_worker_table()

    def _update_vram_summary_row(self):
        """Write the Total VRAM summary into the last row of the worker table."""
        row = self.table.rowCount() - 1
        if row < 0:
            return
        total_free = 0
        total_cap = 0
        for host, _port, _name in self.workers:
            data = self._agent_data.get(host, {})
            free = data.get("vram_free_mb")
            total = data.get("vram_total_mb")
            if free is not None and total is not None:
                total_free += free
                total_cap += total

        label_item = QTableWidgetItem("Total VRAM")
        label_item.setFont(QFont("sans-serif", 9, QFont.Bold))
        label_item.setForeground(QColor("#aaa"))
        self.table.setItem(row, 0, label_item)

        if total_cap > 0:
            vram_item = self._vram_item(total_free, total_cap)
        else:
            vram_item = self._centered("--")
            vram_item.setForeground(QColor("#aaa"))
        self.table.setItem(row, 4, vram_item)

        # Clear other cells in summary row
        for col in (1, 2, 3, 5, 6):
            self.table.setItem(row, col, QTableWidgetItem(""))

    # ── Options dialog ───────────────────────────────────────────────────

    def _open_options(self):
        old_theme = self._config.get("theme", "dark")
        dlg = OptionsDialog(self._config, self)
        if dlg.exec_() == QDialog.Accepted:
            self._config = dlg.config
            self._remotes = self._config.get("workers", [])
            _save_config(self._config)

            self._rebuild_workers()
            self._populate_worker_table()

            # Bump generation so stale thread results are ignored
            self._worker_generation += 1

            # Restart pinger & agent poller with new worker list / port
            self.pinger.stop()
            self._start_pinger()
            self.agent_poller.stop()
            self._start_agent_poller()

            # Re-discover server path
            self._llama_server_path, self._llama_server_found = _discover_llama_server(
                self._config.get("llama_server", "")
            )

            # Re-scan models from new directory
            self._scan_models()

            # Apply theme if changed
            new_theme = self._config.get("theme", "dark")
            if new_theme != old_theme:
                _apply_theme(QApplication.instance(), new_theme)

            # Warn about running server
            if self.server_proc:
                QMessageBox.information(
                    self, "Server Running",
                    "Some changes will take effect after restarting the server.",
                )

    def _open_sampler(self, profile=None):
        """Edit the sampler profiles, or one of them (that of the chat's system prompt)."""
        # Gather current model list for associations
        model_list = []
        for i in range(self.model_combo.count()):
            txt = self.model_combo.itemData(i)
            if txt and txt != "No models found":
                model_list.append(txt)

        dlg = SamplerDialog(self._config, model_list=model_list, parent=self, profile=profile)
        if dlg.exec_() == QDialog.Accepted:
            self._config = dlg.config
            _save_config(self._config)
        self.chat.refresh()

    def _open_help(self):
        # Keep a reference so it isn't garbage-collected
        self._help_window = HelpWindow(self)
        self._help_window.show()

    # ── Workers menu actions ─────────────────────────────────────────────

    def _open_generate_worker(self):
        if not self._config.get("workers"):
            QMessageBox.warning(
                self, "No Workers",
                "Add at least one worker in File > Options first.",
            )
            return
        dlg = GenerateWorkerDialog(self._config, self)
        dlg.exec_()

    def _open_deploy_ssh(self):
        if not self._config.get("workers"):
            QMessageBox.warning(
                self, "No Workers",
                "Add at least one worker in File > Options first.",
            )
            return
        dlg = DeploySSHDialog(self._config, self)
        dlg.exec_()

    # ── Helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _make_label(text):
        lbl = QLabel(text)
        lbl.setFont(QFont("sans-serif", 11, QFont.Bold))
        return lbl

    @staticmethod
    def _centered(text):
        item = QTableWidgetItem(text)
        item.setTextAlignment(Qt.AlignCenter)
        return item

    @staticmethod
    def _status_dot(alive):
        item = QTableWidgetItem("●")
        item.setTextAlignment(Qt.AlignCenter)
        item.setForeground(QColor("#2ecc71") if alive else QColor("#e74c3c"))
        return item

    def _vram_item(self, free_mb, total_mb):
        if free_mb is None or total_mb is None:
            return self._centered("N/A")
        if total_mb >= 1024:
            text = f"{free_mb / 1024:.1f} / {total_mb / 1024:.1f} GB"
        else:
            text = f"{free_mb} / {total_mb} MB"
        item = self._centered(text)
        ratio = free_mb / total_mb if total_mb else 0
        if ratio < 0.15:
            item.setForeground(QColor("#e74c3c"))
        elif ratio < 0.4:
            item.setForeground(QColor("#f39c12"))
        else:
            item.setForeground(QColor("#2ecc71"))
        return item

    def _battery_item(self, pct):
        if pct is None:
            return self._centered("N/A")
        item = self._centered(f"{pct}%")
        if pct <= 20:
            item.setForeground(QColor("#e74c3c"))
        elif pct <= 50:
            item.setForeground(QColor("#f39c12"))
        else:
            item.setForeground(QColor("#2ecc71"))
        return item

    def _power_item(self, source):
        if source is None:
            return self._centered("N/A")
        display = {
            "AC": "AC",
            "Charging": "AC (charging)",
            "Full": "AC (full)",
            "Not charging": "AC (held)",
            "Discharging": "\U0001F50B",
        }
        return self._centered(display.get(source, "N/A"))

    def _model_name(self):
        """File name of the selected model."""
        return self.model_combo.currentData() or self.model_combo.currentText()

    def _scan_models(self):
        """List the models again, keeping the selected one (at start: the one used last)."""
        current = self._model_name() or self._config.get("last_model", "")
        self.model_combo.blockSignals(True)         # passing through other models would load their settings
        try:
            self._fill_models(current)
        finally:
            self.model_combo.blockSignals(False)
        self._on_model_changed(self.model_combo.currentIndex())

    def _fill_models(self, current):
        self.model_combo.clear()
        model_dir = os.path.expanduser(self._config.get("model_dir", "~/models"))
        if not os.path.isdir(model_dir):
            self.model_combo.addItem("No models found")
            self.model_combo.setEnabled(False)
            return
        gguf_files = sorted(
            (f for f in os.listdir(model_dir) if f.lower().endswith(".gguf") and not is_mmproj(f)
             # a split model is one entry, opened through its first part; llama.cpp finds the others
             and not re.search(r"-(?!00001)\d{5}-of-\d{5}\.gguf$", f, re.I)),
            key=str.lower,
        )
        if gguf_files:
            self.model_combo.setEnabled(True)
            for name in gguf_files:         # the entry's data is the file to open, the first part of a split model
                parts = re.search(r"-00001-of-(\d{5})\.gguf$", name, re.I)
                self.model_combo.addItem(f"{name[:parts.start()]} ({int(parts.group(1))} parts)" if parts else name, name)
            idx = self.model_combo.findData(current)
            if idx >= 0:
                self.model_combo.setCurrentIndex(idx)
        else:
            self.model_combo.addItem("No models found")
            self.model_combo.setEnabled(False)

    # ── Context size ──────────────────────────────────────────────────────

    def _model_file_size_gb(self):
        """Return selected model's file size in GB, or None."""
        name = self._model_name()
        if not name or name == "No models found":
            return None
        model_dir = os.path.expanduser(self._config.get("model_dir", "~/models"))
        path = os.path.join(model_dir, name)
        try:
            return gguf_total_bytes(path) / (1024 ** 3)
        except OSError:
            return None

    def _cluster_free_gb(self):
        """Return total cluster free VRAM in GB."""
        total = 0
        for host, _port, _name in self.workers:
            data = self._agent_data.get(host, {})
            free = data.get("vram_free_mb")
            if free is not None:
                total += free
        return total / 1024

    def _on_ctx_user_pick(self, _index):
        self._ctx_user_chosen = True
        self._remember_settings(ctx=self.ctx_combo.currentData())

    # ── Remembered settings ──────────────────────────────────────────────

    def _remember_settings(self, **settings):
        """Keep settings (ctx, kv, thinking) for the selected model, and as the last used of its family."""
        model = self._model_name()
        if not self.model_combo.isEnabled() or not model:
            return
        for group, key in (("model_settings", model), ("family_settings", model_family(model))):
            self._config.setdefault(group, {}).setdefault(key, {}).update(settings)
        _save_config(self._config)

    def _remembered(self, setting):
        """The selected model's own value, else the last one used in its family, else None."""
        model = self._model_name()
        own = self._config.get("model_settings", {}).get(model, {}).get(setting)
        if own is None and setting == "ctx":
            own = self._config.get("model_ctx_map", {}).get(model)      # where older versions kept it
        return own if own is not None else (
            self._config.get("family_settings", {}).get(model_family(model), {}).get(setting))

    def _remember_model(self, _index=None):
        if self.model_combo.isEnabled():
            self._config["last_model"] = self._model_name()
            _save_config(self._config)

    def _on_launch_clicked(self):
        """Launch, and make what was launched the starting point next time."""
        self._remember_model()
        settings = {"kv": self.kv_combo.currentData(), "thinking": self.think_combo.currentData()}
        if self.ctx_combo.count() > 1:              # only the 2K placeholder until the VRAM is known
            settings["ctx"] = self.ctx_combo.currentData()
        self._remember_settings(**settings)
        self._on_launch()

    def _model_info(self):
        """GGUF header facts of the selected model, read once per file."""
        name = self._model_name()
        if not name or name == "No models found":
            return {}
        path = os.path.join(os.path.expanduser(self._config.get("model_dir", "~/models")), name)
        try:
            key = (os.path.realpath(path), os.path.getmtime(path))
        except OSError:
            return {}
        cache = self.__dict__.setdefault("_info_cache", {})
        if key not in cache:
            cache[key] = gguf_model_info(path)
        return cache[key]

    def _kv_gb(self, model_gb, ctx):
        """KV cache GB for ctx tokens. Exact from the GGUF header when it says enough, else the rough
        estimate. llama-server runs a unified cache: all slots share these ctx tokens."""
        per_token = self._model_info().get("kv_elems_per_token")
        if per_token:
            return per_token * ctx * _KV_ELEM_BYTES.get(self._config.get("cache_type_k", "f16"), 2.0) / 1024 ** 3
        return self._estimate_kv_gb(model_gb, ctx, 1, self._kv_factor())

    def _calibration_hint(self):
        """Once per pair of cards: suggest calibrating the split when nothing is saved for this NVIDIA + Intel pair."""
        if self._gpu_layout != "mixed":
            return
        saved = self._config.get("shared_split_calibration") or {}
        if saved.get("hardware") != gpu_signature(self._llm_idx):
            self.status_label.setText("NVIDIA + Intel pair found: File > Calibrate GPU Split finds the fastest way to "
                                      "share a model between them (about a minute).")

    def _open_calibrate(self):
        """Measure the share of layers on the NVIDIA card that generates fastest with the selected model and keep it
        (config shared_cuda_share) for every launch that shares both cards."""
        if self._gpu_layout != "mixed":
            QMessageBox.information(self, "Calibrate GPU Split",
                                    "Calibration is for an NVIDIA card and an Intel card used together. "
                                    "This machine has no such pair, so there is nothing to calibrate.")
            return
        if renderer_running(self._config["renderer_processes"]):
            QMessageBox.information(self, "Calibrate GPU Split", "Close the renderer (WanGP) first: calibration needs both cards.")
            return
        name = self._model_name()
        model_gb = self._model_file_size_gb()
        bench = os.path.join(os.path.dirname(self._llama_server_path), "llama-bench" + EXE)
        if not model_gb:
            QMessageBox.information(self, "Calibrate GPU Split", "Select a model first.")
            return
        if not os.path.exists(bench):
            QMessageBox.warning(self, "Calibrate GPU Split", f"llama-bench was not found next to llama-server:\n{bench}")
            return
        if self.server_proc:
            if QMessageBox.question(self, "Calibrate GPU Split", "The server must stop while calibrating. Stop it now?") != QMessageBox.Yes:
                return
            self._on_stop()
        try:
            out = _run(["nvidia-smi", "--id=" + str(self._llm_idx), "--query-gpu=memory.free",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
            cuda_free = int(out.strip().splitlines()[0]) / 1024
        except Exception:
            cuda_free = 0
        intel_free = (intel_vram()[0] or 0) / 1024
        shares = [x for x in (0.3, 0.4, 0.5, 0.6, 0.7)
                  if model_gb * x + 1.5 <= cuda_free and model_gb * (1 - x) + 2.0 <= intel_free]
        if not shares:
            QMessageBox.information(self, "Calibrate GPU Split",
                                    f"{name} ({model_gb:.1f} GB) does not fit the two cards with room to spare, "
                                    "so launches leave the layers to llama.cpp's own fitting. Calibrate with a smaller model.")
            return
        model_path = os.path.join(os.path.expanduser(self._config.get("model_dir", "~/models")), name)
        env = dict(self._server_env, CUDA_VISIBLE_DEVICES=str(self._llm_idx))
        self.log_view.append(f"Calibrating the GPU split with {name}: shares {', '.join(f'{x:.0%}' for x in shares)} "
                             "of the layers on the NVIDIA card.")
        self.launch_btn.setEnabled(False)
        self._calibrator = SplitCalibrator(bench, model_path, shares, env)
        self._calibrator.progress.connect(lambda text: (self.status_label.setText(text.strip()), self.log_view.append(text)))
        self._calibrator.done.connect(lambda results: self._calibrated(name, results))
        self._calibrator.start()

    def _calibrated(self, name, results):
        self.launch_btn.setEnabled(True)
        good = {k: v for k, v in results.items() if v}
        if not good:
            self.status_label.setText("Calibration failed: no split ran. The log shows each attempt.")
            return
        best = max(good, key=good.get)
        self._config["shared_cuda_share"] = best
        self._config["shared_split_calibration"] = {
            "hardware": gpu_signature(self._llm_idx), "model": name, "date": time.strftime("%Y-%m-%d"),
            "tokens_per_second": {f"{k:.2f}": round(v, 2) for k, v in sorted(good.items())}}
        _save_config(self._config)
        text = f"Calibrated: {best:.0%} of the layers on the NVIDIA card, {good[best]:.1f} tokens/s with {name}. Saved for every shared launch."
        self.status_label.setText(text)
        self.log_view.append(text)

    def _shared_split(self, ctx):
        """-ts for the 3080 Ti + B70 split ("cuda,sycl"), or None to leave the layers to --fit.

        Measured on Cydonia 24B Q6_K (2026-12-21): an even split gives 34.2 t/s in llama-server against 30.8 with
        llama.cpp's default split by free memory (more on the B70), and putting more than half on the 3080 Ti is slower
        again (33.3 at 3:2). So: half the layers on the 3080 Ti (config "shared_cuda_share"), less when half of the
        weights and KV cache would not fit its free VRAM less "shared_cuda_reserve_gb" for compute buffers.
        File > Calibrate GPU Split measures the best share on the user's own pair of cards and stores it there."""
        model_gb = self._model_file_size_gb() or 0
        if not model_gb or self._llm_idx is None:
            return None
        need = model_gb + self._kv_gb(model_gb, ctx)
        try:
            out = _run(["nvidia-smi", "--id=" + str(self._llm_idx), "--query-gpu=memory.free",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
            cuda_free = int(out.strip().splitlines()[0]) / 1024
        except Exception:
            return None
        intel_free, _intel_total = intel_vram()
        share = min(float(self._config.get("shared_cuda_share", 0.5)),
                    (cuda_free - float(self._config.get("shared_cuda_reserve_gb", 1.5))) / need)
        if share <= 0.05 or not intel_free or need * (1 - share) + 2.0 > intel_free / 1024:
            return None
        return f"{share:.3f},{1 - share:.3f}"

    def _solo_mode(self):
        """True when no remote worker is healthy, so launch uses -ngl auto."""
        return not self._healthy_workers()

    def _ram_spill_gb(self):
        """System RAM usable for layers that don't fit in VRAM (solo mode only).

        In cluster mode the launch forces full GPU offload (-ngl 999), so RAM
        doesn't count. Solo, llama.cpp --fit keeps the overflow in system RAM.
        """
        if not self._solo_mode():
            return 0.0
        avail_mb = local_ram_available_mb()
        if avail_mb is None:
            return 0.0
        return max(0.0, avail_mb / 1024 - SOLO_RAM_RESERVE_GB)

    def _kv_factor(self):
        """KV-size multiplier for the selected cache quantization (vs f16)."""
        return _KV_BYTES_FACTOR.get(self._config.get("cache_type_k", "f16"), 1.0)

    def _on_kv_type_changed(self):
        """Persist the chosen KV cache type and re-fit context options to the new size."""
        kv_type = self.kv_combo.currentData()
        if not kv_type:
            return
        self._config["cache_type_k"] = kv_type
        self._config["cache_type_v"] = kv_type
        self._remember_settings(kv=kv_type)
        _save_config(self._config)
        self._update_context_options()  # KV footprint changed → re-evaluate ctx fit
        self._update_overhead()

    @staticmethod
    def _estimate_kv_gb(model_file_gb, ctx_tokens, n_slots=1, kv_factor=1.0):
        """Estimate KV cache VRAM in GB for a given context size.

        Each parallel slot gets its own KV cache, so total = per-slot * n_slots.
        kv_factor scales for a quantized cache (1.0 = f16, ~0.53 = q8_0, ~0.28 = q4_0).
        """
        n_params_b = model_file_gb * 1.3
        return n_params_b * ctx_tokens / 200_000 * n_slots * kv_factor

    def _on_model_changed(self, _index):
        self._ctx_user_chosen = False
        self.think_combo.setCurrentIndex(max(0, self.think_combo.findData(self._remembered("thinking"))))
        i = self.kv_combo.findData(self._remembered("kv"))
        if i >= 0:
            self.kv_combo.blockSignals(True)
            self.kv_combo.setCurrentIndex(i)
            self.kv_combo.blockSignals(False)
            self._config["cache_type_k"] = self._config["cache_type_v"] = self.kv_combo.currentData()
        self._update_context_options()
        self._sync_chat_model()

    def _update_context_options(self):
        current_ctx = self.ctx_combo.currentData()
        self.ctx_combo.clear()

        model_gb = self._model_file_size_gb()
        free_gb = self._cluster_free_gb()
        n_slots = self._config.get("parallel_slots", 1)

        if model_gb is None or free_gb == 0:
            self.ctx_combo.addItem("2K", 2048)
            return

        # Solo: VRAM + spare system RAM (partial offload). Cluster: VRAM only.
        headroom = free_gb + self._ram_spill_gb() - model_gb
        if headroom < 0:
            headroom = 0
        # Once model + KV spills into RAM, every extra K of context pushes more
        # layers off the GPU and slows generation — don't auto-pick a spilling
        # context past 16K. (Larger sizes stay selectable.)
        SPILL_AUTO_CAP = 16384

        CTX_OPTIONS = [2048, 4096, 8192, 16384, 32768, 65536, 131072]
        best_comfortable = 0
        best_tight = -1
        for ctx in CTX_OPTIONS:
            kv = self._kv_gb(model_gb, ctx)
            spills = model_gb + kv > free_gb
            if kv <= headroom * 0.95 and (not spills or ctx <= SPILL_AUTO_CAP):
                tag = "comfortable"
            elif kv <= headroom:
                tag = "tight"
            else:
                tag = "won't fit"

            ctx_k = f"{ctx // 1024}K" if ctx >= 1024 else str(ctx)
            self.ctx_combo.addItem(ctx_k, ctx)

            idx = self.ctx_combo.count() - 1
            if tag == "comfortable":
                best_comfortable = idx
            elif tag == "tight" and best_tight < 0:
                best_tight = idx

        # Prefer largest comfortable; fall back to first tight fit
        best_idx = best_comfortable

        # The size last used for this model, or else for its family, wins over the automatic fit
        saved = self._remembered("ctx")
        if saved and not self._ctx_user_chosen:
            i = self.ctx_combo.findData(saved)
            if i >= 0:
                self.ctx_combo.setCurrentIndex(i)
                return

        # Restore the user's own pick if they made one, else pick best fit
        if current_ctx and self._ctx_user_chosen:
            for i in range(self.ctx_combo.count()):
                if self.ctx_combo.itemData(i) == current_ctx:
                    self.ctx_combo.setCurrentIndex(i)
                    return
        self.ctx_combo.setCurrentIndex(best_idx)

    def _update_overhead(self):
        """Update the Estimated Overhead label based on model + context selection."""
        model_gb = self._model_file_size_gb()
        free_gb = self._cluster_free_gb()
        n_slots = self._config.get("parallel_slots", 1)
        ctx = self.ctx_combo.currentData()

        if model_gb is None or free_gb == 0 or ctx is None:
            self.overhead_label.setText("")
            return

        kv_gb = self._kv_gb(model_gb, ctx)
        total_need = model_gb + kv_gb
        vram_gb = free_gb
        ram_gb = self._ram_spill_gb()
        free_gb = vram_gb + ram_gb  # solo: layers that don't fit spill to RAM

        # Color based on how well it fits
        if total_need > vram_gb and total_need <= free_gb:
            spill = total_need - vram_gb
            color = "#3498db"  # blue — runs, but partly from system RAM (slower)
            suffix = f"  PARTIAL OFFLOAD (~{spill:.1f} GB in RAM, slower)"
        elif total_need <= vram_gb * 0.85:
            color = "#2ecc71"  # green — comfortable
            suffix = ""
        elif total_need <= vram_gb * 0.95:
            color = "#f1c40f"  # yellow — snug
            suffix = ""
        elif total_need <= vram_gb:
            color = "#f39c12"  # orange — tight
            suffix = ""
        else:
            color = "#e74c3c"  # red — won't fit
            suffix = "  WON'T FIT"

        text = (
            f"Estimated Overhead: {total_need:.1f} GB"
            f"  [{model_gb:.1f} GB model + {kv_gb:.1f} GB context]"
            f"{suffix}"
        )
        self.overhead_label.setText(text)
        self.overhead_label.setStyleSheet(f"color: {color};")

    # ── Cluster summary ──────────────────────────────────────────────────

    def _update_cluster(self):
        # Update the summary row in the worker table
        self._update_vram_summary_row()

        total_free = 0
        total_cap = 0
        for host, _port, _name in self.workers:
            data = self._agent_data.get(host, {})
            free = data.get("vram_free_mb")
            total = data.get("vram_total_mb")
            if free is not None and total is not None:
                total_free += free
                total_cap += total

        if total_cap == 0:
            self.cluster_rec_label.setText("")
            return

        free_gb = total_free / 1024

        # Best fit = largest model that leaves ~15-25% headroom for KV cache
        best = None
        for label, need_gb in reversed(MODEL_SIZES):
            ratio = need_gb / free_gb if free_gb else 999
            if 0.70 <= ratio <= 0.90:
                best = (label, need_gb)
                break
        if not best:
            for label, need_gb in reversed(MODEL_SIZES):
                if need_gb <= free_gb * 0.95:
                    best = (label, need_gb)
                    break

        if best:
            label, need_gb = best
            headroom = free_gb - need_gb
            self.cluster_rec_label.setText(
                f"Recommendation:  {label}  "
                f"[{need_gb:.0f} GB, leaves {headroom:.1f} GB for context]"
            )
        else:
            self.cluster_rec_label.setText("")

        # Refresh context options when VRAM changes (skip while server is running)
        if not self.server_proc:
            new_free = (round(free_gb, 1), self._solo_mode())
            if not hasattr(self, "_last_ctx_free") or self._last_ctx_free != new_free:
                self._last_ctx_free = new_free
                self._update_context_options()

        self._update_overhead()

    # ── Background threads ───────────────────────────────────────────────

    def _start_pinger(self):
        self.pinger = WorkerPinger(
            list(self.workers),
            self._config.get("agent_port", 50053),
            self._worker_generation,
            self,
        )
        self.pinger.results.connect(self._update_pings)
        self.pinger.start()

    def _start_agent_poller(self):
        self.agent_poller = WorkerAgentPoller(
            list(self.workers),
            self._config.get("agent_port", 50053),
            self._worker_generation,
            self,
        )
        self.agent_poller.results.connect(self._update_agent_info)
        self.agent_poller.start()

    def _update_pings(self, statuses, generation):
        if generation != self._worker_generation:
            return
        for row, (host, port, name, alive, latency) in enumerate(statuses):
            self.table.setItem(row, 2, self._status_dot(alive))
            if host == "local":
                self.table.setItem(row, 3, self._centered("0 ms"))
            else:
                self.table.setItem(
                    row, 3, self._centered(f"{latency} ms" if alive else "--")
                )

    def _update_agent_info(self, info, generation):
        if generation != self._worker_generation:
            return
        self._agent_data = info
        for row, (host, _port, _name) in enumerate(self.workers):
            data = info.get(host, {})
            vram_free = data.get("vram_free_mb")
            vram_total = data.get("vram_total_mb")
            self.table.setItem(row, 4, self._vram_item(vram_free, vram_total))
            self.table.setItem(row, 5, self._battery_item(data.get("battery_pct")))
            self.table.setItem(row, 6, self._power_item(data.get("power_source")))
        self._update_cluster()

    # ── Launch / Stop ────────────────────────────────────────────────────

    def _healthy_workers(self):
        """Return list of (ip:port, display_name) for reachable remote workers."""
        healthy = []
        for row, (host, port, name) in enumerate(self.workers):
            if host == "local":
                continue
            dot = self.table.item(row, 2)
            if dot and dot.foreground().color() == QColor("#2ecc71"):
                healthy.append((f"{host}:{port}", name))
        return healthy

    def _on_launch(self):
        model_name = self._model_name()
        if not model_name or model_name == "No models found":
            self.status_label.setText("Select a model first.")
            return

        # If server is already running, stop it first (switch model)
        if self.server_proc:
            self.status_label.setText("Switching model...")
            self._kill_server()

        model_dir = os.path.expanduser(self._config.get("model_dir", "~/models"))
        model_path = os.path.join(model_dir, model_name)
        healthy = self._healthy_workers()
        rpc_addrs = [addr for addr, _name in healthy]
        rpc_names = [name for _addr, name in healthy]

        server_port = self._config.get("server_port", 8080)
        parallel_slots = self._config.get("parallel_slots", 1)
        ctx_size = self.ctx_combo.currentData() or 2048
        # Cluster mode: force full offload across local GPU + RPC workers.
        # Solo mode: let llama.cpp's --fit measure free VRAM and offload only
        # as many layers as fit, keeping the rest in system RAM (KoboldCpp-style
        # partial offload). Forcing 999 here OOMs on models larger than local VRAM.
        gpu_layers = "999" if rpc_addrs else "auto"
        cmd = [
            self._llama_server_path,
            "-m", model_path,
            "-c", str(ctx_size),
            "-ngl", gpu_layers,
            "--no-warmup",         # skip warmup for faster start
            "--slots",             # enable /slots endpoint for inference monitor
            "--host", "0.0.0.0",   # allow remote connections
            "--port", str(server_port),
        ]
        cmd += ["-np", str(parallel_slots)]   # llama-server's own default is 4 slots
        # MoE models too big for VRAM: llama.cpp keeps the experts that do not fit in RAM, with a GPU cache
        if self._model_info().get("experts") and not rpc_addrs:
            free_gb = self._cluster_free_gb()
            model_gb = self._model_file_size_gb() or 0
            if free_gb and model_gb + self._kv_gb(model_gb, ctx_size) > free_gb:
                cmd += ["--moe-cache-fit"]
        if rpc_addrs:
            cmd += ["--rpc", ",".join(rpc_addrs)]


        # ── KV cache quantization ──
        # q8_0 ≈ half the f16 KV (≈ 2× context) at near-zero quality cost; q4_* save
        # more but can hurt coherence. Quantizing the V cache REQUIRES Flash Attention,
        # so enable -fa whenever either type is non-default.
        ctk = self._config.get("cache_type_k", "f16")
        ctv = self._config.get("cache_type_v", "f16")
        if ctk != "f16":
            cmd += ["-ctk", ctk]
        if ctv != "f16":
            cmd += ["-ctv", ctv]
        if ctk != "f16" or ctv != "f16":
            cmd += ["-fa", "on"]

        mmproj = find_mmproj(model_path)
        if mmproj:
            cmd += ["--mmproj", mmproj]

        if self.think_combo.currentData() == "off":
            cmd += ["--reasoning", "off"]

        # ── Sampler parameters ──
        # Check for model-specific profile, fall back to active profile
        model_map = self._config.get("model_profile_map", {})
        active_profile = model_map.get(
            model_name,
            self._config.get("active_sampler_profile", "Default"),
        )
        profiles = self._config.get("sampler_profiles", {})
        sampler = profiles.get(active_profile, _DEFAULT_SAMPLER_PROFILE)

        enabled_map = sampler.get("_enabled", {})
        mirostat_on = sampler.get("mirostat", 0) not in (0, "0")
        for key, flag in _SAMPLER_FLAGS.items():
            if not enabled_map.get(key, True):
                continue
            val = sampler.get(key)
            if val is None:
                continue
            # Skip mirostat sub-params when mirostat is disabled
            if key in ("mirostat_tau", "mirostat_eta") and not mirostat_on:
                continue
            # -1 meant "the whole context" for these; current llama-server rejects negative values, so send the context size
            if key in _LAST_N_KEYS and isinstance(val, (int, float)) and not isinstance(val, bool) and val < 0:
                val = ctx_size
            if isinstance(val, bool):
                if val:
                    cmd.append(flag)
            elif isinstance(val, str):
                if val:  # skip empty strings
                    cmd += [flag, val]
            else:
                cmd += [flag, str(val)]

        # Cache prompt (enabled by default in llama-server, only pass flag to disable)
        if enabled_map.get("cache_prompt", True) and not sampler.get("cache_prompt", True):
            cmd.append("--no-cache-prompt")

        # Stop strings (one per line → multiple --stop flags)
        if enabled_map.get("stop", True):
            stop_text = sampler.get("stop", "")
            if stop_text:
                for line in stop_text.splitlines():
                    line = line.strip()
                    if line:
                        # llama-server has no --stop flag (it refuses to start);
                        # -r / --reverse-prompt sets a server-wide default stop.
                        cmd += ["-r", line]

        # Grammar (passed inline)
        if enabled_map.get("grammar", True):
            grammar = sampler.get("grammar", "")
            if grammar.strip():
                cmd += ["--grammar", grammar.strip()]

        # JSON schema
        if enabled_map.get("json_schema", True):
            json_schema = sampler.get("json_schema", "")
            if json_schema.strip():
                cmd += ["--json-schema", json_schema.strip()]

        # ── Chat template ──
        # A profile's chat_template wins. Otherwise auto: some GGUFs (e.g. the
        # Patricide merges) ship with no chat template, and this llama.cpp build
        # then falls back to a bare template *name* ("mistral-v7-tekken") and
        # renders that literal string as the whole prompt, ignoring the chat.
        # So a bare name stored in the file is passed through as a built-in, and
        # a missing template falls back to ChatML (what most RP merges expect).
        profile_tmpl = str(sampler.get("chat_template", "") or "").strip()
        if profile_tmpl and enabled_map.get("chat_template", True):
            cmd += ["--chat-template", profile_tmpl]
        else:
            embedded_tmpl = gguf_metadata_string(model_path, "tokenizer.chat_template")
            if not embedded_tmpl:
                cmd += ["--chat-template", "chatml"]
            elif "{" not in embedded_tmpl and len(embedded_tmpl) < 64:
                cmd += ["--chat-template", embedded_tmpl.strip()]

        env, mode = dict(self._server_env), None
        if self._gpu_auto:
            mode = self._gpu_want()
            if self._gpu_layout == "mixed":
                env["CUDA_VISIBLE_DEVICES"] = self._llm_idx
                if not rpc_addrs:          # with remote RPC workers llama.cpp keeps choosing the devices itself
                    cmd += ["-dev", f"CUDA0,{INTEL_CARD['dev']}" if mode == MODE_SHARED else "CUDA0"]
                    split = self._shared_split(ctx_size) if mode == MODE_SHARED else None
                    if split:              # the whole model on the two cards, in the measured best proportion
                        cmd[cmd.index("-ngl") + 1] = "999"
                        cmd += ["-ts", split]
            else:                          # two NVIDIA cards
                env["CUDA_VISIBLE_DEVICES"] = (self._llm_idx if mode == MODE_LLM
                                               else f"{self._render_idx},{self._llm_idx}")
        elif not _GPU_USER_PINNED and self._llm_idx is not None:
            env["CUDA_VISIBLE_DEVICES"] = self._llm_idx
        self._gpu_launched = mode
        self._launched_model = model_name
        self._set_vram_view(mode)
        try:
            self.server_proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                **(_NO_WINDOW if WINDOWS else {"preexec_fn": os.setsid}),
            )
        except FileNotFoundError:
            self.status_label.setText(
                f"Error: llama-server not found at {self._llama_server_path}"
            )
            return

        # Start log reader threads (stdout + stderr)
        self._stop_log_reader()
        self.log_view.clear()
        self.log_view.append(f"$ {' '.join(cmd)}\n")
        self.log_reader = LogReader(self.server_proc.stderr, self)
        self.log_reader.line_ready.connect(self._append_log)
        self.log_reader.start()
        self.log_reader_out = LogReader(self.server_proc.stdout, self)
        self.log_reader_out.line_ready.connect(self._append_log)
        self.log_reader_out.start()

        rpc_note = (
            f"  (RPC: {', '.join(rpc_names)})" if rpc_names else "  (no RPC workers)"
        )
        self.status_label.setText(
            f"Server running — http://localhost:{server_port}{rpc_note}"
        )
        self.launch_btn.setText("Switch Model")
        self.stop_btn.setEnabled(True)
        self.browser_btn.setVisible(True)

        # Let worker table expand while server is running
        self._resize_worker_table(expanded=True)
        self.overhead_label.setVisible(False)
        self.cluster_rec_label.setVisible(False)

        # Expand monitor panel
        self._connected_workers = list(zip(rpc_addrs, rpc_names))
        self.monitor_frame.setVisible(True)
        self.server_status_label.setText("Waiting for server...")
        self.server_status_label.setStyleSheet("color: #f39c12; font-weight: bold;")

        self._stop_monitor()
        base_url = f"http://localhost:{server_port}"
        self.server_monitor = ServerMonitor(base_url=base_url, parent=self)
        self.server_monitor.slots_updated.connect(self._update_slots)
        self.server_monitor.server_health.connect(self._update_health)
        self.server_monitor.start()

        if not hasattr(self, "_poll_timer"):
            self._poll_timer = QTimer(self)
            self._poll_timer.timeout.connect(self._check_server)
        self._poll_timer.start(1000)

        self._update_tray_icon(True)

    _LOG_NOISE = ("all slots are idle", "GET /slots", "GET /health")

    def _append_log(self, text):
        if any(n in text for n in self._LOG_NOISE):
            return
        self.log_view.append(text)
        # Auto-scroll to bottom
        sb = self.log_view.verticalScrollBar()
        sb.setValue(sb.maximum())

    # ── GPU sharing with the renderer ────────────────────────────────────

    def _init_gpus(self):
        """Work out the card layout once at start: which NVIDIA card is the LLM's, and whether
        the renderer's card is an Intel card this llama-server build can also use (SYCL plugin)
        or a second NVIDIA card. Sharing stays off when CUDA_VISIBLE_DEVICES was exported."""
        self._server_env = dict(os.environ)
        self._server_env.update(env_from_script(self._config.get("server_env_script", "")))
        self._gpu_layout = self._llm_idx = self._render_idx = None
        if not _GPU_USER_PINNED:
            self._llm_idx = llm_cuda_index(self._config)
            env = dict(self._server_env, CUDA_VISIBLE_DEVICES=self._llm_idx or "")
            if WINDOWS:
                self._server_env.setdefault("ZES_ENABLE_SYSMAN", "1")   # the SYCL backend reports free VRAM only with it
                env = dict(self._server_env, CUDA_VISIBLE_DEVICES=self._llm_idx or "")
            found = server_devices(self._llama_server_path, env) if self._llama_server_found else []
            devices = [d[0] for d in found]
            intel = [d for d in found if d[0].startswith("SYCL")]
            if intel:                      # the card with the most memory: an integrated Intel GPU is listed too
                card = max(intel, key=lambda d: d[2])
                INTEL_CARD.update(dev=card[0], server=self._llama_server_path, env=env, read=card, at=time.monotonic())
            others = [i for i, _bus in nvidia_cards() if i != self._llm_idx]
            if self._llm_idx is not None and "CUDA0" in devices and intel:
                self._gpu_layout = "mixed"
            elif self._llm_idx is not None and others:
                self._gpu_layout, self._render_idx = "nvidia2", others[0]
        self._gpu_auto = self._gpu_layout is not None
        self._set_vram_view(MODE_LLM if self._gpu_auto else None)

    def _set_vram_view(self, mode):
        """Point the VRAM readout at the cards a server started in `mode` uses."""
        if self._gpu_layout == "nvidia2" and mode == MODE_SHARED:
            VRAM_VIEW["cuda"] = f"{self._render_idx},{self._llm_idx}"
        elif self._llm_idx is not None:
            VRAM_VIEW["cuda"] = self._llm_idx
        VRAM_VIEW["intel"] = self._gpu_layout == "mixed" and mode == MODE_SHARED

    def _gpu_want(self):
        """MODE_LLM while a renderer runs, else MODE_SHARED."""
        return MODE_LLM if renderer_running(self._config["renderer_processes"]) else MODE_SHARED

    def _server_busy(self):
        """True while any slot is generating (or the server can't be asked)."""
        port = self._config.get("server_port", 8080)
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/slots", timeout=1) as r:
                return any(s.get("is_processing") for s in json.loads(r.read()))
        except Exception:
            return True

    def _gpu_watch(self):
        """Every 3 s: give GPU 0 back the moment the renderer starts (this interrupts
        a generation), and spread over both cards once it has been closed for a
        minute and the server is idle."""
        now = time.monotonic()
        want = self._gpu_want()
        rendering = want == MODE_LLM
        if rendering:
            self._renderer_gone_since = None
        elif self._renderer_gone_since is None:
            self._renderer_gone_since = now
        if not (self.server_proc and self.server_proc.poll() is None):
            self._set_vram_view(want)                      # the VRAM readout follows the next launch
            return
        if self._gpu_launched in (None, want):
            return
        if rendering:
            self._gpu_relaunch(want, "Renderer started: server reloaded on the LLM card only.")
        elif now - self._renderer_gone_since >= 60 and not self._server_busy():
            self._gpu_relaunch(want, "Renderer closed: server reloaded across both cards.")

    def _gpu_relaunch(self, want, note):
        self._on_launch()                                  # stops the running server, starts it in `want` mode
        if not self.server_proc or self._gpu_launched != want:
            self._on_stop()                                # could not relaunch: never keep squatting on the renderer's card
            note = "Renderer started: server stopped (no model to relaunch)."
        self._append_log(f"[gpu] {note}")
        label = {MODE_LLM: "LLM card", MODE_SHARED: "both cards"}.get(want, want)
        self.status_label.setText(self.status_label.text() + f"  [{label}]")

    def _stop_log_reader(self):
        if self.log_reader:
            self.log_reader.stop()
            self.log_reader = None
        if hasattr(self, "log_reader_out") and self.log_reader_out:
            self.log_reader_out.stop()
            self.log_reader_out = None

    def _kill_server(self):
        """Kill server process without touching UI state."""
        self._stop_monitor()
        self._stop_log_reader()
        if self.server_proc and WINDOWS:
            self.server_proc.kill()        # no signals on Windows: this is TerminateProcess
            try:
                self.server_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            self.server_proc = None
        if self.server_proc:
            try:
                pgid = os.getpgid(self.server_proc.pid)
                os.killpg(pgid, signal.SIGTERM)
                try:
                    self.server_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(pgid, signal.SIGKILL)
                        self.server_proc.wait(timeout=3)
                    except (ProcessLookupError, OSError):
                        pass
            except ProcessLookupError:
                pass
            self.server_proc = None
        if hasattr(self, "_poll_timer"):
            self._poll_timer.stop()
        self._update_tray_icon(False)

    def _check_server(self):
        if self.server_proc and self.server_proc.poll() is not None:
            self._poll_timer.stop()
            rc = self.server_proc.returncode
            self.status_label.setText(f"Server exited (code {rc})")
            self.server_proc = None
            self.launch_btn.setText("Launch")
            self.stop_btn.setEnabled(False)
            self.browser_btn.setVisible(False)
            self._resize_worker_table(expanded=False)
            self.overhead_label.setVisible(True)
            self.cluster_rec_label.setVisible(True)
            self._stop_monitor()
            self._update_tray_icon(False)

    def _update_health(self, health):
        if health == "ok":
            self.server_status_label.setText("Server responding")
            self.server_status_label.setStyleSheet(
                "color: #2ecc71; font-weight: bold;"
            )
        else:
            self.server_status_label.setText("Server loading model...")
            self.server_status_label.setStyleSheet(
                "color: #f39c12; font-weight: bold;"
            )

    def _update_slots(self, slots):
        self.slots_table.setRowCount(len(slots))
        active = 0
        for row, slot in enumerate(slots):
            sid = str(slot.get("id", row))
            is_busy = slot.get("is_processing", False) or slot.get("state", 0) != 0
            if is_busy:
                active += 1

            # next_token may be a list (new API) or dict (old API)
            next_tok_raw = slot.get("next_token", {})
            if isinstance(next_tok_raw, list):
                next_tok = next_tok_raw[0] if next_tok_raw else {}
            else:
                next_tok = next_tok_raw

            n_decoded = next_tok.get("n_decoded", 0)
            n_remain = next_tok.get("n_remain", 0)

            # n_predicted (old API) or n_decoded (new API)
            n_pred = slot.get("n_predicted", 0) or n_decoded
            n_ctx = slot.get("n_ctx", 0)

            # Prompt — may be missing in new API
            prompt = slot.get("prompt", "")
            if isinstance(prompt, list):
                prompt = str(prompt[0]) if prompt else ""
            if not prompt:
                params = slot.get("params", {})
                max_tok = params.get("max_tokens", 0)
                if max_tok and n_decoded:
                    prompt = f"[{n_decoded}/{max_tok} tokens]"
            if isinstance(prompt, str) and len(prompt) > 80:
                prompt = prompt[:80] + "..."

            # Speed calc — try t_token_generation, fall back to timings
            tg_ms = slot.get("t_token_generation", 0)
            if tg_ms and tg_ms > 0 and n_pred:
                speed = f"{n_pred / (tg_ms / 1000):.1f} t/s"
            else:
                speed = "--"

            if is_busy:
                state_text = "Processing"
                state_color = "#2ecc71"
            elif n_pred > 0:
                state_text = "Done"
                state_color = "#3498db"
            else:
                state_text = "Idle"
                state_color = "#888"

            state_item = self._centered(state_text)
            state_item.setForeground(QColor(state_color))

            if is_busy:
                ctx_text = f"{n_decoded}+{n_remain}"
            elif n_pred > 0:
                ctx_text = f"{n_pred}"
            else:
                ctx_text = f"0/{n_ctx}" if n_ctx else "--"

            self.slots_table.setItem(row, 0, self._centered(sid))
            self.slots_table.setItem(row, 1, state_item)
            self.slots_table.setItem(row, 2, QTableWidgetItem(prompt or "--"))
            self.slots_table.setItem(row, 3, self._centered(ctx_text))
            self.slots_table.setItem(row, 4, self._centered(speed))

        if self._connected_workers:
            tags = []
            for _addr, name in self._connected_workers:
                marker = "[active]" if active > 0 else "[idle]"
                tags.append(f"{name} {marker}")
            self.worker_load_label.setText(
                f"Slots active: {active}/{len(slots)}   |   "
                + "   ".join(tags)
            )
        else:
            self.worker_load_label.setText(
                f"Local-only — slots active: {active}/{len(slots)}"
            )

    def _open_browser(self):
        import webbrowser
        port = self._config.get("server_port", 8080)
        webbrowser.open(f"http://localhost:{port}")

    def _on_unload(self):
        """Kill all llama-server processes system-wide to free VRAM."""
        # First, stop our own managed server if running
        if self.server_proc:
            self._on_stop()

        # Then kill any remaining llama-server processes
        killed = 0
        if WINDOWS:
            for proc in psutil.process_iter(["name"]):
                if (proc.info["name"] or "").lower() == "llama-server.exe":
                    try:
                        proc.kill()
                        killed += 1
                    except psutil.Error:
                        pass
            self.status_label.setText(f"Killed {killed} llama-server process(es)." if killed
                                      else "No llama-server processes found.")
            return
        try:
            result = _run(
                ["pgrep", "-f", "llama-server"],
                capture_output=True, text=True,
            )
            pids = result.stdout.strip().splitlines()
            for pid in pids:
                pid = pid.strip()
                if not pid:
                    continue
                try:
                    os.kill(int(pid), signal.SIGKILL)
                    killed += 1
                except (ProcessLookupError, PermissionError):
                    pass
        except FileNotFoundError:
            # pgrep not available, try killall
            _run(
                ["killall", "-9", "llama-server"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            killed = -1  # unknown count

        if killed > 0:
            self.status_label.setText(f"Killed {killed} llama-server process(es).")
        elif killed == 0:
            self.status_label.setText("No llama-server processes found.")
        else:
            self.status_label.setText("Sent kill signal to llama-server.")

    def _on_stop(self):
        self._kill_server()
        self.monitor_frame.setVisible(False)
        self.status_label.setText("Server stopped.")
        self.launch_btn.setText("Launch")
        self.stop_btn.setEnabled(False)
        self.browser_btn.setVisible(False)
        self._resize_worker_table(expanded=False)
        self.overhead_label.setVisible(True)
        self.cluster_rec_label.setVisible(True)

    def _stop_monitor(self):
        if self.server_monitor:
            self.server_monitor.stop()
            self.server_monitor = None

    # ── Cleanup ──────────────────────────────────────────────────────────

    def closeEvent(self, event):
        # Minimize to tray instead of quitting (unless Exit was clicked)
        if self._tray and not self._tray_exiting:
            event.ignore()
            self.hide()
            if not self._tray_notified:
                self._tray.showMessage(
                    "LlamaHerder",
                    "Minimized to system tray. Use tray icon to restore or exit.",
                    QSystemTrayIcon.Information,
                    2000,
                )
                self._tray_notified = True
            return

        self.chat.shutdown()
        self._on_stop()
        self._stop_log_reader()
        self.pinger.stop()
        self.agent_poller.stop()
        if self._tray:
            self._tray.hide()
        event.accept()


class SingleInstance:
    """One LlamaHerder per user: two would overwrite each other's settings and fight over the cards.

    The lock belongs to the process, so the system drops it even after a crash. A second start asks the first one, over
    a local socket, to show its window."""

    def __init__(self):
        os.makedirs(CONFIG_DIR, exist_ok=True)
        self._name = "llamaherder-" + hashlib.sha256(os.path.realpath(CONFIG_DIR).encode()).hexdigest()[:16]
        self._server = None
        self._file = open(os.path.join(CONFIG_DIR, "llamaherder.lock"), "a+b")
        try:
            if platform.system() == "Windows":
                import msvcrt
                self._file.seek(0)
                msvcrt.locking(self._file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.first = True
        except OSError:
            self.first = False

    def listen(self, show):
        """First copy: call show() whenever another one is started."""
        QLocalServer.removeServer(self._name)       # left over from a crash; the lock says nobody uses it
        self._server = QLocalServer()
        self._server.setSocketOptions(QLocalServer.UserAccessOption)

        def connected():
            self._server.nextPendingConnection().close()
            show()
        self._server.newConnection.connect(connected)
        self._server.listen(self._name)

    def show_first(self):
        """Second copy: True when the first one was reached."""
        for _ in range(10):                         # it may still be starting
            sock = QLocalSocket()
            sock.connectToServer(self._name)
            if sock.waitForConnected(500):
                sock.disconnectFromServer()
                return True
            time.sleep(0.5)
        return False


def main():
    if sys.stderr is None:                          # pythonw on Windows: keep errors, there is no console to show them
        os.makedirs(CONFIG_DIR, exist_ok=True)
        sys.stdout = sys.stderr = open(os.path.join(CONFIG_DIR, "errors.log"), "w", encoding="utf-8", buffering=1)
        faulthandler.enable(sys.stderr)
    app = QApplication(sys.argv)
    instance = SingleInstance()
    if not instance.first:
        if not instance.show_first():
            QMessageBox.information(None, "LlamaHerder", "LlamaHerder is already running. Look for its tray icon.")
        return
    config = _load_config()
    _apply_theme(app, config.get("theme", "dark"))
    window = LauncherWindow(config)
    window.show()
    instance.listen(window.bring_to_front)
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
