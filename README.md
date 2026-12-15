# nvstats-service

The standalone, per-user D-Bus telemetry daemon shared by GPU monitoring clients. It polls GPU/system/process data once and publishes the latest sample on the current user's session bus. The Plasma knvtop widget and OpenChamber onvtop extension are independent clients; neither contains its own sampler.

For an AI-assisted setup, point your coding agent at the [install skill](SKILL.md). Review package-manager prompts and optional privilege changes before approving them.

## APIs

**D-Bus** (per-user session bus, for knvtop/onvtop on the same machine) uses the neutral `com.daevid.nvstats` bus name, `/com/daevid/nvstats` object path, and `com.daevid.nvstats.*` interfaces:

- `Sample.Get()` returns the latest sample as a JSON string (schema below).
- `Status.IsAlive()` and `Restart()` manage the poller.
- `Process.Kill()` and `Restart()` provide process controls.

**HTTP** (optional, read-only, stdlib only; for the Vobot Mini Dock `nvtop` app and, later, remote clients):

| Endpoint | |
| --- | --- |
| `GET /health` | liveness, version, never needs the token |
| `GET /api/v1/sample` | latest sample, **minimal** view: meta + `gpu` + `sys.cpu` + top 5 `tasks` (trimmed cards); a few KB, sized for microcontrollers |
| `GET /api/v1/sample?full=1` | the full sample (`sys`, `tasks`, argv arrays, ...) |
| `GET /api/v1/stream[?full=1]` | Server-Sent Events: one `sample` event per new sample (1 Hz by default, see `NVSTATS_POLL_SECONDS`), keep-alive comments in between |

Process control is **not** available over HTTP.

Sample schema (v1): meta `schema, host, seq, ts, version, git_commit`; `gpu` (one GPU, chosen with `NVSTATS_GPU_INDEX`, default 0) with `index, name, uuid, driver, backend, util, mem_util, mem_used, mem_total` (MiB), `temp, power_w, power_cap_w, fan_pct, clock_gfx, clock_gfx_max, clock_mem, clock_mem_max, pcie_gen, pcie_gen_max, pcie_width, pcie_width_max, pstate, throttle` (anything the hardware does not report is `null`); `gpu_procs[]` (`pid, name, user, vram_kb, gpu_pct, cpu_pct, cmdline`; `argv` etc. in the full view); `sys`, `llm` (llama.cpp, Ollama, vLLM, SGLang, TGI, FastFlowLM on the NPU, Lemonade-managed backends, and an `other` catch-all) in the full view. LLM detection is signal-scored, not a name whitelist: known engine names give rich cards, a Lemonade backend install path (`<data>/lemonade/bin/<backend>/`) gives a `lemonade` card with a `backend` field, and a model-file extension (`.gguf`, `.safetensors`, `.basalt`, `.bin`, ...) or a standard model flag (`--model`, `--model-path`, `--model-id`, `--engine-bin`, also in `--flag=value` form) anywhere in argv is enough for an `other` card — so engines nobody has named yet still show up instead of going missing. `seq` increases with every sample, so a client can detect a stale server. **Superseded by schema 2 (v2.0.0) below.**

**NPU (optional).** Hosts with an NPU also carry `npu`: `present, name, driver, fw, pci, readable, reason, util, util_source, tasks, tasks_max, clock_mhz, clock_max_mhz, tops, tops_max, power_w, mem_used, cmds_per_s`. On hosts without one it is `null` in the full view and absent in the minimal view, so clients draw nothing. If an NPU exists but cannot be read (no `render` group, unsupported driver), `present` is true, `readable` is false and `reason` says why; clients show N/A. Processes using the NPU appear in `tasks` with `gpu.types: ["npu"]` (the marker only ever exists on NPU hosts), and NPU-backed LLM servers (FastFlowLM) appear as `llm` tasks with `engine: "flm"`. AMD XDNA (`amdxdna`) is supported; other drivers are detected and reported as unreadable.

`npu.util` is an activity estimate, not hardware busy time: the `amdxdna` driver exposes no utilisation counter, so it is the share of the last 2 s in which the NPU had commands in flight or completing (0 idle, ~100 while a model generates). `util_source` is `"activity"`. NPU memory is not independent: the NPU uses the same unified system RAM as the CPU and iGPU, so `sys.ram_used` already includes it; `mem_used` is only the NPU's own heap, when the driver reports it. Reading the NPU needs access to `/dev/accel/accelN` (the `render` group); the installer reports what it finds.

![onvtop showing the NPU alongside the GPU: NPU card and pink graph line, FastFlowLM and llama.cpp process cards](docs/NPU.png)

## Schema 2 (v2.0.0)

Schema 2 unifies every GPU-visible process into one `tasks` array. The daemon is the single source of truth for what a task *is* and how it *presents*: category, title and color are resolved server-side, so a new engine, flag or category is a daemon-only change and clients never need an update to learn about it. `schema: 2` is set in the meta of every sample.

- **`tasks[]` replaces both the `llm` engine buckets and `gpu_procs`** — they are gone, not kept alongside "for compat". Every entry is a card with four groups:

```json
{
  "pid": 3111,
  "process": {
    "name": "lemond",
    "user": "lemonade",
    "unit": "lemonade.service",
    "cmdline": "/usr/bin/lemond --port 13305",
    "argv": ["/usr/bin/lemond", "--port", "13305"],
    "rss_kb": 102400,
    "threads": 8
  },
  "gpu": {
    "pct": 42.1,
    "vram_kb": 1048576,
    "types": ["compute"]
  },
  "task": {
    "category": "llm",
    "engine": "lemonade",
    "title": "Lemonade [lemond]",
    "model": null,
    "backend": "llama.cpp",
    "port": "13305",
    "alias": null,
    "flags": { }
  },
  "style": {
    "color": "#d8e34b"
  }
}
```

  `task.category` (`"llm"` or `"gpu"`) is the filter field — an "LLM only" toggle is `tasks.filter(t => t.task.category === "llm")`, nothing more. `task.title` is the daemon-resolved display string with labels and brackets baked in; clients render it verbatim and hold no title logic. `task.flags` carries the server's runtime knobs keyed by their argv spelling (`"ctx-size"`, `"n-gpu-layers"`, ...), parsed once by the daemon, so a new flag shows up with no client change. `style.color` is pinned per engine (`null` for plain GPU tasks — the client may fall back to its theme default). The `process` group also carries `cpu_pct` alongside the keys shown above. A plain GPU task is the same shape, sparser: `category: "gpu"`, `engine: null`, `flags: {}`, `color: null`.

- **`ollama_models` moves to the top level** (`sample.ollama_models`, was `sample.llm.ollama_models`); shape unchanged. It is a model inventory (`ollama ps`), not processes, so it stays out of `tasks`; the bare `ollama serve` daemon is not a card.

- **Redaction happens at build time.** Values that look secret are masked (`***`) before any consumer — HTTP, D-Bus or the minimal view — ever sees them: `task.flags` values whose flag *name* carries a keyword (`user, password, token, jwt, key, api, secret, credential, auth, passw`, case-insensitive substring), the identity fields (`model`, `backend`, `port`, `alias`), and `process.argv`/`cmdline`. As before this is a best-effort filter, not a guarantee.

- **Clients gate on `schema`.** A client built for schema 2 checks `sample.schema` and shows an "upgrade needed — update nvstats-service" banner when it is not 2, instead of silently rendering an empty list against an older daemon.

> **Compatibility:** clients built for schema 2 require nvstats-service ≥ 2.0.0, and schema-1 clients do not work against a schema-2 daemon — the exact client version pairings are listed in the v2.0.0 release notes.

GPU data comes from `nvidia-smi` (NVIDIA) or sysfs plus a one-time `amd-smi static` (AMD); per-process GPU use comes from DRM fdinfo, plus `nvidia-smi --query-compute-apps` on NVIDIA, whose driver exposes no fdinfo. Set `NVSTATS_GPU_BACKEND=nvidia|amd` to force one on a host that has both.

The clients in this release use these APIs directly; there is no legacy bus-name alias.

## Install

Two modes. Both remove the old `vobot-gpu-daemon` if it is installed (`--keep-legacy` to leave it, e.g. while it still owns port 8039).

**Desktop (user session, D-Bus)** - do not run with `sudo`. Needs Python 3 with D-Bus and GLib bindings (Debian/Ubuntu/Kubuntu: `sudo apt install python3-dbus python3-gi`):

```sh
git clone https://github.com/DAE51D/nvstats-service.git
cd nvstats-service
./install.sh                                   # D-Bus only
./install.sh --http                            # + HTTP on 127.0.0.1:8039
./install.sh --http --bind 0.0.0.0 --token S3CRET   # + reachable from the LAN
./install.sh --http --poll 0.5                 # sample twice a second (for fast display clients)
```

**Headless host (system service, HTTP only - no D-Bus, no desktop session needed)**:

```sh
sudo ./install.sh --system [--bind 0.0.0.0] [--port 8039] [--token S3CRET]
```

**Starts at boot:** both modes are enabled to start at boot. User mode also runs `loginctl enable-linger` (the installer tries it, then `sudo`), because a user service otherwise only starts once you log in, so an unattended host would not answer the HTTP API after a reboot. If that step fails, run `sudo loginctl enable-linger $USER` yourself.

Settings live in an env file created once and never overwritten unless you pass the matching option (`~/.config/nvstats/nvstats.env`, or `/etc/nvstats/nvstats.env` for `--system`):

| Variable | Default | |
| --- | --- | --- |
| `NVSTATS_HTTP` | off (user mode) | `1` serves HTTP next to D-Bus |
| `NVSTATS_HTTP_BIND` | `127.0.0.1` (`0.0.0.0` with `--system`) | listen address |
| `NVSTATS_HTTP_PORT` | `8039` | |
| `NVSTATS_TOKEN` | unset | if set, `/api/v1/*` require `Authorization: Bearer <token>` |
| `NVSTATS_POLL_SECONDS` | `1` | sample interval, 0.25-10 s (`./install.sh --poll 0.5`). `gpu` and `sys` follow it; the heavier per-process and LLM data is refreshed at most once a second and reused in between (see below) |
| `NVSTATS_IDLE_SECONDS` | `10` | idle mode: trickle interval while the GPU is quiet; `0` disables idle mode (see below) |
| `NVSTATS_IDLE_AFTER_SECONDS` | `120` | how long the GPU must be quiet before the rate drops to the trickle |
| `NVSTATS_IDLE_BELOW_PCT` | `5` | GPU/NPU utilisation at or below this counts as quiet |
| `NVSTATS_IDLE_ABOVE_PCT` | `15` | ... above this counts as working (wakes the sampler at once) |
| `NVSTATS_REDACT_ARGS` | `1` | mask secret-looking option values in HTTP responses (cards are already redacted at build time; this is a defensive second pass) |
| `NVSTATS_GPU_INDEX` | `0` | which GPU to report |
| `NVSTATS_GPU_BACKEND` | auto | `nvidia` or `amd` |

Verify:

```sh
systemctl --user status nvstats.service        # or: systemctl status nvstats-httpd.service
busctl --user call com.daevid.nvstats /com/daevid/nvstats com.daevid.nvstats.Sample Get
curl http://localhost:8039/health
```

GPU tools are optional: `amd-smi`/`nvidia-smi` are used when available (NVIDIA needs `nvidia-smi`; AMD works from sysfs alone but names the card from `amd-smi`).

## Sample rate

By default the daemon samples once a second. `NVSTATS_POLL_SECONDS` (or `./install.sh --poll SECONDS`) changes that, clamped to 0.25-10 s; set it in the env file and restart the service. At a faster rate only the cheap `gpu` and `sys` readings (sysfs and `/proc`) are re-read every sample. The expensive per-process GPU scan, LLM detection and `ollama ps` still run at most once a second, so `tasks` and `ollama_models` repeat their previous values in between. `seq` and `ts` still advance on every sample. Measured on a Strix Halo box a full sample is about 50 ms of CPU, so 0.5 s adds only a few percent of one core. Hardware sensors such as temperature and power typically refresh every few hundred ms, so going below 0.25 s would add nothing.

### Idle mode (on by default)

A host whose GPU sits quiet most of the day should not sample at full rate for nothing. After `NVSTATS_IDLE_AFTER_SECONDS` (120 s by default) of the GPU staying quiet — utilisation at or below `NVSTATS_IDLE_BELOW_PCT` (5), CPU load does not count and neither does a model server sitting loaded-but-idle — the sample rate drops to a trickle (`NVSTATS_IDLE_SECONDS`, 10 s). The first sample above `NVSTATS_IDLE_ABOVE_PCT` (15) snaps it back to the normal rate, so a job that starts shows up within one trickle interval. The band between the two thresholds holds the current state (hysteresis), so a card hovering around the thresholds cannot make the rate chatter. Utilisation that cannot be read counts as busy: a GPU we cannot read might be the busy one, and a flaky read then degrades to the classic always-fast behaviour instead of stranding the sampler in the trickle. `NVSTATS_IDLE_SECONDS=0` turns the whole thing off. The state is visible in the log (`GPU quiet: samples slowing to every 10s` / `GPU active: samples back to every 1s`) and via the `idle` flag on the `Sampler`.

## Optional cross-user GPU process data

The daemon can read per-process GPU engine/memory details only for processes owned by the daemon user unless its interpreter has `CAP_SYS_PTRACE`. This is optional; GPU-wide and system-wide telemetry still works without it. To grant the capability only to a dedicated Python copy, follow the cross-user GPU stats instructions in the [knvtop documentation](https://github.com/DAE51D/knvtop#cross-user-gpu-stats-per-process-gpuvram-showing-na). Do not set the capability on the system-wide Python interpreter.

## Development checks

```sh
python3 -m py_compile service/*.py backend/*.py
python3 -m unittest discover -s tests
bash -n install.sh
dbus-run-session -- python3 scripts/smoke_dbus.py
```

The D-Bus service has full access as the installing user and includes process-control methods; install it only if you trust this code. The HTTP API is read-only and off by default in user mode; it binds to loopback unless you choose otherwise. Before exposing it to a network, set `NVSTATS_TOKEN`: samples include process names and command lines (secret-looking option values are masked, but that is a best-effort filter, not a guarantee).

## Shared look (for client authors)

All the nvtop clients use the same order and colors so they read as one family. Order: GPU, GTT (memory), Temp, Power, CPU, NPU (only on hosts that report one), then system RAM, which is a gauge but not a graph line.

| Series | Color |
| --- | --- |
| GPU | `#4d9fff` |
| GTT / memory | `#e8c33a` |
| Temp | `#b07fe8` |
| Power | `#3ddc84` |
| CPU | `#ff8c42` |
| NPU | `#ec60a0` |
| System RAM | `#89929c` |

LLM engine cards: llama.cpp `#4d9fff`, Ollama `#e8c33a`, vLLM `#b07fe8`, SGLang `#3ddc84`, TGI `#ff8c42`, FastFlowLM (NPU) `#ec60a0`, Lemonade `#d8e34b`, other catch-all `#9aa0a6`. Clients render any unknown engine key with the same grey generic card, so a future engine never needs a client release. NPU elements are drawn only when `npu` is present in the sample, and show N/A when it is present but unreadable.

## Other nvtop

I've leveraged this backend to display the same `nvtop` data in these projects:

- [Vobot nvtop](https://github.com/DAE51D/vobot-apps/tree/main/nvtop)
- [KDE knvtop](https://github.com/DAE51D/knvtop)
- [Openchamber onvtop](https://github.com/DAE51D/openchamber-onvtop)

So if you have this one service running those others will connect to it.
I encourage you to write other "clients" to this backend as well.