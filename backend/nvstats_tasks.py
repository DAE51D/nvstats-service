"""Task-card builder: merges the LLM scan and the GPU scan into schema v2 cards.

Pure module -- it imports nothing from the rest of the daemon and touches no
files. Callers pass the already-collected outputs of ``llm_sample()`` (dict
of engine key -> flat entry list) and ``gpu_proc_sample()`` (list of process
entries); ``build_tasks()`` returns the merged, sorted card list:

    [
      {
        "pid": int,
        "process": {name, user, unit, cmdline, cmdline_summary, argv, rss_kb, threads, cpu_pct},
        "gpu":     {pct, vram_kb, types},
        "task":    {category, engine, title, model, backend, port, alias, flags},
        "style":   {color},
      },
      ...
    ]

The daemon decides everything here -- which processes are cards (a bare
``ollama serve`` is not), their category, their resolved ``title``, their
pinned ``color`` and their parsed runtime ``flags`` -- so clients are
agnostic renderers that hold no classification, filtering or title logic.

Secrets are masked on the way out: ``build_tasks`` runs every finished card
through ``redact_card``, so no consumer ever sees a cleartext secret.
"""

import os

from nvstats_core import MASK, is_secret, redact_argv, redact_value


def _is_negative_number(s):
    """True for a leading-dash token that is actually a negative number
    (``-1``, ``-0.5``), not the next option. Used by parse_flags so
    ``-ngl -1`` keeps its value instead of treating ``-1`` as a flag."""
    if not s.startswith("-") or len(s) < 2:
        return False
    try:
        float(s)
        return True
    except ValueError:
        return False


# Cap for the card's one-line command summary (see cmdline_summary).
_CMDLINE_SUMMARY_CAP = 60


def cmdline_summary(argv):
    """A short, display-only one-liner of a process's command line for the
    task card: the executable's basename plus its first real (non-flag)
    argument, capped at ``_CMDLINE_SUMMARY_CAP`` chars with an ellipsis.

    The full argv is still carried in ``process.argv`` / ``process.cmdline``
    over D-Bus for tools that want it; this is only what the card paints, so
    an agent harness whose argv is a wall of MCP tool names and settings JSON
    does not flood the widget. The first non-flag token is usually the model
    path / config the process was launched with. Flags (leading ``-``) and
    their values are skipped; a token that is itself a flag is never taken as
    the summary argument.

    Returns "" for an empty argv. Never raises -- a malformed argv degrades to
    whatever tokens are present."""
    argv = [str(a) for a in (argv or []) if a]
    if not argv:
        return ""
    exe = os.path.basename(argv[0]) or argv[0]
    # First non-flag token after the executable. Skip anything starting with
    # "-" (a flag or a negative number) so we land on the real argument.
    arg = next((a for a in argv[1:] if not a.startswith("-")), None)
    summary = f"{exe} {arg}" if arg else exe
    if len(summary) > _CMDLINE_SUMMARY_CAP:
        summary = summary[: _CMDLINE_SUMMARY_CAP - 1] + "…"
    return summary


# Per-engine pinned colors and human labels. Unknown engine keys fall back to
# "other" (gray + "Other AI"); a plain GPU task (no engine) gets color None so
# each client uses its own theme default.
ENGINE_COLORS = {
    "llama": "#4d9fff",
    "ollama": "#e8c33a",
    "vllm": "#b07fe8",
    "sglang": "#3ddc84",
    "tgi": "#ff8c42",
    "flm": "#ec60a0",
    "lemonade": "#d8e34b",
    "other": "#9aa0a6",
}

ENGINE_LABELS = {
    "llama": "llama.cpp",
    "ollama": "Ollama",
    "vllm": "vLLM",
    "sglang": "SGLang",
    "tgi": "Hugging Face TGI",
    "flm": "FastFlowLM",
    "lemonade": "Lemonade",
    "other": "Other AI",
}

# Alternate spellings -> canonical flag key. `-m` and `--model` both
# canonicalize to `model`; a flag with no entry keeps its literal argv
# spelling (dashes stripped).
FLAG_ALIASES = {
    "-m": "model",
    "--model": "model",
    "-c": "ctx-size",
    "--ctx-size": "ctx-size",
    "-np": "parallel",
    "--parallel": "parallel",
    "-ngl": "n-gpu-layers",
    "--n-gpu-layers": "n-gpu-layers",
    "--gpu-layers": "n-gpu-layers",
    "--ctx-len": "ctx-size",
}

# Flags whose value is an identity field (model/backend/port/alias). They are
# lifted into named task fields, so they never appear in `flags` too -- one
# source of truth per value.
IDENTITY_FLAGS = {
    "model",
    "port",
    "alias",
    "backend",
    "engine-bin",
    "model-path",
    "model-id",
}

# Agent-harness (Claude Code & friends) options that are NOT model-serving
# runtime knobs. No LLM server (llama.cpp / ollama / vLLM / SGLang / TGI /
# Lemonade) uses these; they only show up when an agent harness is itself the
# monitored process, and they flood the card (`--settings` alone is a 180+ char
# JSON blob, `--allowedTools` a long comma list). Dropped from `flags` so the
# card stays about the model, not the harness's plumbing. The full argv still
# rides over D-Bus in `process.argv`, so nothing is lost -- only the card
# display. Keys are the canonical (dash-stripped) spelling parse_flags produces.
HARNESS_FLAGS = {
    "settings",
    "allowedTools",
    "disallowedTools",
    "permission-mode",
    "input-format",
    "output-format",
    "effort",
    "plugin-dir",
    "setting-sources",
    "allow-dangerously-skip-permissions",
}

# Per-engine bracket component, in title-precedence order after alias.
_COMPONENT_KEY = {
    "lemonade": "backend",  # Lemonade titles its backend, not a model file
}


def parse_flags(argv):
    """Flat {flag: value} dict of the server's runtime knobs, parsed from argv.

    Walks argv like onvtop's displayFlags did (this logic moves client-side ->
    daemon): skips argv[0], canonicalizes known spellings (``-m`` -> ``model``,
    ``-c`` -> ``ctx-size``, ``-np`` -> ``parallel``, ``-ngl`` ->
    ``n-gpu-layers``), keeps every other flag's literal argv spelling with the
    leading dashes stripped. Values are strings exactly as argv presents them.
    Flags whose canonical key is an identity flag are dropped here -- the card
    builder lifts those into named task fields, never duplicated. Agent-harness
    options (HARNESS_FLAGS: --settings, --allowedTools, ...) are dropped too --
    they are plumbing, not model knobs, and would flood the card.
    """
    flags = {}
    i = 1
    argv = list(argv or [])
    while i < len(argv):
        tok = argv[i]
        if not tok.startswith("-"):
            i += 1
            continue
        name, eq, inline = tok.partition("=")
        key = FLAG_ALIASES.get(name, name.lstrip("-"))
        if eq:
            value = inline
        elif i + 1 < len(argv) and (
            not argv[i + 1].startswith("-")
            # A leading "-" that is part of a negative number (-ngl -1) is a
            # value, not the next option.
            or _is_negative_number(argv[i + 1])
        ):
            value = argv[i + 1]
            i += 1
        else:
            value = None
        if key not in IDENTITY_FLAGS and key not in HARNESS_FLAGS:
            flags[key] = value
        i += 1
    return flags


def resolve_title(engine, ident, name):
    """The daemon-resolved display string -- the ENTIRE card header; clients
    render it verbatim.

    Precedence ``alias -> model/backend -> name``; a component joins the
    engine's human label as ``Label [x]`` (``llama.cpp [m.gguf]``,
    ``Lemonade [lemond]``). A plain GPU task (engine None) is just the name.
    A component-less known engine is also just the name -- the bare label
    ("llama.cpp") carries no information the name does not. An unknown engine
    falls back to its raw key, so a future engine shows up instead of going
    missing.
    """
    ident = ident or {}
    alias = ident.get("alias")
    if alias:
        return alias
    component = ident.get(_COMPONENT_KEY.get(engine, "model")) or ident.get("backend")
    if engine is None:
        return name or "?"
    if component:
        return f"{ENGINE_LABELS.get(engine, engine)} [{component}]"
    return name or ENGINE_LABELS.get(engine, engine or "?")


def _is_bare_ollama(entry):
    """True for the bare `ollama serve` daemon: no loaded model and no port.
    It is infrastructure, not a task; its loaded models ride in the separate
    `ollama_models` inventory. (`_is_ollama_owned` llama-server children are
    already suppressed upstream in llm_sample -- not repeated here.)"""
    return (
        entry.get("engine") == "ollama"
        and not entry.get("model")
        and not entry.get("port")
    )


def _identity(entry):
    """The client-special-cased task fields, null when absent."""
    return {
        "model": entry.get("model"),
        "backend": entry.get("backend"),
        "port": entry.get("port"),
        "alias": entry.get("alias"),
    }


def _from_llm_entry(entry):
    gpu = {
        "pct": entry.get("gpu_pct"),
        "vram_kb": entry.get("vram_kb"),
        "types": entry.get("type") or [],
    }
    process = {
        "name": entry.get("name"),
        "user": entry.get("user"),
        "unit": entry.get("unit"),
        "cmdline": entry.get("cmdline", ""),
        "cmdline_summary": cmdline_summary(entry.get("argv") or []),
        "argv": entry.get("argv") or [],
        "rss_kb": entry.get("rss_kb"),
        "threads": entry.get("threads"),
        "cpu_pct": entry.get("cpu_pct"),
    }
    engine = entry.get("engine")
    ident = _identity(entry)
    return {
        "pid": entry["pid"],
        "process": process,
        "gpu": gpu,
        "task": {
            "category": "llm",
            "engine": engine,
            "title": resolve_title(engine, ident, entry.get("name")),
            **ident,
            "flags": parse_flags(entry.get("argv") or []),
        },
        "style": {"color": ENGINE_COLORS.get(engine, ENGINE_COLORS["other"])},
    }


def _from_gpu_entry(proc):
    process = {
        "name": proc.get("name"),
        "user": proc.get("user"),
        "unit": proc.get("unit"),
        "cmdline": proc.get("cmdline", ""),
        "cmdline_summary": cmdline_summary(proc.get("argv") or []),
        "argv": proc.get("argv") or [],
        "rss_kb": proc.get("rss_kb"),
        # gpu_procs entries carry cpu_pct (the _proc_entry shape); threads
        # only exist on LLM entries, so the merge keeps the LLM value.
        "cpu_pct": proc.get("cpu_pct"),
    }
    return {
        "pid": proc["pid"],
        "process": process,
        "gpu": {
            "pct": proc.get("gpu_pct"),
            "vram_kb": proc.get("vram_kb"),
            "types": proc.get("type") or [],
        },
        "task": {
            "category": "gpu",
            "engine": None,
            "title": proc.get("name") or "?",
            "model": None,
            "backend": None,
            "port": None,
            "alias": None,
            "flags": {},
        },
        "style": {"color": None},
    }


def build_tasks(llm, procs):
    """Merged, sorted task-card list from the two scan outputs (daemon rule
    1-6 of the schema v2 design). Merge by pid: the LLM entry wins for the
    `task` and `style` groups; `process`/`gpu` come from the GPU scan when
    present (it has the fdinfo numbers), else from the LLM entry. Order:
    llm category first, gpu category second, each vram desc (null last),
    stable -- clients never re-sort."""
    cards = {}  # pid -> card, llm first so the merge keeps LLM task fields
    excluded_pids = set()  # bare ollama serve pids: never become cards
    for engine, entries in (llm or {}).items():
        for entry in entries:
            if entry.get("engine") is None:
                entry = dict(entry, engine=engine)
            if _is_bare_ollama(entry):
                excluded_pids.add(entry["pid"])
                continue
            pid = entry["pid"]
            if pid in cards:
                # A pid appearing under two engine keys keeps the first
                # (dict iteration order), matching single-scan reality.
                continue
            cards[pid] = _from_llm_entry(entry)
    # Coalesce duplicate GPU-scan rows for the same pid BEFORE the merge: the
    # sampler appends NPU rows after GPU rows, so a pid using both devices can
    # appear twice in `procs`. Each measurement merges independently so no
    # reading is lost: device types are unioned, vram keeps the higher, and
    # utilization keeps the non-null reading (a row with a missing reading
    # never discards the only available one).
    gpu_by_pid = {}
    for proc in procs or []:
        pid = proc["pid"]
        if pid in excluded_pids:
            continue
        existing = gpu_by_pid.get(pid)
        if existing is None:
            gpu_by_pid[pid] = proc
        else:
            # Union the device types.
            types = list(existing.get("type") or [])
            types += [t for t in (proc.get("type") or []) if t not in types]
            merged = dict(existing)
            merged["type"] = types
            # vram: keep the higher reading.
            if (proc.get("vram_kb") or 0) > (existing.get("vram_kb") or 0):
                merged["vram_kb"] = proc["vram_kb"]
            # utilization: keep the non-null reading, independent of vram, so a
            # higher-vram row with a missing/zero reading cannot discard the
            # only available (or an active device's) utilization.
            if existing.get("gpu_pct") is None and proc.get("gpu_pct") is not None:
                merged["gpu_pct"] = proc["gpu_pct"]
            gpu_by_pid[pid] = merged
    procs = list(gpu_by_pid.values())
    by_pid = {p["pid"]: p for p in procs}
    for pid, card in cards.items():
        proc = by_pid.get(pid)
        if proc is None:
            continue
        gpu_card = _from_gpu_entry(proc)
        # The GPU scan's process group wins where it has data; keys the GPU
        # scan does not carry (threads) keep the LLM entry's value. An empty
        # cmdline_summary from the GPU side (no argv there) must not clobber a
        # good summary the LLM entry already computed -- both scans read the
        # same /proc/<pid>, so they normally agree anyway.
        card["process"].update(
            {
                k: v
                for k, v in gpu_card["process"].items()
                if v is not None and not (k == "cmdline_summary" and v == "")
            }
        )
        # Keep a device type the LLM scan asserted (flm -> "npu") even if the
        # GPU scan reports the pid under a different type.
        merged_types = list(gpu_card["gpu"]["types"])
        merged_types += [t for t in card["gpu"]["types"] if t not in merged_types]
        card["gpu"] = dict(gpu_card["gpu"], types=merged_types)
    for proc in procs:
        if proc["pid"] not in cards:
            cards[proc["pid"]] = _from_gpu_entry(proc)

    result = []
    for category in ("llm", "gpu"):
        group = [c for c in cards.values() if c["task"]["category"] == category]
        # Stable sort: null vram last, then vram desc, insertion order for ties.
        group.sort(
            key=lambda c: (
                c["gpu"]["vram_kb"] if c["gpu"]["vram_kb"] is not None else -1
            ),
            reverse=True,
        )
        result.extend(group)

    # Redaction is applied at the END of construction (see redact_card below)
    # so no consumer -- the HTTP full view, D-Bus or a minimal view -- ever
    # receives a cleartext secret.
    return [redact_card(c) for c in result]


def redact_card(card):
    """Secret-masked copy of a card: `task.flags` values, the identity fields,
    `process.argv` (element-wise) and `process.cmdline` (rebuilt by joining
    the redacted argv).

    The keyword list and the mask live in nvstats_core (redact_argv /
    redact_value); this only decides which card fields get them. The input card
    is never mutated.
    """
    out = dict(card)
    task = dict(card["task"])
    # A flag's NAME decides whether its value is a secret: a keyword in the
    # name masks the value, whatever the value was. A valueless flag
    # (`--flash-attn`) carries None, which holds no secret, so it stays None.
    task["flags"] = {
        k: (MASK if is_secret(k) else v)
        for k, v in (card["task"].get("flags") or {}).items()
    }
    # Identity fields run the same keyword check on the value itself: a model
    # path carrying `key` is masked, an ordinary path is not.
    for field in ("model", "backend", "port", "alias"):
        task[field] = redact_value(task.get(field))
    # The title was resolved from the raw identity fields at build time, so a
    # keyword-bearing model/alias would still show through it. Re-resolve from
    # the masked fields (idempotent; a plain GPU task resolves to its name).
    task["title"] = resolve_title(task.get("engine"), task, card["process"].get("name"))
    out["task"] = task
    process = dict(card["process"])
    # Rebuilt from the redacted argv so the two can never disagree and no
    # cleartext survives in one of them.
    redacted_argv = redact_argv(card["process"].get("argv") or [])
    process["argv"] = redacted_argv
    process["cmdline"] = " ".join(redacted_argv)
    # The summary is rebuilt from the REDACTED argv too: its first non-flag
    # argument could be a secret-bearing path, and the build-time summary was
    # computed from the raw argv. Rebuilding keeps the card's one-liner as
    # secret-free as the rest of the card.
    process["cmdline_summary"] = cmdline_summary(redacted_argv)
    out["process"] = process
    return out
