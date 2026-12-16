"""Transport-independent core of nvstats-service.

The Sampler polls (once a second by default, NVSTATS_POLL_SECONDS to change)
in a background thread and publishes an immutable sample. The D-Bus and HTTP front-ends (service/) only read from it,
so neither needs the other's dependencies (HTTP needs no dbus/GLib).

Idle mode (on by default) lets a host whose GPU sits quiet most of the day rest:
the sample rate drops to a trickle (NVSTATS_IDLE_SECONDS, 10 s by default) after
a quiet period and snaps back to the normal rate on the first active sample.
NVSTATS_IDLE_SECONDS=0 turns the whole thing off.

Sample schema (version 2). Meta: schema, host, seq, ts, version, git_commit.
Payload: gpu, npu, sys, tasks (the unified task-card array -- one card per
process, LLM and GPU alike, see nvstats_tasks.py), ollama_models (the Ollama
model inventory, not processes) (+ current_user, can_kill_all when the Sampler
was built with detect_kill=True). Two views:

* full    -- everything above (cards are redacted at build time; the view's
             redaction pass is a defensive no-op).
* minimal -- meta + gpu/npu/sys.cpu + the top few tasks trimmed to the keys a
             small display needs (no argv, no cmdline, no flags).
"""

import logging
import os
import socket
import subprocess
import threading
import time

from nvstats_gpu import gpu_sample
from nvstats_npu import NpuSampler
from nvstats_poll import gpu_proc_sample, llm_sample, ollama_ps, sys_sample

VERSION = "2.0.0"
SCHEMA = 2
# Stamped by install.sh from `git rev-parse --short HEAD` (-dirty suffix when
# the tree differs from HEAD), so clients can show what is actually running.
GIT_COMMIT = "unknown"

POLL_SECONDS = 1.0  # default sample interval (NVSTATS_POLL_SECONDS overrides)
POLL_MIN_SECONDS = 0.25
POLL_MAX_SECONDS = 10.0
# The heavy parts (per-process GPU scan, LLM detection, `ollama ps`) are never
# refreshed faster than this, however short the sample interval is; between
# refreshes a sample reuses the previous scan pair (tasks are rebuilt from
# the cached outputs, so the cached pair holds the raw scan results, not
# finished cards). Only gpu and sys (cheap sysfs / /proc reads) run at the
# full sample rate.
SLOW_SECONDS = 1.0
# Idle mode: trickle interval and the hysteresis band around it. At or below
# IDLE_BELOW_PCT counts as quiet, above IDLE_ABOVE_PCT counts as working, and
# the band in between holds the current state so a hovering card cannot make
# the rate chatter. Quiet for IDLE_AFTER_SECONDS at once -> trickle; waking is
# immediate. NVSTATS_IDLE_SECONDS sets the trickle and 0 disables the mode.
IDLE_SECONDS = 10.0
IDLE_BELOW_PCT = 5.0
IDLE_ABOVE_PCT = 15.0
IDLE_AFTER_SECONDS = 120.0
MINIMAL_PROCS = 5

log = logging.getLogger("nvstats")


def _current_user():
    try:
        import pwd

        return pwd.getpwuid(os.getuid()).pw_name
    except (KeyError, ImportError):
        return os.environ.get("USER", "")


def _can_kill_all():
    """Passwordless sudo lets Kill reach other users' processes."""
    try:
        r = subprocess.run(["sudo", "-n", "true"], capture_output=True, timeout=5)
        return r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def poll_seconds_from_env(env=None):
    """Sample interval from NVSTATS_POLL_SECONDS, clamped to 0.25-10 s.
    Unset, empty or unparsable values fall back to the 1 s default."""
    raw = (os.environ if env is None else env).get("NVSTATS_POLL_SECONDS", "").strip()
    if not raw:
        return POLL_SECONDS
    try:
        value = float(raw)
    except ValueError:
        log.warning("ignoring NVSTATS_POLL_SECONDS=%r (not a number)", raw)
        return POLL_SECONDS
    if not value == value:  # NaN
        return POLL_SECONDS
    return max(POLL_MIN_SECONDS, min(POLL_MAX_SECONDS, value))


class IdlePolicy:
    """Decides the sample rate from recent GPU activity.

    Hysteresis keeps a card hovering between the thresholds from making the
    rate chatter: at or below ``below`` counts as quiet, above ``above`` counts
    as working, and the band in between holds the current state. Going idle
    needs ``after`` seconds of continuous quiet; waking is immediate, so a job
    that starts shows up within one trickle interval. Utilisation we cannot
    read counts as busy — a GPU we cannot read might be the busy one, and a
    flaky read then degrades to the classic always-fast behaviour instead of
    stranding the sampler in the trickle."""

    def __init__(self, poll_seconds, idle_seconds, below_pct, above_pct, after_seconds):
        self.poll = poll_seconds
        self.idle_seconds = idle_seconds
        self.below = below_pct
        self.above = above_pct
        self.after = after_seconds
        self.quiet_since = None
        self.idle = False

    def update(self, now, util):
        """Feed one reading (0-100, or None when unreadable); returns the
        interval to wait before the next sample."""
        if util is None:
            self.idle = False
            self.quiet_since = None
            return self.poll
        if util > self.above:
            self.idle = False
            self.quiet_since = None
        elif util <= self.below:
            if self.quiet_since is None:
                self.quiet_since = now
            if now - self.quiet_since >= self.after:
                self.idle = True
        # between below and above: hysteresis band, hold the current state
        return self.idle_seconds if self.idle else self.poll

    def interval(self):
        """The interval for the current state without feeding a new reading
        (used when a sample failed): whatever the state calls for."""
        return self.idle_seconds if self.idle else self.poll


def idle_policy_from_env(poll_seconds, env=None):
    """IdlePolicy from the NVSTATS_IDLE_* environment, or None when idle mode
    is off (NVSTATS_IDLE_SECONDS=0). Unset values take the IDLE_* defaults
    above; garbage is ignored with a warning, like NVSTATS_POLL_SECONDS."""
    env = os.environ if env is None else env

    def num(key, default):
        raw = (env.get(key) or "").strip()
        if not raw:
            return default
        try:
            value = float(raw)
        except ValueError:
            log.warning("ignoring %s=%r (not a number)", key, raw)
            return default
        if value != value:  # NaN
            return default
        return value

    seconds = num("NVSTATS_IDLE_SECONDS", IDLE_SECONDS)
    if seconds <= 0:
        return None
    below = max(0.0, min(100.0, num("NVSTATS_IDLE_BELOW_PCT", IDLE_BELOW_PCT)))
    above = max(below + 1.0, min(100.0, num("NVSTATS_IDLE_ABOVE_PCT", IDLE_ABOVE_PCT)))
    after = max(0.0, num("NVSTATS_IDLE_AFTER_SECONDS", IDLE_AFTER_SECONDS))
    return IdlePolicy(poll_seconds, max(1.0, min(300.0, seconds)), below, above, after)


def _activity_of(sample):
    """The utilisation (0-100) the idle decision keys off: the busiest of GPU
    and NPU, or None when neither reports a number."""
    readings = []
    gpu = (sample.get("gpu") or {}).get("util")
    if isinstance(gpu, (int, float)):
        readings.append(float(gpu))
    npu_util = (sample.get("npu") or {}).get("util")
    if isinstance(npu_util, (int, float)):
        readings.append(float(npu_util))
    return max(readings) if readings else None


class Sampler:
    def __init__(self, detect_kill=False, poll_seconds=None):
        self._detect_kill = detect_kill
        self._poll = poll_seconds_from_env() if poll_seconds is None else poll_seconds
        self._idle_policy = idle_policy_from_env(self._poll)
        self._slow = None  # (llm, procs) from the last heavy refresh
        self._slow_at = 0.0
        self._cond = threading.Condition()
        self._latest = None
        self._seq = 0
        self._stop = threading.Event()
        self._thread = None
        self._host = socket.gethostname()
        self._npu = NpuSampler()

    def start(self):
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread:
            self._thread.join(timeout=3)
            self._thread = None
        self._stop.clear()

    def _sample_once(self, extra):
        # Local import: nvstats_tasks imports the redaction helpers from this
        # module at import time, so a top-level import here would be circular.
        from nvstats_tasks import build_tasks

        now = time.monotonic()
        gpu = gpu_sample()
        # NPU: None on hosts without one (clients then draw nothing). NPU
        # processes join the proc list, marked type ["npu"]; build_tasks
        # merges them with the LLM scan, so an NPU-backed LLM card (FastFlowLM)
        # picks its numbers from there via the merge.
        try:
            npu, npu_procs = self._npu.sample()
        except Exception:
            log.exception("npu sampling failed")
            npu, npu_procs = None, []
        # Refresh the heavy data once per SLOW_SECONDS (or every sample when
        # polling slower than that). Half a tick of slack keeps timing jitter
        # from skipping a refresh.
        interval = max(SLOW_SECONDS, self._poll)
        if self._slow is None or now - self._slow_at >= interval - self._poll / 2:
            llm = llm_sample()
            ollama_models = ollama_ps() or []
            procs = gpu_proc_sample(gpu.get("uuid"), gpu.get("backend"))
            self._slow, self._slow_at = (llm, procs, ollama_models), now
        llm, procs, ollama_models = self._slow
        if npu_procs:
            procs = list(procs) + npu_procs
        return {
            "gpu": gpu,
            "npu": npu,
            "sys": sys_sample(),
            "tasks": build_tasks(llm, procs),
            "ollama_models": ollama_models,
            **extra,
        }

    def _poll_loop(self):
        extra = {}
        if self._detect_kill:
            # Same-user processes are always killable; anything else needs
            # passwordless sudo, detected once at startup.
            extra = {"current_user": _current_user(), "can_kill_all": _can_kill_all()}
            log.info("can_kill_all=%s", extra["can_kill_all"])
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                sample = self._sample_once(extra)
            except Exception:
                log.exception("sampling failed")
                sample = None
            if sample is not None:
                with self._cond:
                    self._seq += 1
                    sample.update(
                        schema=SCHEMA,
                        host=self._host,
                        seq=self._seq,
                        ts=time.time(),
                        version=VERSION,
                        git_commit=GIT_COMMIT,
                    )
                    self._latest = sample
                    self._cond.notify_all()
            interval = self._poll
            if self._idle_policy is not None:
                if sample is not None:
                    was_idle = self._idle_policy.idle
                    interval = self._idle_policy.update(
                        time.monotonic(), _activity_of(sample)
                    )
                    if self._idle_policy.idle != was_idle:
                        if self._idle_policy.idle:
                            log.info(
                                "GPU quiet: samples slowing to every %gs",
                                self._idle_policy.idle_seconds,
                            )
                        else:
                            log.info(
                                "GPU active: samples back to every %gs", self._poll
                            )
                else:
                    interval = self._idle_policy.interval()
            self._stop.wait(max(0.0, interval - (time.monotonic() - started)))

    @property
    def idle(self):
        """True while the poll loop is in its slow trickle (idle mode off ->
        always False)."""
        return self._idle_policy is not None and self._idle_policy.idle

    def latest(self):
        """The newest published sample (never mutated afterwards), or None
        before the first poll completes."""
        with self._cond:
            return self._latest

    def wait_newer(self, seq, timeout):
        """Block until a sample newer than seq exists; None on timeout."""
        with self._cond:
            self._cond.wait_for(
                lambda: (
                    (self._latest is not None and self._latest["seq"] > seq)
                    or self._stop.is_set()
                ),
                timeout,
            )
            if self._latest is not None and self._latest["seq"] > seq:
                return self._latest
            return None


# --- redaction ---------------------------------------------------------------

# Owner-supplied keyword list (v2.0.0): a flag or value carrying any of these
# as a case-insensitive substring is treated as a secret. Deliberately a
# superset of the old v1.x pattern (key|token|secret|passw|auth|credential)
# and deliberately low-effort -- a person on their own LAN, miss-some-and-add-
# later is the accepted trade. Adding a keyword here widens redaction
# everywhere at once (redact_argv and redact_card both read it).
SECRET_KEYWORDS = (
    "user",
    "password",
    "token",
    "jwt",
    "key",
    "api",
    "secret",
    "credential",
    "auth",
    "passw",
)

MASK = "***"


def is_secret(name):
    """True when a flag name (or a value) carries a SECRET_KEYWORDS substring,
    case-insensitively. Public because the task-card builder applies the same
    check to flag names; keep it free of view-specific behavior."""
    lowered = name.lower()
    return any(word in lowered for word in SECRET_KEYWORDS)


def redact_value(v):
    """Mask a free-standing value (a flag's value, an identity field) when it
    carries a secret keyword; non-strings and clean values pass through."""
    if not isinstance(v, str):
        return v
    return MASK if is_secret(v) else v


def redact_argv(argv):
    """Mask the value of options that look like they carry a secret
    (--api-key X, --token=X, ...), and any positional/inline value that
    itself carries a secret keyword (--alias auth-token=abc, a bare
    path containing "key"). Everything else stays readable."""
    out, mask_next = [], False
    for a in argv:
        if mask_next and not a.startswith("-"):
            out.append(MASK)
            mask_next = False
            continue
        mask_next = False
        if a.startswith("-"):
            name, eq, inline = a.partition("=")
            if is_secret(name):
                if eq:
                    out.append(name + "=" + MASK)
                else:
                    out.append(a)
                    mask_next = True
                continue
            # An option whose VALUE carries a secret keyword (--alias
            # auth-token=abc): mask the inline value even though the option
            # name itself is clean.
            if eq and is_secret(inline):
                out.append(name + "=" + MASK)
                continue
        else:
            # A positional value (or the value after a masked option) that
            # carries a secret keyword is masked too.
            if is_secret(a):
                out.append(MASK)
                continue
        out.append(a)
    return out


# --- views ------------------------------------------------------------------

META_KEYS = ("schema", "host", "seq", "ts", "version", "git_commit")


def view_full(sample, redact=False):
    if not redact:
        return sample
    # Local import: nvstats_tasks imports the redaction helpers from this
    # module at import time, so a top-level import here would be circular.
    from nvstats_tasks import redact_card

    # Cards are redacted at build time (build_tasks -> redact_card), so this
    # defensive pass is a no-op on real samples -- and on the *** mask, since
    # redact_card is idempotent. It only matters for a card that somehow
    # arrives unredacted.
    out = dict(sample)
    out["tasks"] = [redact_card(c) for c in sample["tasks"]]
    return out


def view_minimal(sample, redact=True, max_procs=MINIMAL_PROCS):
    # The `redact` parameter is accepted for API compatibility but changes
    # nothing: the trimmed cards carry no argv/cmdline/flags at all, so there
    # is no secret to mask (build_tasks redacts the full cards upstream).
    # NPU tasks often report no memory, so rank them in their own list or
    # they would never make the cut; two slots are reserved for them.
    ranked = sorted(
        sample["tasks"], key=lambda c: c["gpu"]["vram_kb"] or 0, reverse=True
    )
    npu_ranked = [c for c in ranked if "npu" in c["gpu"]["types"]]
    gpu_ranked = [c for c in ranked if c not in npu_ranked]
    keep_npu = npu_ranked[: min(2, max_procs)]
    tasks = gpu_ranked[: max_procs - len(keep_npu)] + keep_npu
    out = {k: sample[k] for k in META_KEYS}
    out["gpu"] = sample["gpu"]
    if sample.get("npu") is not None:
        out["npu"] = sample["npu"]
    out["sys"] = {"cpu": (sample.get("sys") or {}).get("cpu")}
    out["tasks"] = [_minimal_task(c) for c in tasks]
    return out


def _minimal_task(card):
    """The trimmed card for the minimal view: exactly the keys a small
    display needs, nested groups preserved."""
    return {
        "pid": card["pid"],
        "process": {
            "name": card["process"]["name"],
            "user": card["process"]["user"],
            "cpu_pct": card["process"]["cpu_pct"],
        },
        "gpu": {
            "pct": card["gpu"]["pct"],
            "vram_kb": card["gpu"]["vram_kb"],
            "types": card["gpu"]["types"],
        },
        "task": {
            "category": card["task"]["category"],
            "title": card["task"]["title"],
        },
        "style": {"color": card["style"]["color"]},
    }
