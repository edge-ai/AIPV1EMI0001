#!/usr/bin/env python3
"""Compare DeepStream tracker configurations on one station: cost under load, and the count each one produces.

Every trial runs the same YOLO26n pipeline with one line-crossing counter per camera and changes only the tracker
configuration the AIP activates. An arm is installed by writing its YAML into the AIP's CUDA tracker slot, which the
callback copies to the active tracker file when a pipeline starts; the harness then reads the active file back from
the running pipeline and rejects the trial if it is not the arm it meant to measure. The original files are backed
up first and restored when the command ends, including after an error or a hang-up.

    python3 tools/tracking.py arms
    python3 tools/tracking.py preflight --api http://localhost:8003 --aip AIPV1EMI0001 --aip-dir AIP_DIR
    python3 tools/tracking.py load  --api http://localhost:8003 --aip AIPV1EMI0001 --aip-dir AIP_DIR \
        --device ex5-orin-nx-16gb-maxn --rtsp-template 'rtsp://VCAM:PORT/trk{index:02d}' --n 1,7 --out tracking.jsonl
    python3 tools/tracking.py count ... --media-file sample_720p.mp4 --out tracking.jsonl
    python3 tools/tracking.py summarize tracking.jsonl
    python3 tools/tracking.py publish tracking.jsonl > doc/benchmarks/tracking/ex5.jsonl
    python3 tools/tracking.py chart doc/benchmarks/tracking/ex5.jsonl --cameras 4 > doc/benchmarks/tracking/ex5.svg
    python3 tools/tracking.py restore --aip-dir AIP_DIR --out tracking.jsonl
    python3 tools/tracking.py cleanup --api http://localhost:8003 --ledger tracking.jsonl.owned.json

It reuses tools/capacity.py for the station API, the ownership ledger, sampling, tegrastats and teardown, so its
resources are named cap-<run>-... and `cleanup` here and there delete the same way. Plain stdlib, runs on the station.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capacity  # noqa: E402
from capacity import CapacityError  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
PROTOCOL = "tracking-v1"
MODEL = "yolo26"
VIDEO_CONTAINER = capacity.CONTAINERS[0]
DS_SAMPLES = "/opt/nvidia/deepstream/deepstream/samples/configs/deepstream-app"
DS_VERSION_FILE = "/opt/nvidia/deepstream/deepstream/version"
# The callback copies the CUDA slot to the active file at pipeline start; the PVA slot is never written.
CUDA_SLOT = "config_tracker_NvDCF_cuda.yml"
ACTIVE_SLOT = "config_tracker_NvDCF_perf.yml"
PVA_SLOT = "config_tracker_NvDCF_pva.yml"
INSTALLED_SLOTS = (CUDA_SLOT, ACTIVE_SLOT)
PIPELINE_AIP_ROOT = "/tmp/.aip"
PVA_POWER = Path("/sys/devices/platform/bus@0/13e00000.host1x/16000000.pva0/power")
INFERENCE_PATH = "/pipeline/{uuid}/inference"
CONNECT_SECONDS = 30
COUNT_TIMEOUT_SECONDS = 120
COUNT_PUSH_MS = 1000
WEBSOCKET_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

# One counting line across both lanes of DeepStream's sample_720p clip, in source pixels. Vehicles are class 0.
LINE = {"label": "lane", "class_id": [0], "direction": [[800, 380], [800, 560]], "line": [[430, 470], [1250, 470]]}


@dataclass(frozen=True)
class Arm:
    key: str
    title: str
    tracker: str
    visual_backend: str | None
    origin: str
    path: str
    edit: tuple | None = None
    requested_backend: str = "cuda"

    @property
    def fallback_check(self):
        """The arm asks the callback for PVA and expects it to keep the installed CUDA configuration."""
        return self.requested_backend != "cuda"


ARMS = {arm.key: arm for arm in (
    Arm("A", "NvDCF, package default (CUDA)", "NvDCF", "cuda", "repo", "configs/config_tracker_NvDCF_perf.yml"),
    Arm("B", "NvDCF, PVA feature set on CUDA", "NvDCF", "cuda", "repo", "configs/config_tracker_NvDCF_pva.yml",
        edit=("vpiBackend4DcfTracker", "2", "1")),
    Arm("C", "NvDCF, PVA feature set on PVA", "NvDCF", "pva", "repo", "configs/config_tracker_NvDCF_pva.yml"),
    Arm("D", "NvSORT, DeepStream sample", "NvSORT", None, "deepstream", "config_tracker_NvSORT.yml"),
    Arm("E", "IOU, DeepStream sample", "IOU", None, "deepstream", "config_tracker_IOU.yml"),
    Arm("F", "NvDCF default with PVA requested", "NvDCF", "cuda", "repo", "configs/config_tracker_NvDCF_perf.yml",
        requested_backend="pva"),
)}
LOAD_ARMS = "A,B,C,D,E"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def edit_once(data, key, old, new):
    """Change one `key: old` line to `key: new`, refusing a file where that line is missing or repeated."""
    pattern = re.compile(rf"^(\s*{re.escape(key)}\s*:\s*){re.escape(old)}(\s*(?:#.*)?)$", re.MULTILINE)
    text, count = pattern.subn(rf"\g<1>{new}\g<2>", data.decode())
    if count != 1:
        raise CapacityError(f"expected exactly one '{key}: {old}' line, found {count}")
    return text.encode()


def read_deepstream(path, container=VIDEO_CONTAINER):
    """A DeepStream sample file from the host, or from the video container when the host has no DeepStream."""
    try:
        return Path(path).read_bytes()
    except OSError:
        pass
    try:
        result = subprocess.run(["docker", "exec", container, "cat", str(path)], capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as error:
        raise CapacityError(f"cannot read {path}: {error}") from error
    if result.returncode:
        raise CapacityError(f"cannot read {path} on the host or in the video container")
    return result.stdout


def arm_config(arm, *, repo=REPO, ds_samples=DS_SAMPLES, reader=read_deepstream):
    if arm.origin == "repo":
        data = (Path(repo) / arm.path).read_bytes()
    else:
        data = reader(Path(ds_samples) / arm.path)
    if arm.edit:
        data = edit_once(data, *arm.edit)
    return data


def arm_identity(arm, data):
    return {"title": arm.title, "tracker": arm.tracker, "visual_backend": arm.visual_backend,
            "requested_backend": arm.requested_backend, "config": Path(arm.path).name,
            "config_origin": arm.origin, "config_sha256": sha256(data),
            "edit": "=".join(arm.edit[::2]) if arm.edit else None}


def parse_arms(text, allowed=ARMS):
    keys = [key.strip().upper() for key in text.split(",") if key.strip()]
    unknown = [key for key in keys if key not in allowed]
    if unknown or not keys or len(set(keys)) != len(keys):
        raise CapacityError(f"arms must be distinct keys from {','.join(allowed)}; got {text!r}")
    return [allowed[key] for key in keys]


def schedule(arms, counts, repeats):
    """Every (attempt, n, arm), alternating the arm order between repeats so no arm always runs first."""
    order = []
    for attempt in range(1, repeats + 1):
        ordered = arms if attempt % 2 else list(reversed(arms))
        order += [(attempt, count, arm) for count in counts for arm in ordered]
    return order


# ---- Installing an arm in the AIP, and putting the originals back ----

class ConfigSlots:
    """The AIP's tracker files: backed up once, overwritten per arm in place, restored and verified at the end.

    Files are rewritten in place so their owner and mode stay what the station gave them. The backup lives next to the
    results file until the restore has been verified, so an interrupted run can be restored with `restore`.
    """

    def __init__(self, aip_dir, state_dir):
        self.configs = Path(aip_dir) / "configs"
        self.state = Path(state_dir)
        self.manifest = self.state / "originals.json"

    def save(self):
        if self.state.exists():
            raise CapacityError(f"{self.state} holds an unrestored backup; run `restore` first")
        originals = {name: (self.configs / name).read_bytes() for name in (*INSTALLED_SLOTS, PVA_SLOT)}
        self.state.mkdir(parents=True)
        for name, data in originals.items():
            (self.state / name).write_bytes(data)
        self.manifest.write_text(json.dumps({"configs": str(self.configs),
                                             "sha256": {name: sha256(data) for name, data in originals.items()}},
                                            indent=1) + "\n")

    def install(self, data):
        for name in INSTALLED_SLOTS:
            write_in_place(self.configs / name, data)
        observed = {name: sha256((self.configs / name).read_bytes()) for name in INSTALLED_SLOTS}
        if set(observed.values()) != {sha256(data)}:
            raise CapacityError(f"tracker slots did not take the arm configuration: {observed}")

    def restore(self):
        if not self.manifest.exists():
            raise CapacityError(f"no backup in {self.state}")
        manifest = json.loads(self.manifest.read_text())
        if Path(manifest["configs"]) != self.configs:
            raise CapacityError(f"backup belongs to {manifest['configs']}, not {self.configs}")
        for name in INSTALLED_SLOTS:
            write_in_place(self.configs / name, (self.state / name).read_bytes())
        observed = {name: sha256((self.configs / name).read_bytes()) for name in manifest["sha256"]}
        if observed != manifest["sha256"]:
            raise CapacityError(f"restored tracker files differ from the backup; backup kept in {self.state}")
        shutil.rmtree(self.state)
        return observed


def write_in_place(path, data):
    with open(path, "r+b") as handle:
        handle.write(data)
        handle.truncate()
        handle.flush()
        os.fsync(handle.fileno())


def state_dir(out):
    return Path(str(out) + ".configs")


def raise_on_signal(signum, _frame):
    raise SystemExit(f"stopped by signal {signum}")


@contextmanager
def arm_slots(aip_dir, out, log=print):
    slots = ConfigSlots(aip_dir, state_dir(out))
    slots.save()
    previous = {sig: signal.signal(sig, raise_on_signal) for sig in (signal.SIGTERM, signal.SIGHUP)}
    try:
        yield slots
    finally:
        try:
            restored = slots.restore()
            log("restored tracker files: " + ", ".join(f"{name} {sha[:12]}" for name, sha in sorted(restored.items())))
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


# ---- Station observations ----

def line_setup(line=LINE):
    points = [{"x": x, "y": y} for x, y in (*line["direction"], *line["line"])]
    return {"line_crossing": {"class_id": list(line["class_id"]), "line_crossing": {line["label"]: points},
                              "extended": False, "mode": "balanced", "enable": True}}


def tracking_setup(name, aip, media, arm, *, line=LINE, push_interval=None):
    """The base capacity pipeline, with a line-crossing counter on every input and the arm's backend request."""
    body = capacity.pipeline_setup(name, capacity.Config(), aip, media)
    setup = body["pipeline"]
    setup["description"] = "Tracker comparison created by tools/tracking.py"
    setup["ai_processor_setup"]["callback_options"] = {"tracker_backend": arm.requested_backend}
    if push_interval is not None:
        setup["ai_processor_setup"]["push_interval"] = push_interval
    for entry in setup["inputs"]:
        entry["analytic_setup"] = line_setup(line)
    return body


def pva_reading(root=PVA_POWER):
    """Milliseconds the PVA has spent powered up since boot, or None on a device without a PVA."""
    try:
        return {"active_ms": int((root / "runtime_active_time").read_text()),
                "status": (root / "runtime_status").read_text().strip()}
    except (OSError, ValueError):
        return None


def pva_activity(before, after, seconds):
    """How long the PVA stayed powered during a window. Shows the PVA was in use, not how busy it was."""
    if before is None or after is None:
        return None
    active = max(0, after["active_ms"] - before["active_ms"])
    return {"active_ms": active, "active_fraction": round(active / (seconds * 1000), 3) if seconds > 0 else 0.0,
            "status_after": after["status"]}


def active_config_sha(uuid_, container=VIDEO_CONTAINER):
    """The checksum of the tracker file the running pipeline loaded, from its private copy of the AIP."""
    command = (f"find {PIPELINE_AIP_ROOT} -path '*{uuid_}*' -name {ACTIVE_SLOT} -exec sha256sum {{}} +")
    try:
        result = subprocess.run(["docker", "exec", container, "sh", "-c", command], capture_output=True, text=True,
                                timeout=30)
    except (OSError, subprocess.SubprocessError) as error:
        raise CapacityError(f"cannot read the running tracker configuration: {error}") from error
    sums = {line.split()[0] for line in result.stdout.splitlines() if line.strip()}
    if len(sums) != 1:
        raise CapacityError(f"expected one active tracker file for the pipeline, found {len(sums)}")
    return sums.pop()


def platform_info(container=VIDEO_CONTAINER):
    """L4T release, power mode and DeepStream version, without the build dates the release file carries."""
    info = {}
    try:
        match = re.search(r"R(\d+) \(release\), REVISION: (\d+(?:\.\d+)*)", Path("/etc/nv_tegra_release").read_text())
        if match:
            info["l4t"] = f"R{match[1]}.{match[2]}"
    except OSError:
        pass
    for key, command, pattern in (("power_mode", ["nvpmodel", "-q"], r"NV Power Mode: (\S+)"),
                                  ("deepstream", ["docker", "exec", container, "cat", DS_VERSION_FILE],
                                   r"Version: ([\d.]+)")):
        try:
            output = subprocess.run(command, capture_output=True, text=True, timeout=30).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        match = re.search(pattern, output)
        if match:
            info[key] = match[1]
    return info


def upload_media(api, name, path, *, description="Tracker comparison clip", timeout=180):
    """Register a video file as a station media. Returns its pk."""
    boundary = uuid.uuid4().hex
    fields = {"name": name, "description": description, "proxy_setup": "{}"}
    body = b"".join(f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode()
                    for key, value in fields.items())
    body += (f'--{boundary}\r\nContent-Disposition: form-data; name="media_file"; filename="{Path(path).name}"\r\n'
             f"Content-Type: video/mp4\r\n\r\n").encode() + Path(path).read_bytes() + b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    request = urllib.request.Request(api.base + "/media", data=body, method="POST",
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode() or "null")
    except urllib.error.HTTPError as error:
        raise capacity.ApiError("POST", "/media", error.code, error.read().decode()[:300]) from None
    except (urllib.error.URLError, OSError, ValueError) as error:
        raise CapacityError(f"POST /media: {error}") from None
    if not isinstance(payload, dict) or "pk" not in payload:
        raise CapacityError(f"POST /media returned no media id: {str(payload)[:300]}")
    return payload["pk"]


# ---- Reading the inference websocket ----

def decode_frames(buffer):
    """Split complete websocket frames off `buffer`. Returns ([(fin, opcode, payload)], unparsed rest)."""
    frames, offset = [], 0
    while len(buffer) - offset >= 2:
        first, second = buffer[offset], buffer[offset + 1]
        length, position = second & 0x7F, offset + 2
        if length in (126, 127):
            size = 2 if length == 126 else 8
            if len(buffer) < position + size:
                break
            length = int.from_bytes(buffer[position:position + size], "big")
            position += size
        mask = None
        if second & 0x80:
            if len(buffer) < position + 4:
                break
            mask, position = buffer[position:position + 4], position + 4
        if len(buffer) < position + length:
            break
        payload = bytes(buffer[position:position + length])
        if mask:
            payload = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
        frames.append((bool(first & 0x80), first & 0x0F, payload))
        offset = position + length
    return frames, bytes(buffer[offset:])


def encode_frame(opcode, payload, mask=None):
    """A single final client frame. Clients must mask what they send."""
    mask = mask if mask is not None else os.urandom(4)
    length = len(payload)
    if length < 126:
        header = bytes([0x80 | opcode, 0x80 | length])
    elif length < 1 << 16:
        header = bytes([0x80 | opcode, 0x80 | 126]) + length.to_bytes(2, "big")
    else:
        header = bytes([0x80 | opcode, 0x80 | 127]) + length.to_bytes(8, "big")
    return header + mask + bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))


class WebSocket:
    """A minimal text-message websocket client for the station's inference stream."""

    def __init__(self, url, timeout=5):
        parts = urllib.parse.urlsplit(url)
        if parts.scheme != "ws":
            raise CapacityError(f"only ws:// inference streams are supported, not {url}")
        self.sock = socket.create_connection((parts.hostname, parts.port or 80), timeout=timeout)
        key = base64.b64encode(os.urandom(16)).decode()
        path = parts.path + (f"?{parts.query}" if parts.query else "")
        self.sock.sendall((f"GET {path} HTTP/1.1\r\nHost: {parts.netloc}\r\nUpgrade: websocket\r\n"
                           f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
                           ).encode())
        response = b""
        while b"\r\n\r\n" not in response:
            chunk = self.sock.recv(4096)
            if not chunk:
                self.sock.close()
                raise CapacityError("inference stream closed during the handshake")
            response += chunk
        head, _, self.buffer = response.partition(b"\r\n\r\n")
        lines = head.decode(errors="replace").split("\r\n")
        headers = {name.strip().lower(): value.strip() for name, _, value in (line.partition(":") for line in lines[1:])}
        expected = base64.b64encode(hashlib.sha1((key + WEBSOCKET_GUID).encode()).digest()).decode()
        if " 101 " not in lines[0] + " " or headers.get("sec-websocket-accept") != expected:
            self.sock.close()
            raise CapacityError(f"inference stream refused the websocket upgrade: {lines[0]}")
        self.fragments = None
        self.closed = False

    def receive(self, timeout):
        """Text messages that arrive within `timeout` seconds; answers pings and notices a close."""
        messages = []
        self.sock.settimeout(timeout)
        try:
            chunk = self.sock.recv(65536)
        except socket.timeout:
            chunk = b""
        else:
            if not chunk:
                self.closed = True
        frames, self.buffer = decode_frames(self.buffer + chunk)
        for fin, opcode, payload in frames:
            if opcode == 0x9:
                self.sock.sendall(encode_frame(0xA, payload))
            elif opcode == 0x8:
                self.closed = True
            elif opcode in (0x1, 0x2):
                self.fragments = payload
            elif opcode == 0x0 and self.fragments is not None:
                self.fragments += payload
            else:
                continue
            if opcode in (0x0, 0x1, 0x2) and fin and self.fragments is not None:
                messages.append(self.fragments.decode(errors="replace"))
                self.fragments = None
        return messages

    def close(self):
        try:
            if not self.closed:
                self.sock.sendall(encode_frame(0x8, b"\x03\xe8"))
        except OSError:
            pass
        self.sock.close()


def connect_inference(base, uuid_, *, deadline=CONNECT_SECONDS):
    url = re.sub(r"^http", "ws", base.rstrip("/")) + INFERENCE_PATH.format(uuid=uuid_)
    end = time.monotonic() + deadline
    while True:
        try:
            return WebSocket(url)
        except (CapacityError, OSError) as error:
            if time.monotonic() > end:
                raise CapacityError(f"could not open the inference stream: {error}") from None
            time.sleep(1)


def crossing_totals(message, totals=None):
    """Fold one inference message into {source: {line: cumulative crossings}}. Counts only ever rise."""
    totals = {} if totals is None else totals
    for entry in message if isinstance(message, list) else [message]:
        data = entry.get("data") if isinstance(entry, dict) else None
        for source, info in (data or {}).items():
            analytics = (info or {}).get("analytics_obj_cnt") or {}
            for line, value in (analytics.get("objLCCumCnt") or {}).items():
                if isinstance(value, dict):
                    numbers = [value.get(key) for key in ("max_val", "last_val")]
                else:
                    numbers = [value]
                numbers = [int(number) for number in numbers if isinstance(number, (int, float))]
                if numbers:
                    counts = totals.setdefault(str(source), {})
                    counts[line] = max(counts.get(line, 0), *numbers)
    return totals


# ---- A run ----

class TrackingSession(capacity.Session):
    """A capacity session whose trials install a tracker arm first and verify the pipeline really loaded it."""

    def __init__(self, *args, slots, configs, platform, **kwargs):
        super().__init__(*args, **kwargs)
        self.slots, self.configs, self.platform = slots, configs, platform
        self.source = None

    def provenance(self):
        return {**super().provenance(), "protocol": PROTOCOL, "platform": self.platform,
                "line": {key: value for key, value in LINE.items()}}

    def begin(self, arm, kind, count, attempt):
        self.trials += 1
        name = f"{capacity.NAME_PREFIX}{self.run}-trk{arm.key.lower()}-{kind}-n{count}-t{self.trials:02d}"
        record = {"kind": kind, **self.provenance(), "arm": arm.key,
                  "tracker": arm_identity(arm, self.configs[arm.key]), "n": count, "attempt": attempt,
                  "pipeline": name, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        self.slots.install(self.configs[arm.key])
        return name, record

    def check_active(self, uuid_, arm, record):
        installed = sha256(self.configs[arm.key])
        active = active_config_sha(uuid_, self.containers[0])
        record["active_config_sha256"] = active
        if arm.fallback_check:
            record["fallback_to_installed"] = active == installed
        elif active != installed:
            raise CapacityError(f"pipeline runs tracker configuration {active[:12]}, not arm {arm.key} "
                                f"({installed[:12]}); trial discarded")

    def finish(self, uuid_, record):
        if uuid_:
            errors = capacity.teardown(self.ms3, None, uuid_, capacity.Config())
            if errors:
                record["cleanup_errors"] = errors
                self.log(f"  cleanup warning, {uuid_} stays in {self.ledger.path}: " + "; ".join(errors))
            else:
                self.ledger.remove("pipelines", uuid_)

    def create(self, name, arm, media, **options):
        uuid_ = self.ms3.call("POST", "/pipeline", body=tracking_setup(name, self.aip, media, arm, **options))["pk"]
        self.ledger.add("pipelines", uuid_, name=name, profile="base", run=self.run)
        return uuid_

    def load_trial(self, arm, count, attempt):
        """`count` live cameras for the warm-up and sampling window, with resource readings."""
        name, record = self.begin(arm, "load", count, attempt)
        record.update(warmup_seconds=self.warmup, window_seconds=self.window, interval_seconds=self.interval,
                      samples=[])
        uuid_ = None
        try:
            if not 1 <= count <= len(self.media):
                raise CapacityError(f"{count} cameras asked for but this run registered {len(self.media)}")
            uuid_ = self.create(name, arm, self.media[:count])
            self.ms3.call("POST", f"/pipeline/{uuid_}/start")
            capacity.wait_for_inputs(self.ms3, uuid_, count)
            self.check_active(uuid_, arm, record)
            self.log(f"  {arm.key} n={count} attempt {attempt}: settling for {self.warmup:g} s")
            time.sleep(self.warmup)
            before, clock = pva_reading(), time.monotonic()
            begin, end = self.sample(uuid_, capacity.Config(), record["samples"])
            record["pva"] = pva_activity(before, pva_reading(), time.monotonic() - clock)
            record["sample_start_unix"], record["sample_end_unix"] = begin, end
            record["video_service_cpu_percent"] = capacity.container_cpu(self.containers[:1]).get(self.containers[0])
            record.update(capacity.evaluate(record["samples"], count))
            if not record["samples"]:
                raise CapacityError("sampling window produced no observations")
            record["pipeline_fps_mean"] = round(statistics.fmean(s["pipeline_fps"] for s in record["samples"]), 2)
            if self.tegrastats is not None:
                record["tegrastats"] = self.tegrastats.between(begin, end)
            if arm.visual_backend == "pva" and record["pva"] is not None and not record["pva"]["active_ms"]:
                record["pass"] = False
                record["reasons"].append("the PVA stayed idle for a PVA arm")
        except CapacityError as error:
            record.update(capacity.evaluate(record["samples"], count))
            record.update({"pass": False, "error": str(error)})
            record["reasons"].append(f"trial failed: {error}")
        finally:
            self.finish(uuid_, record)
        self.log(f"  {arm.key} n={count} attempt {attempt}: {'PASS' if record['pass'] else 'FAIL'} "
                 f"min {record['min_fps']:.2f} FPS {'; '.join(record['reasons'][:2])}")
        return record

    def overall(self, uuid_, previous):
        status = self.ms3.call("GET", f"/pipeline/{uuid_}/status")
        overall = status.get("overall")
        if overall != previous:
            self.log(f"    pipeline {overall}: {status.get('detail')}")
        return overall

    def count_trial(self, arm, attempt, *, timeout=COUNT_TIMEOUT_SECONDS):
        """Play the recorded clip once and read the cumulative line-crossing count the pipeline reports.

        The counts are cumulative from the first frame, so connecting once the pipeline plays loses nothing. The
        station publishes merged metadata every push interval; a short one keeps the last crossings of the clip
        from being cut off when the pipeline stops at the end of the file.
        """
        name, record = self.begin(arm, "count", 1, attempt)
        record.update(source=self.source, push_interval_ms=COUNT_PUSH_MS)
        uuid_ = stream = None
        try:
            uuid_ = self.create(name, arm, self.media[:1], push_interval=COUNT_PUSH_MS)
            started = time.monotonic()
            self.ms3.call("POST", f"/pipeline/{uuid_}/start")
            capacity.wait_for_inputs(self.ms3, uuid_, 1)
            self.check_active(uuid_, arm, record)
            stream = connect_inference(self.ms3.base, uuid_)
            totals, messages, codes, status, ended_by = {}, 0, [], "Running", "timeout"
            next_status = time.monotonic() + 2
            while time.monotonic() - started < timeout:
                messages += self.read_crossings(stream, 1.0, totals, codes)
                if stream.closed or time.monotonic() >= next_status:
                    status = self.overall(uuid_, status)
                    next_status = time.monotonic() + 2
                    if status != "Running":
                        ended_by = f"pipeline {status}"
                        break
                    if stream.closed:
                        stream.close()
                        time.sleep(1)
                        stream = connect_inference(self.ms3.base, uuid_)
            drain_end = time.monotonic() + 3
            while not stream.closed and time.monotonic() < drain_end:
                messages += self.read_crossings(stream, 0.5, totals, codes)
            record.update(playback_seconds=round(time.monotonic() - started, 1), ended_by=ended_by,
                          messages=messages, server_status_codes=codes, crossings=totals,
                          crossings_total=sum(sum(lines.values()) for lines in totals.values()))
            reasons = []
            if not messages:
                reasons.append("no inference messages arrived")
            if not record["crossings_total"]:
                reasons.append("no line crossings were counted")
            if ended_by == "timeout":
                reasons.append(f"the clip had not finished after {timeout:g} s")
            record.update({"pass": not reasons, "reasons": reasons})
        except CapacityError as error:
            record.update({"pass": False, "error": str(error), "reasons": [f"trial failed: {error}"]})
        finally:
            if stream is not None:
                stream.close()
            self.finish(uuid_, record)
        self.log(f"  {arm.key} count attempt {attempt}: {record.get('crossings_total')} crossings "
                 f"({record.get('ended_by')}) {'; '.join(record['reasons'][:2])}")
        return record

    @staticmethod
    def read_crossings(stream, timeout, totals, codes):
        """Fold the messages that arrive within `timeout` into `totals`; returns how many carried metadata.

        The station reports refusals and stops as {"status_code", "reason"}; only the code is kept, because the
        reason names the pipeline.
        """
        received = 0
        for text in stream.receive(timeout):
            try:
                message = json.loads(text)
            except ValueError:
                continue
            if isinstance(message, dict) and "status_code" in message:
                codes.append(message["status_code"])
                continue
            received += 1
            crossing_totals(message, totals)
        return received


def load_configs(arms, args):
    configs = {arm.key: arm_config(arm, ds_samples=args.ds_samples) for arm in arms}
    for arm in arms:
        print(f"arm {arm.key}: {arm.title}, {Path(arm.path).name} {sha256(configs[arm.key])[:12]}")
    return configs


def check_aip_dir(aip_dir):
    configs = Path(aip_dir) / "configs"
    missing = [name for name in (*INSTALLED_SLOTS, PVA_SLOT) if not (configs / name).is_file()]
    if missing:
        raise CapacityError(f"{configs} lacks {', '.join(missing)}")
    unwritable = [name for name in INSTALLED_SLOTS if not os.access(configs / name, os.W_OK)]
    if unwritable:
        raise CapacityError(f"cannot write {', '.join(unwritable)} in {configs}")
    if (configs / CUDA_SLOT).read_bytes() != (configs / ACTIVE_SLOT).read_bytes():
        raise CapacityError(f"{CUDA_SLOT} and {ACTIVE_SLOT} differ before the run; restore the AIP first")


def station(args):
    """Preflight checks shared by every station command. Returns (api, aip, verified)."""
    api = capacity.Api(args.api)
    capacity.preflight(api, capacity.Config())
    aip = capacity.find_aip(api, args.aip)
    verified = capacity.model_matches(aip, MODEL)
    if not verified and not args.unverified_model:
        raise CapacityError(f"AIP {args.aip} does not declare {capacity.MODEL_NAMES[MODEL]}; "
                            "pass --unverified-model to measure it anyway")
    check_aip_dir(args.aip_dir)
    return api, aip, verified


@contextmanager
def open_session(args, arms):
    if (not all(math.isfinite(value) for value in (args.warmup, args.window, args.interval))
            or args.warmup < 0 or args.window <= 0 or not 0 < args.interval <= args.window):
        raise CapacityError("timings must be finite: warmup >= 0 and 0 < interval <= window")
    api, aip, verified = station(args)
    configs = load_configs(arms, args)
    ledger = capacity.Ledger(capacity.ledger_path(args.out))
    if any(ledger.read().values()):
        raise CapacityError(f"undeleted resources in {ledger.path}; complete cleanup before another run")
    with open(args.out, "a"):
        pass
    with arm_slots(args.aip_dir, args.out) as slots, capacity.Tegrastats() as tegrastats:
        session = TrackingSession(api, aip, MODEL, ledger, verified=verified, device=args.device,
                                  warmup=args.warmup, window=args.window, interval=args.interval,
                                  containers=(args.container,), tegrastats=tegrastats,
                                  slots=slots, configs=configs, platform=platform_info(args.container))
        try:
            yield session
        finally:
            errors = session.close()
            if errors:
                raise CapacityError(f"cleanup incomplete: {'; '.join(errors)}. "
                                    f"Run cleanup with --ledger {ledger.path}")


def run_trials(args, session, trials):
    for record in trials:
        record = capacity.without_samples(record) if args.no_samples else record
        capacity.append(args.out, record)
        if record.get("cleanup_errors"):
            raise CapacityError("a pipeline could not be removed; stopping before the next trial")


def command_load(args):
    arms = parse_arms(args.arms)
    counts = [int(value) for value in args.n.split(",")]
    with open_session(args, arms) as session:
        session.create_media(args.rtsp_template, max(counts), args.camera_tag)
        run_trials(args, session, (session.load_trial(arm, count, attempt)
                                   for attempt, count, arm in schedule(arms, counts, args.repeats)))


def command_count(args):
    arms = parse_arms(args.arms)
    clip = Path(args.media_file)
    data = clip.read_bytes()
    with open_session(args, arms) as session:
        name = f"{capacity.NAME_PREFIX}{session.run}-file-01"
        pk = upload_media(session.ms3, name, clip)
        session.ledger.add("media", pk, name=name, run=session.run)
        session.media.append(pk)
        session.source = {"file": clip.name, "file_sha256": sha256(data)}
        run_trials(args, session, (session.count_trial(arm, attempt, timeout=args.count_timeout)
                                   for attempt, _, arm in schedule(arms, [1], args.repeats)))


def command_preflight(args):
    _, aip, verified = station(args)
    configs = load_configs(parse_arms(args.arms), args)
    print(f"AIP {aip.get('unique_id')} {aip.get('version')} {aip.get('name')!r}, model verified: {verified}, "
          f"max inputs {aip.get('maximum_input_streams')}")
    print(f"platform: {platform_info(args.container)}")
    print(f"PVA: {pva_reading() or 'not present'}")
    print(f"tracker slots writable; {len(configs)} arm configurations ready")


def command_arms(args):
    for arm in ARMS.values():
        try:
            digest = sha256(arm_config(arm, ds_samples=args.ds_samples))[:12]
        except (OSError, CapacityError) as error:
            digest = f"unavailable ({error})"
        print(f"{arm.key}  {arm.title:<38} {arm.path:<42} {digest}")


def command_restore(args):
    restored = ConfigSlots(args.aip_dir, state_dir(args.out)).restore()
    print("restored: " + ", ".join(f"{name} {sha[:12]}" for name, sha in sorted(restored.items())))


def command_cleanup(args):
    errors = capacity.cleanup(capacity.Api(args.api), None, capacity.Ledger(args.ledger))
    if errors:
        raise CapacityError("; ".join(errors))


# ---- Results ----

def valid(record):
    return not record.get("error") and not record.get("cleanup_errors")


def mean_of(records, getter):
    values = [value for value in (getter(record) for record in records) if value is not None]
    return statistics.fmean(values) if values else None


def tegra(key):
    return lambda record: ((record.get("tegrastats") or {}).get(key) or {}).get("mean")


def power(record):
    value = tegra("power_mw")(record)
    return None if value is None else value / 1000


def load_groups(records):
    """The valid load trials grouped by (arm, camera count), in arm then camera order."""
    loads = [record for record in records if record.get("kind") == "load" and valid(record)]
    keys = sorted({(record["arm"], record["n"]) for record in loads})
    return {key: [record for record in loads if (record["arm"], record["n"]) == key] for key in keys}


def load_table(records):
    """Per arm and camera count: attempts passed and mean resource use over the sampling windows."""
    groups = load_groups(records)
    if not groups:
        return ""
    lines = ["| Arm | Cameras | Passed | Lowest camera FPS | GPU % | CPU % | Board power W | CPU+GPU+CV W | "
             "PVA powered | Video service CPU % |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for (arm, count), group in groups.items():
        def figure(getter, scale=1.0, digits=0):
            value = mean_of(group, getter)
            return "n/a" if value is None else f"{value * scale:.{digits}f}"
        pva = mean_of(group, lambda record: (record.get("pva") or {}).get("active_fraction"))
        lines.append(f"| {arm} | {count} | {sum(record['pass'] for record in group)}/{len(group)} | "
                     f"{min(record['min_fps'] for record in group):.2f} | {figure(tegra('gpu_percent'))} | "
                     f"{figure(tegra('cpu_percent'))} | {figure(tegra('power_mw'), 0.001, 2)} | "
                     f"{figure(tegra('cpu_gpu_cv_mw'), 0.001, 2)} | "
                     f"{'n/a' if pva is None else f'{pva:.0%}'} | "
                     f"{figure(lambda record: record.get('video_service_cpu_percent'))} |")
    return "\n".join(lines)


def pass_table(records):
    """Attempts passed per arm (rows) and camera count (columns); a dash where an arm was not tested."""
    groups = load_groups(records)
    if not groups:
        return ""
    counts = sorted({count for _, count in groups})
    lines = ["| Arm | " + " | ".join(f"{count} camera{'s' if count > 1 else ''}" for count in counts) + " |",
             "|---|" + "---:|" * len(counts)]
    for arm in sorted({arm for arm, _ in groups}):
        cells = []
        for count in counts:
            group = groups.get((arm, count))
            cells.append("–" if group is None else f"{sum(record['pass'] for record in group)}/{len(group)}")
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def count_table(records):
    """Per arm: the line crossings counted on each play of the clip."""
    counts = [record for record in records if record.get("kind") == "count" and valid(record)]
    if not counts:
        return ""
    lines = ["| Arm | Crossings counted, per attempt |", "|---|---|"]
    for arm in sorted({record["arm"] for record in counts}):
        values = [str(record.get("crossings_total")) for record in counts if record["arm"] == arm]
        lines.append(f"| {arm} | {', '.join(values)} |")
    return "\n".join(lines)


def arms_table(keys=tuple(ARMS)):
    """The arm legend: which configuration each arm installs and where its visual tracking runs."""
    where = {"cuda": "GPU", "pva": "PVA", None: "none (no visual tracker)"}
    lines = ["| Arm | Tracker configuration | Visual tracking runs on | Backend requested |", "|---|---|---|---|"]
    for key in keys:
        arm = ARMS[key]
        config = f"`{arm.path}`" if arm.origin == "repo" else f"DeepStream 7.0 sample `{arm.path}`"
        if arm.edit:
            config += f" with `{arm.edit[0]}: {arm.edit[2]}`"
        lines.append(f"| {key} | {arm.title}: {config} | {where[arm.visual_backend]} | "
                     f"`{arm.requested_backend}` |")
    return "\n".join(lines)


def summary_table(records, cameras):
    """One row per load arm at `cameras` cameras: attempts passed, mean resource use and the clip's count."""
    groups = {arm: group for (arm, count), group in load_groups(records).items() if count == cameras}
    if not groups:
        raise CapacityError(f"no valid load trials with {cameras} cameras")
    counts = [record for record in records if record.get("kind") == "count" and valid(record)]
    lines = [f"| Arm | Tracker | {cameras} camera{'s' if cameras != 1 else ''} passed | GPU % | Board power W | PVA powered | "
             "Crossings on the clip |", "|---|---|---:|---:|---:|---:|---:|"]
    for arm, group in groups.items():
        gpu, watts = mean_of(group, tegra("gpu_percent")), mean_of(group, power)
        pva = mean_of(group, lambda record: (record.get("pva") or {}).get("active_fraction"))
        crossings = sorted({record.get("crossings_total") for record in counts if record["arm"] == arm})
        lines.append(f"| {arm} | {ARMS[arm].title} | {sum(record['pass'] for record in group)}/{len(group)} | "
                     f"{'n/a' if gpu is None else f'{gpu:.0f}'} | {'n/a' if watts is None else f'{watts:.2f}'} | "
                     f"{'n/a' if pva is None else f'{pva:.0%}'} | {', '.join(map(str, crossings)) or 'n/a'} |")
    return "\n".join(lines)


def chart(records, cameras):
    """An SVG bar chart of mean GPU load and board power per arm at one camera count; plain text, no plotting library."""
    groups = {arm: group for (arm, count), group in load_groups(records).items() if count == cameras}
    if not groups:
        raise CapacityError(f"no valid load trials with {cameras} cameras")
    panels = (("GPU load (%)", tegra("gpu_percent"), 100, "{:.0f}"),
              ("Board power, VDD_IN (W)", power, None, "{:.2f}"))
    width, row, top, label_width, bar_width = 760, 30, 64, 60, 250
    height = top + row * len(groups) + 40
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
           f'height="{height}" role="img" aria-labelledby="title desc">',
           f'  <title id="title">Tracker cost with {cameras} cameras on one pipeline</title>',
           f'  <desc id="desc">Mean GPU load and board power for arms {", ".join(groups)} with {cameras} cameras.'
           '</desc>',
           f'  <rect width="{width}" height="{height}" rx="12" fill="#ffffff"/>',
           "  <g font-family=\"-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif\" "
           'font-size="14" fill="#0f172a">']
    for index, (heading, getter, scale, text) in enumerate(panels):
        left = 24 + index * (width // 2)
        values = {arm: mean_of(group, getter) for arm, group in groups.items()}
        peak = scale or max(value for value in values.values() if value is not None) * 1.15
        out.append(f'    <text x="{left}" y="36" font-size="16" font-weight="600">{heading}</text>')
        for position, (arm, value) in enumerate(values.items()):
            y = top + position * row
            out.append(f'    <text x="{left}" y="{y + 15}">Arm {arm}</text>')
            if value is None:
                out.append(f'    <text x="{left + label_width}" y="{y + 15}" fill="#475569">n/a</text>')
                continue
            length = round(bar_width * value / peak, 1)
            colour = "#3b82f6" if arm != "C" else "#16a34a"
            out.append(f'    <rect x="{left + label_width}" y="{y}" width="{length}" height="20" rx="3" '
                       f'fill="{colour}"/>')
            out.append(f'    <text x="{left + label_width + length + 6}" y="{y + 15}">{text.format(value)}</text>')
    out.append(f'    <text x="24" y="{height - 14}" font-size="12" fill="#475569">Means over the valid attempts '
               f'with {cameras} cameras. Arm C (green) runs NvDCF visual tracking on the PVA.</text>')
    out += ["  </g>", "</svg>", ""]
    return "\n".join(out)


def summarize(records):
    """Per arm and camera count: pass rate and mean resource use; per arm: counted crossings."""
    lines = [table for table in (load_table(records), count_table(records)) if table]
    lines = "\n\n".join(lines).splitlines() if lines else []
    invalid = [record for record in records if record.get("kind") in ("load", "count") and not valid(record)]
    if invalid:
        lines += ["", f"{len(invalid)} invalid trial(s) excluded: "
                  + "; ".join(f"{record['arm']} {record['kind']} n={record['n']}: {record.get('error')}"
                              for record in invalid)]
    return "\n".join(lines)


OPERATIONAL_FIELDS = {"started", "utc", "started_utc", "finished_utc", "timestamp", "sample_start_unix",
                      "sample_end_unix", "pk", "pipeline_pk", "pipeline_uuid", "record_uuid", "unique_id", "run",
                      "encoder_messages", "pipeline", "samples"}


def public(value):
    """A copy without station identifiers, run IDs or wall-clock times."""
    if isinstance(value, dict):
        return {key: public(child) for key, child in value.items()
                if key not in OPERATIONAL_FIELDS and not key.endswith(("_unix", "_utc", "_timestamp"))}
    if isinstance(value, list):
        return [public(child) for child in value]
    return value


def publish(records):
    """The valid trial records as public evidence: identifiers removed, AIP reduced to model and version."""
    published = []
    for record in records:
        if record.get("kind") not in ("load", "count") or not valid(record):
            continue
        aip = record.get("aip") or {}
        published.append({**public(record), "aip": {"model": aip.get("model"), "version": aip.get("version")}})
    return published


# ---- Command line ----

def add_station_arguments(sub, *, out=True):
    sub.add_argument("--api", required=True, help="video-streaming API base URL, e.g. http://localhost:8003")
    sub.add_argument("--aip", required=True, help="unique ID of the AIP under test")
    sub.add_argument("--aip-dir", required=True, help="the AIP's directory on this station")
    sub.add_argument("--ds-samples", default=DS_SAMPLES, help="DeepStream sample configs for the NvSORT and IOU arms")
    sub.add_argument("--container", default=VIDEO_CONTAINER, help="the video-streaming container")
    sub.add_argument("--unverified-model", action="store_true")
    if out:
        sub.add_argument("--out", required=True, help="results JSONL; its ledger and config backup sit next to it")
        sub.add_argument("--device", required=True, help="device label recorded with every trial")
        sub.add_argument("--repeats", type=int, default=2)
        sub.add_argument("--warmup", type=float, default=capacity.WARMUP_SECONDS)
        sub.add_argument("--window", type=float, default=capacity.WINDOW_SECONDS)
        sub.add_argument("--interval", type=float, default=capacity.SAMPLE_SECONDS)
        sub.add_argument("--no-samples", action="store_true", help="drop per-sample readings from the results")


def parser():
    root = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = root.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("arms", help="list the tracker arms and their configuration checksums")
    sub.add_argument("--ds-samples", default=DS_SAMPLES)
    sub.set_defaults(func=command_arms)
    sub = commands.add_parser("preflight", help="check the station and AIP without changing anything")
    add_station_arguments(sub, out=False)
    sub.add_argument("--arms", default=LOAD_ARMS)
    sub.set_defaults(func=command_preflight)
    sub = commands.add_parser("load", help="resource use per arm with live cameras")
    add_station_arguments(sub)
    sub.add_argument("--arms", default=LOAD_ARMS)
    sub.add_argument("--n", default="1,7", help="comma-separated camera counts")
    sub.add_argument("--rtsp-template", required=True, help="camera URL with an {index} field, from 1")
    sub.add_argument("--camera-tag", default="720p")
    sub.set_defaults(func=command_load)
    sub = commands.add_parser("count", help="line-crossing count per arm on one recorded clip")
    add_station_arguments(sub)
    sub.add_argument("--arms", default=LOAD_ARMS)
    sub.add_argument("--media-file", required=True)
    sub.add_argument("--count-timeout", type=float, default=COUNT_TIMEOUT_SECONDS)
    sub.set_defaults(func=command_count)
    sub = commands.add_parser("summarize", help="tables from a results file")
    sub.add_argument("results")
    sub.set_defaults(func=lambda args: print(summarize(capacity.load(args.results))))
    sub = commands.add_parser("publish", help="the valid trials without station identifiers, as JSONL")
    sub.add_argument("results")
    sub.set_defaults(func=lambda args: print("\n".join(json.dumps(record, sort_keys=True)
                                                       for record in publish(capacity.load(args.results)))))
    sub = commands.add_parser("chart", help="SVG bar chart of GPU load and board power per arm")
    sub.add_argument("results")
    sub.add_argument("--cameras", type=int, default=4)
    sub.set_defaults(func=lambda args: print(chart(capacity.load(args.results), args.cameras), end=""))
    sub = commands.add_parser("restore", help="put back the tracker files an interrupted run left installed")
    sub.add_argument("--aip-dir", required=True)
    sub.add_argument("--out", required=True)
    sub.set_defaults(func=command_restore)
    sub = commands.add_parser("cleanup", help="delete the pipelines and media a ledger lists")
    sub.add_argument("--api", required=True, help="video-streaming API base URL")
    sub.add_argument("--ledger", required=True)
    sub.set_defaults(func=command_cleanup)
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    if getattr(args, "repeats", 1) < 1:
        raise SystemExit("--repeats must be at least 1")
    try:
        args.func(args)
    except CapacityError as error:
        raise SystemExit(f"error: {error}") from None


if __name__ == "__main__":
    main()
