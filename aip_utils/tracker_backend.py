"""Choose the NvDCF tracker backend, CUDA or PVA, at each pipeline start.

The AIP ships a CUDA baseline, a PVA candidate and the active tracker config
that ``manifest.json`` points to. ``select_tracker_backend`` first restores
the CUDA baseline in the pipeline-local AIP copy, then installs the PVA
candidate only when the caller has qualified PVA for its package, the device
opens a PVA stream and the candidate passes its checks. Any failure keeps CUDA.

Use it from another AIP:

1. Copy ``aip_utils/`` next to ``callback.py`` and list each Python file in ``.include``.
2. Import it at the top of ``callback.py``. The AIP folder is importable only
   while the station loads ``callback.py``; an import inside a method fails
   later. A missing module stops the callback from loading, so the pipeline
   runs without callback output.
3. In ``initialize()``, call ``select_tracker_backend`` and log the result::

       selection = select_tracker_backend(self.options, self.local_aip_dir_path,
                                          pva_qualified=PVA_TRACKER_QUALIFIED)
       (mlogger.warning if selection.warn else mlogger.info)(selection.message)
"""
import ctypes
import json
import os
import re
import shutil
import stat
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

CUDA_CONFIG = "config_tracker_NvDCF_cuda.yml"
PVA_CONFIG = "config_tracker_NvDCF_pva.yml"
ACTIVE_CONFIG = "config_tracker_NvDCF_perf.yml"
BACKENDS = ("auto", "cuda", "pva")
PVA_MAX_TRACKED_TARGETS = 512
# DeepStream's tracker uses the native VPI library; no VPI Python package is required.
VPI_LIBRARY = "libnvvpi.so.3"
VPI_BACKEND_PVA = 1 << 2


class TrackerSelection(NamedTuple):
    requested: str
    effective: str
    reason: str
    warn: bool

    @property
    def message(self) -> str:
        return (f"Tracker backend requested={self.requested}, "
                f"effective={self.effective}: {self.reason}")


def pva_available() -> tuple[bool, str]:
    """Open and close a VPI stream on the PVA backend through the native library."""
    try:
        vpi = ctypes.CDLL(VPI_LIBRARY)
        create_stream = vpi.vpiStreamCreate
        destroy_stream = vpi.vpiStreamDestroy
    except (OSError, AttributeError) as error:
        return False, f"native VPI library is unavailable: {error}"

    create_stream.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p)]
    create_stream.restype = ctypes.c_int
    destroy_stream.argtypes = [ctypes.c_void_p]
    destroy_stream.restype = None

    stream = ctypes.c_void_p()
    status = create_stream(VPI_BACKEND_PVA, ctypes.byref(stream))
    if status != 0:
        detail = ""
        get_message = getattr(vpi, "vpiGetLastStatusMessage", None)
        if get_message is not None:
            buffer = ctypes.create_string_buffer(256)
            get_message(buffer, ctypes.c_int32(len(buffer)))
            detail = buffer.value.decode(errors="replace").strip()
        return False, f"VPI could not open a PVA stream (status {status}){': ' + detail if detail else ''}"
    destroy_stream(stream)
    return True, "VPI opened a PVA stream"


def _read_config_integer(config_path: Path, key: str) -> int:
    match = re.search(
        rf"^\s*{re.escape(key)}\s*:\s*(\d+)\s*(?:#.*)?$",
        config_path.read_text(),
        re.MULTILINE,
    )
    if match is None:
        raise ValueError(f"missing or invalid {key}")
    return int(match.group(1))


def validate_pva_config(config_path: Path, manifest_path: Path) -> None:
    """Require PVA NvDCF settings and a target capacity that covers every configured stream."""
    manifest = json.loads(manifest_path.read_text())
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be a JSON object")
    max_streams = manifest.get("maximum_input_streams")
    if not isinstance(max_streams, int) or isinstance(max_streams, bool) or max_streams <= 0:
        raise ValueError("manifest maximum_input_streams must be a positive integer")

    expected = {
        "visualTrackerType": 2,
        "vpiBackend4DcfTracker": 2,
        "useColorNames": 1,
        "useHog": 1,
        "featureImgSizeLevel": 3,
    }
    for key, value in expected.items():
        if _read_config_integer(config_path, key) != value:
            raise ValueError(f"PVA tracker config requires {key}: {value}")

    targets_per_stream = _read_config_integer(config_path, "maxTargetsPerStream")
    if targets_per_stream * max_streams > PVA_MAX_TRACKED_TARGETS:
        raise ValueError(
            f"PVA target capacity exceeded: {targets_per_stream} targets per stream "
            f"across {max_streams} configured streams"
        )


def replace_file_atomically(source: Path, destination: Path) -> None:
    """Copy source over destination without leaving a partial file or following symlinks."""
    if source.is_symlink() or destination.is_symlink():
        raise OSError("refusing to replace a symlinked tracker config")

    file_mode = stat.S_IMODE(destination.stat().st_mode) if destination.exists() else None
    temporary_path = None
    try:
        with source.open("rb") as source_file, tempfile.NamedTemporaryFile(
            dir=destination.parent, prefix=f".{destination.name}.", delete=False
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            shutil.copyfileobj(source_file, temporary_file)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.chmod(temporary_path, file_mode if file_mode is not None
                 else stat.S_IMODE(source.stat().st_mode))
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def select_tracker_backend(
    options,
    aip_dir,
    *,
    pva_qualified: bool,
    cuda_config: str = CUDA_CONFIG,
    pva_config: str = PVA_CONFIG,
    active_config: str = ACTIVE_CONFIG,
) -> TrackerSelection:
    """Install the tracker config for ``options["tracker_backend"]`` in ``aip_dir/configs``.

    ``aip_dir`` must be the pipeline-local AIP copy, never the installed AIP.
    ``pva_qualified`` is the package's decision that NvDCF on PVA was validated.
    """
    invalid_option = False
    if not isinstance(options, Mapping):
        requested = "cuda"
        reason = "invalid options; using CUDA"
        invalid_option = True
    else:
        requested = options.get("tracker_backend", "cuda")
        if requested not in BACKENDS:
            requested = "cuda"
            reason = "invalid tracker_backend option; using CUDA"
            invalid_option = True
        elif "tracker_backend" not in options:
            reason = "CUDA default"
        else:
            reason = "CUDA explicitly requested"

    if not isinstance(aip_dir, (str, os.PathLike)):
        return TrackerSelection(requested, "cuda",
                                "pipeline-local AIP directory is unavailable", True)

    config_dir = Path(aip_dir) / "configs"
    cuda_path = config_dir / cuda_config
    pva_path = config_dir / pva_config
    active_path = config_dir / active_config

    try:
        if not cuda_path.is_file():
            raise OSError(f"CUDA tracker baseline is missing: {cuda_path}")
        replace_file_atomically(cuda_path, active_path)
    except OSError as error:
        return TrackerSelection(requested, "cuda",
                                f"could not restore CUDA baseline: {error}", True)

    if requested in ("auto", "pva"):
        if not pva_qualified:
            reason = "PVA NvDCF execution is not qualified for this package"
        else:
            available, capability_reason = pva_available()
            if not available:
                reason = capability_reason
            else:
                try:
                    if not pva_path.is_file():
                        raise ValueError("PVA tracker candidate is missing")
                    validate_pva_config(pva_path, Path(aip_dir) / "manifest.json")
                    replace_file_atomically(pva_path, active_path)
                    return TrackerSelection(requested, "pva", capability_reason, False)
                except (OSError, ValueError, json.JSONDecodeError) as error:
                    reason = f"PVA tracker candidate rejected: {error}"

    return TrackerSelection(requested, "cuda", reason, requested == "pva" or invalid_option)
