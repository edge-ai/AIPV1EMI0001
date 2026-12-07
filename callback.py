import ctypes
import json
import os
import re
import shutil
import stat
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, List
from numbers import Integral

import numpy as np
from aiprocessors.callback.custom import CustomCallback
from common.logmanager import get_logger

mlogger = get_logger(name=__name__)

CUDA_TRACKER_CONFIG = "config_tracker_NvDCF_cuda.yml"
PVA_TRACKER_CONFIG = "config_tracker_NvDCF_pva.yml"
TRACKER_CONFIG = "config_tracker_NvDCF_perf.yml"
PVA_MAX_TRACKED_TARGETS = 512
# Enable only after actual NvDCF-PVA qualification on the supported hardware and runtime.
PVA_TRACKER_QUALIFIED = False
# DeepStream's tracker uses the native VPI library; no VPI Python package is required.
VPI_LIBRARY = "libnvvpi.so.3"
VPI_BACKEND_PVA = 1 << 2


def _read_config_integer(config_path: Path, key: str) -> int:
    match = re.search(
        rf"^\s*{re.escape(key)}\s*:\s*(\d+)\s*(?:#.*)?$",
        config_path.read_text(),
        re.MULTILINE,
    )
    if match is None:
        raise ValueError(f"missing or invalid {key}")
    return int(match.group(1))


def _pva_backend_available() -> tuple[bool, str]:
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


def _validate_pva_config(config_path: Path, manifest_path: Path) -> None:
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


def _replace_file_atomically(source: Path, destination: Path) -> None:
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


class UserCustomCallback(CustomCallback):
    def initialize(self):
        self._configure_tracker_backend()
        self.data_parser_config = {
            "frame_meta_list":          True,    # For PGIE
            "obj_meta_list":            True,    # For PGIE
            "classifier_meta_list":     False,   # For SGIE
            "label_info_list":          False,   # For SGIE
            "frame_user_meta_list":     True,    # For NvDsAnalytics
            "obj_user_meta_list":       True,    # For NvDsAnalytics
            "display_meta_list":        False,   # For NvOSD
        }

    def _configure_tracker_backend(self) -> None:
        options = getattr(self, "options", {})
        invalid_option = False
        if not isinstance(options, Mapping):
            requested = "cuda"
            reason = "invalid options; using CUDA"
            invalid_option = True
        else:
            requested = options.get("tracker_backend", "cuda")
            if requested not in ("auto", "cuda", "pva"):
                requested = "cuda"
                reason = "invalid tracker_backend option; using CUDA"
                invalid_option = True
            elif "tracker_backend" not in options:
                reason = "CUDA default"
            else:
                reason = "CUDA explicitly requested"

        local_aip_dir = getattr(self, "local_aip_dir_path", None)
        if not isinstance(local_aip_dir, (str, os.PathLike)):
            mlogger.warning(
                f"Tracker backend requested={requested}, effective=cuda: "
                "pipeline-local AIP directory is unavailable"
            )
            return

        config_dir = Path(local_aip_dir) / "configs"
        cuda_config = config_dir / CUDA_TRACKER_CONFIG
        pva_config = config_dir / PVA_TRACKER_CONFIG
        active_config = config_dir / TRACKER_CONFIG
        manifest_path = Path(local_aip_dir) / "manifest.json"

        try:
            if not cuda_config.is_file():
                raise OSError(f"CUDA tracker baseline is missing: {cuda_config}")
            _replace_file_atomically(cuda_config, active_config)
        except OSError as error:
            mlogger.warning(
                f"Tracker backend requested={requested}, effective=cuda: "
                f"could not restore CUDA baseline: {error}"
            )
            return

        if requested in ("auto", "pva"):
            if not PVA_TRACKER_QUALIFIED:
                reason = "PVA NvDCF execution is not qualified for this package"
            else:
                available, capability_reason = _pva_backend_available()
                if not available:
                    reason = capability_reason
                else:
                    try:
                        if not pva_config.is_file():
                            raise ValueError("PVA tracker candidate is missing")
                        _validate_pva_config(pva_config, manifest_path)
                        _replace_file_atomically(pva_config, active_config)
                        reason = capability_reason
                        mlogger.info(
                            f"Tracker backend requested={requested}, effective=pva: {reason}"
                        )
                        return
                    except (OSError, ValueError, json.JSONDecodeError) as error:
                        reason = f"PVA tracker candidate rejected: {error}"

        message = f"Tracker backend requested={requested}, effective=cuda: {reason}"
        if requested == "pva" or invalid_option:
            mlogger.warning(message)
        else:
            mlogger.info(message)

    def parse_batch_meta(self, data_dict: Any) -> Any:
        try:
            batch = data_dict['batch_meta']
            max_frames = batch['max_frames_in_batch']
            num_frames = batch['num_frames_in_batch']
            frame_meta_list = batch['frame_meta_list']
        except (KeyError, TypeError) as error:
            mlogger.warning(f"Invalid batch metadata: {error}")
            return []

        if (not isinstance(max_frames, Integral) or isinstance(max_frames, bool)
                or max_frames < 0 or not isinstance(num_frames, Integral)
                or isinstance(num_frames, bool) or num_frames < 0
                or not isinstance(frame_meta_list, list)):
            mlogger.warning("Invalid batch metadata: expected non-negative frame counts and a frame list")
            return []
        classes = self.pgie_classes or []
        configured_sources = getattr(self, 'input_sources', None)
        if configured_sources and not isinstance(configured_sources, dict):
            mlogger.warning("Invalid configured input sources")
            return []
        if configured_sources:
            if any(not isinstance(source_id, Integral) or isinstance(source_id, bool) or source_id < 0
                   for source_id in configured_sources):
                mlogger.warning("Invalid configured source_id")
                return []
            source_ids = sorted(int(source_id) for source_id in configured_sources)
        else:
            source_ids = range(max_frames)
        if num_frames < len(source_ids):
            mlogger.info(f"Missing frames: {num_frames} / {len(source_ids)}")

        frame_data = {
            source_id: {
                'source_id': source_id,
                'available': False,
                'frame_num': None,
                'num_obj_meta': None,
                'ntp_timestamp': None,
                'obj_counter': [None] * len(classes),
                'objInROIcnt': None,
                'objLCCurrCnt': None,
                'objLCCumCnt': None,
            }
            for source_id in source_ids
        }

        for frame_meta in frame_meta_list:
            if not isinstance(frame_meta, dict):
                mlogger.warning("Skipping invalid frame metadata")
                continue
            source_id = frame_meta.get('source_id')
            if (not isinstance(source_id, Integral) or isinstance(source_id, bool)
                    or source_id not in frame_data):
                mlogger.warning(f"Skipping frame with invalid source_id: {source_id!r}")
                continue
            obj_meta_list = frame_meta.get('obj_meta_list')
            if frame_meta.get('frame_num') is None or not isinstance(obj_meta_list, list):
                mlogger.warning(f"Skipping incomplete frame metadata for source {source_id}")
                continue

            obj_counter = [0] * len(classes)
            for obj_meta in obj_meta_list:
                class_id = obj_meta.get('class_id') if isinstance(obj_meta, dict) else None
                if (isinstance(class_id, Integral) and not isinstance(class_id, bool)
                        and 0 <= class_id < len(classes)):
                    obj_counter[class_id] += 1
                else:
                    mlogger.warning(f"Ignoring invalid class_id {class_id!r} for source {source_id}")

            analytics = {'objInROIcnt': {}, 'objLCCurrCnt': {}, 'objLCCumCnt': {}}
            user_meta_list = frame_meta.get('frame_user_meta_list', [])
            if not isinstance(user_meta_list, list):
                mlogger.warning(f"Invalid analytics metadata for source {source_id}")
                user_meta_list = []
            for user_meta in user_meta_list:
                if not isinstance(user_meta, dict):
                    mlogger.warning(f"Invalid analytics metadata for source {source_id}")
                    continue
                for key in analytics:
                    values = user_meta.get(key)
                    if isinstance(values, dict):
                        analytics[key].update(values)
                    elif values is not None:
                        mlogger.warning(f"Invalid {key} metadata for source {source_id}")

            frame_data[source_id] = {
                'source_id': int(source_id),
                'available': True,
                'frame_num': frame_meta['frame_num'],
                'num_obj_meta': frame_meta.get('num_obj_meta'),
                'ntp_timestamp': frame_meta.get('ntp_timestamp'),
                'obj_counter': obj_counter,
                **analytics,
            }

        return list(frame_data.values())

    def merge_and_analyze(self, frame_data_list: List[Any], frame_time_list: List[float]) -> Any:
        sources = {}
        for batch in frame_data_list:
            for frame in batch:
                sources.setdefault(frame['source_id'], []).append(frame)

        classes = self.pgie_classes or []
        stat_names = ('max_val', 'min_val', 'mean_val', 'median_val', 'count_val')
        merged_data = {}
        for source_id, source_frames in sources.items():
            observed = [frame for frame in source_frames if frame['available']]
            if observed and classes:
                counts = np.asarray([frame['obj_counter'] for frame in observed], dtype=float)
                summary = np.rint(np.stack((
                    np.max(counts, axis=0),
                    np.min(counts, axis=0),
                    np.mean(counts, axis=0),
                    np.median(counts, axis=0),
                    np.sum(counts, axis=0),
                ), axis=1)).astype(int)
                obj_counter = {
                    label: {name: int(value) for name, value in zip(stat_names, summary[index])}
                    for index, label in enumerate(classes)
                }
            else:
                obj_counter = {
                    label: {name: None for name in stat_names}
                    for label in classes
                }

            analytics = {}
            for key in ('objInROIcnt', 'objLCCurrCnt', 'objLCCumCnt'):
                values_by_label = {}
                for frame in observed:
                    for label, value in frame[key].items():
                        if isinstance(value, Integral) and not isinstance(value, bool):
                            values_by_label.setdefault(label, []).append(int(value))
                        else:
                            mlogger.warning(f"Ignoring invalid {key} value for source {source_id}, label {label!r}")
                analytics[key] = {}
                for label, values in values_by_label.items():
                    stats = {'max_val': max(values), 'min_val': min(values)}
                    if key == 'objLCCumCnt':
                        # Running totals: report the latest value; a sum would be meaningless.
                        stats['last_val'] = values[-1]
                    else:
                        stats['sum_val'] = sum(values)
                    analytics[key][label] = stats

            first = observed[0] if observed else {}
            last = observed[-1] if observed else {}
            merged_data[source_id] = {
                'source_id': source_id,
                'available': bool(observed),
                'frame_number_from': first.get('frame_num'),
                'frame_number_to': last.get('frame_num'),
                'ntp_timestamp_from': first.get('ntp_timestamp'),
                'ntp_timestamp_to': last.get('ntp_timestamp'),
                'obj_counter': obj_counter,
                'analytics_obj_cnt': analytics,
            }

        return merged_data