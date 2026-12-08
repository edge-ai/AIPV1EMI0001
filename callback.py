import json
import os
import re
import shutil
import tempfile
from typing import Any, List
from numbers import Integral

import numpy as np
from aiprocessors.callback.custom import CustomCallback
from common.logmanager import get_logger

# Local helper package shipped through .include; import it at module level.
from aip_utils.tracker_backend import select_tracker_backend

mlogger = get_logger(name=__name__)

# Enable only after actual NvDCF-PVA qualification on the supported hardware and runtime.
PVA_TRACKER_QUALIFIED = False

# Layout written by tools/flavors.py (tests/test_callback.py keeps both in step)
MODEL_FLAVOR_OPTION = "model_flavor"
SELECTED_INFER_CONFIG = "config_infer_primary_detector.txt"
INFER_VARIANT = "config_infer_primary_detector_{id}.txt"
TRITON_VARIANT = "triton_{id}.pbtxt"
FLAVOR_ID = re.compile(r"[a-z0-9]+")
ENGINE_FILE = re.compile(r'^\s*default_model_filename\s*:\s*"([^"/]+)"', re.MULTILINE)


def replace_file(source: str, target: str) -> None:
    """Copy source over target through a temporary file, so a reader never sees half a file.

    os.replace swaps the directory entry, so a symlink at the target is replaced, never written through."""
    handle, temporary = tempfile.mkstemp(dir=os.path.dirname(target), prefix=".flavor-")
    os.close(handle)
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, target)
    except BaseException:
        if os.path.lexists(temporary):
            os.unlink(temporary)
        raise


def model_dir_of(aip_dir: str) -> str:
    """The primary model's directory, named by the manifest like MS3 does, so a renamed copy of the package works."""
    with open(os.path.join(aip_dir, "manifest.json"), encoding="utf-8") as stream:
        name = json.load(stream)["primary_processor"]["name"]
    if not isinstance(name, str) or not name or name != os.path.basename(name):
        raise ValueError(f"invalid primary_processor name in manifest.json: {name!r}")
    return os.path.join(aip_dir, "models", name)


def select_model_flavor(aip_dir: str, flavor: str) -> str:
    """Make the pipeline's private copy of the AI Processor run the given flavor.

    MS3 gives every pipeline its own copy of the AI Processor and reads the DeepStream and Triton
    configurations only after initialize() returns, so replacing the two files below is enough: the
    package carries one engine and one pair of configurations per flavor. Everything is checked before
    anything is replaced, so a failure leaves the copy on the shipped default. Returns the engine file."""
    if not isinstance(flavor, str) or not FLAVOR_ID.fullmatch(flavor):
        raise ValueError(f"invalid {MODEL_FLAVOR_OPTION} option: {flavor!r}")
    configs = os.path.join(aip_dir, "configs")
    model_dir = model_dir_of(aip_dir)
    infer = os.path.join(configs, INFER_VARIANT.format(id=flavor))
    triton = os.path.join(configs, TRITON_VARIANT.format(id=flavor))
    for path in (infer, triton):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"flavor '{flavor}' is not packaged: missing {os.path.relpath(path, aip_dir)}")
    with open(triton, encoding="utf-8") as stream:
        declared = ENGINE_FILE.search(stream.read())
    if declared is None:
        raise ValueError(f"{os.path.relpath(triton, aip_dir)} does not name an engine (default_model_filename)")
    engine = os.path.join(model_dir, "1", declared.group(1))
    if not os.path.isfile(engine) or os.path.getsize(engine) == 0:
        raise FileNotFoundError(f"flavor '{flavor}' has no engine: {os.path.relpath(engine, aip_dir)} is missing or empty")
    replace_file(infer, os.path.join(configs, SELECTED_INFER_CONFIG))
    replace_file(triton, os.path.join(model_dir, "config.pbtxt"))
    return declared.group(1)


class UserCustomCallback(CustomCallback):
    def initialize(self):
        self._configure_tracker_backend()
        # A failure here makes MS3 disable the callback and report the error in its telemetry, so an
        # unselectable flavor produces no results instead of results from a model nobody asked for.
        flavor = (getattr(self, "options", None) or {}).get(MODEL_FLAVOR_OPTION)
        if flavor is not None:
            if not self.local_aip_dir_path:
                raise RuntimeError(f"cannot apply {MODEL_FLAVOR_OPTION}: the pipeline has no private AI Processor copy")
            engine = select_model_flavor(self.local_aip_dir_path, flavor)
            mlogger.info(f"{MODEL_FLAVOR_OPTION}={flavor}: running engine {engine}")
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
        selection = select_tracker_backend(
            getattr(self, "options", {}),
            getattr(self, "local_aip_dir_path", None),
            pva_qualified=PVA_TRACKER_QUALIFIED,
        )
        (mlogger.warning if selection.warn else mlogger.info)(selection.message)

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