import importlib
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
import warnings
from pathlib import Path
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

import flavors  # noqa: E402
from station import Station  # noqa: E402


NUMPY_AVAILABLE = importlib.util.find_spec("numpy") is not None
if NUMPY_AVAILABLE:
    importlib.import_module("numpy")


@unittest.skipUnless(NUMPY_AVAILABLE, "NumPy is required for callback tests")
class CallbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        modules = {
            name: types.ModuleType(name)
            for name in (
                "aiprocessors",
                "aiprocessors.callback",
                "aiprocessors.callback.custom",
                "common",
                "common.logmanager",
            )
        }
        modules["aiprocessors.callback.custom"].CustomCallback = type("CustomCallback", (), {})
        cls.logger = Mock()
        modules["common.logmanager"].get_logger = lambda **_kwargs: cls.logger
        spec = importlib.util.spec_from_file_location("aip_callback_test", ROOT / "callback.py")
        module = importlib.util.module_from_spec(spec)
        # Like the runtime loader, expose the AIP folder on sys.path only while loading.
        with patch.dict(sys.modules, modules), patch.object(sys, "path", [str(ROOT), *sys.path]):
            spec.loader.exec_module(module)
            cls.tracker_module = sys.modules["aip_utils.tracker_backend"]
        cls.callback_module = module
        cls.callback_class = module.UserCustomCallback

    def setUp(self):
        self.logger.reset_mock()
        self.callback = self.callback_class()
        self.callback.pgie_classes = ["car", "person", "truck"]
        self.callback.input_sources = {}
        self.callback.initialize()

    def make_tracker_workspace(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        configs = root / "configs"
        configs.mkdir()
        for name in ("config_tracker_NvDCF_cuda.yml", "config_tracker_NvDCF_perf.yml",
                     "config_tracker_NvDCF_pva.yml"):
            shutil.copy2(ROOT / "configs" / name, configs / name)
        shutil.copy2(ROOT / "manifest.json", root / "manifest.json")
        self.callback.local_aip_dir_path = str(root)
        return root

    @staticmethod
    def frame(source_id=0, number=1, classes=(), analytics=None):
        return {
            "source_id": source_id,
            "frame_num": number,
            "num_obj_meta": len(classes),
            "ntp_timestamp": number * 1000,
            "obj_meta_list": [{"class_id": class_id} for class_id in classes],
            "frame_user_meta_list": [] if analytics is None else [analytics],
        }

    def batch(self, max_frames, *frames):
        return self.callback.parse_batch_meta({
            "batch_meta": {
                "max_frames_in_batch": max_frames,
                "num_frames_in_batch": len(frames),
                "frame_meta_list": list(frames),
            }
        })

    def merge(self, *batches):
        return self.callback.merge_and_analyze(list(batches), list(range(len(batches))))

    def test_tracker_backend_defaults_to_cuda_and_restores_pipeline_local_config(self):
        root = self.make_tracker_workspace()
        active = root / "configs/config_tracker_NvDCF_perf.yml"
        active.write_text("stale PVA selection")
        self.callback.initialize()
        self.assertEqual(active.read_bytes(),
                         (root / "configs/config_tracker_NvDCF_cuda.yml").read_bytes())
        self.assertEqual(
            (root / "configs/config_tracker_NvDCF_cuda.yml").read_bytes(),
            (ROOT / "configs/config_tracker_NvDCF_perf.yml").read_bytes(),
        )
        self.assertIn("requested=cuda, effective=cuda", self.logger.info.call_args.args[0])

    def test_auto_and_explicit_pva_fail_closed_until_qualified(self):
        root = self.make_tracker_workspace()
        active = root / "configs/config_tracker_NvDCF_perf.yml"
        for requested in ("auto", "pva"):
            with self.subTest(requested=requested):
                self.logger.reset_mock()
                active.write_text("previous pipeline-local selection")
                self.callback.options = {"tracker_backend": requested}
                self.callback.initialize()
                self.assertEqual(active.read_bytes(),
                                 (root / "configs/config_tracker_NvDCF_cuda.yml").read_bytes())
                messages = [call.args[0] for call in
                            self.logger.info.call_args_list + self.logger.warning.call_args_list]
                self.assertTrue(any("not qualified" in message for message in messages))
                if requested == "pva":
                    self.logger.warning.assert_called()

    def test_qualified_pva_selection_requires_the_full_configured_capacity(self):
        root = self.make_tracker_workspace()
        self.callback.options = {"tracker_backend": "pva"}
        with patch.object(self.callback_module, "PVA_TRACKER_QUALIFIED", True), \
                patch.object(self.tracker_module, "pva_available",
                             return_value=(True, "mocked PVA capability")):
            self.callback.initialize()
        active = root / "configs/config_tracker_NvDCF_perf.yml"
        self.assertEqual(active.read_bytes(),
                         (root / "configs/config_tracker_NvDCF_pva.yml").read_bytes())
        self.assertIn("effective=pva", self.logger.info.call_args.args[0])

    def test_pva_probe_failure_is_logged_as_a_warning(self):
        self.make_tracker_workspace()
        self.callback.options = {"tracker_backend": "pva"}
        with patch.object(self.callback_module, "PVA_TRACKER_QUALIFIED", True), \
                patch.object(self.tracker_module, "pva_available",
                             return_value=(False, "mocked missing PVA")):
            self.callback.initialize()
        self.assertEqual(self.logger.warning.call_args.args[0],
                         "Tracker backend requested=pva, effective=cuda: mocked missing PVA")

    def test_intermittent_analytics_are_aggregated_in_either_order(self):
        analytics = {
            "objInROIcnt": {"yard": 2},
            "objLCCurrCnt": {"entry": 1},
        }
        present = self.batch(1, self.frame(number=1, analytics=analytics))
        absent = self.batch(1, self.frame(number=2))

        for batches in ((present, absent), (absent, present)):
            with self.subTest(order=batches):
                result = self.merge(*batches)[0]["analytics_obj_cnt"]
                self.assertEqual(result["objInROIcnt"]["yard"],
                                 {"max_val": 2, "min_val": 2, "sum_val": 2})
                self.assertEqual(result["objLCCurrCnt"]["entry"],
                                 {"max_val": 1, "min_val": 1, "sum_val": 1})

    def test_analytics_labels_use_only_observed_values(self):
        first = self.batch(1, self.frame(analytics={
            "objInROIcnt": {"yard": 3},
            "objLCCurrCnt": {"entry": 2},
        }))
        second = self.batch(1, self.frame(number=2, analytics={
            "objInROIcnt": {"yard": 0, "gate": 4},
            "objLCCurrCnt": {"exit": 1},
        }))
        result = self.merge(first, second)[0]["analytics_obj_cnt"]
        self.assertEqual(result["objInROIcnt"], {
            "yard": {"max_val": 3, "min_val": 0, "sum_val": 3},
            "gate": {"max_val": 4, "min_val": 4, "sum_val": 4},
        })
        self.assertEqual(result["objLCCurrCnt"], {
            "entry": {"max_val": 2, "min_val": 2, "sum_val": 2},
            "exit": {"max_val": 1, "min_val": 1, "sum_val": 1},
        })
        self.assertEqual(self.merge(self.batch(1, self.frame(number=3)))[0]["analytics_obj_cnt"],
                         {"objInROIcnt": {}, "objLCCurrCnt": {}, "objLCCumCnt": {}})

    def test_cumulative_line_crossings_report_latest_running_total(self):
        frame = self.batch(1, self.frame(number=1, analytics={
            "objLCCurrCnt": {"entry": 1},
            "objLCCumCnt": {"entry": 41},
        }))
        self.assertEqual(frame[0]["objLCCumCnt"], {"entry": 41})
        later = self.batch(1, self.frame(number=2, analytics={
            "objLCCurrCnt": {"entry": 2},
            "objLCCumCnt": {"entry": 43},
        }))
        result = self.merge(frame, later)[0]["analytics_obj_cnt"]
        self.assertEqual(result["objLCCumCnt"], {
            "entry": {"max_val": 43, "min_val": 41, "last_val": 43},
        })
        self.assertEqual(result["objLCCurrCnt"]["entry"]["sum_val"], 3)
        self.assertIsNone(self.batch(2, self.frame())[1]["objLCCumCnt"])

    def test_missing_source_has_unknown_counts_not_zero(self):
        batch = self.batch(2, self.frame(classes=(0, 0, 1)))
        self.assertTrue(batch[0]["available"])
        self.assertFalse(batch[1]["available"])
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result = self.merge(batch)
        self.assertTrue(result[0]["available"])
        self.assertEqual(result[0]["obj_counter"]["car"]["max_val"], 2)
        missing = result[1]
        self.assertFalse(missing["available"])
        self.assertIsNone(missing["frame_number_from"])
        self.assertIsNone(missing["frame_number_to"])
        self.assertTrue(all(value is None for statistics in missing["obj_counter"].values()
                            for value in statistics.values()))
        json.dumps(result, allow_nan=False)

    def test_missing_frames_do_not_override_observed_frames_or_timestamps(self):
        first = self.batch(2, self.frame(0, 10, classes=(0, 0)))
        middle = self.batch(2, self.frame(1, 11, classes=(1,)))
        last = self.batch(2, self.frame(0, 12, classes=(0,)))
        result = self.merge(first, middle, last)
        source = result[0]
        self.assertTrue(source["available"])
        self.assertEqual((source["frame_number_from"], source["frame_number_to"]), (10, 12))
        self.assertEqual((source["ntp_timestamp_from"], source["ntp_timestamp_to"]), (10000, 12000))
        self.assertEqual(source["obj_counter"]["car"], {
            "max_val": 2, "min_val": 1, "mean_val": 2, "median_val": 2, "count_val": 3,
        })
        self.assertEqual(result[1]["obj_counter"]["person"]["max_val"], 1)

    def test_window_handles_different_batch_capacities(self):
        first = self.batch(2, self.frame(0, 1), self.frame(1, 1, classes=(2,)))
        second = self.batch(1, self.frame(0, 2, classes=(0,)))
        result = self.merge(first, second)
        self.assertEqual(result[0]["obj_counter"]["car"]["max_val"], 1)
        self.assertEqual(result[1]["obj_counter"]["truck"]["max_val"], 1)

    def test_only_configured_sparse_sources_are_reported(self):
        self.callback.input_sources = {2: "Entrance", 5: "Exit"}
        first = self.batch(8, self.frame(2, 1, classes=(0,)))
        self.assertEqual([frame["source_id"] for frame in first], [2, 5])
        self.assertTrue(first[0]["available"])
        self.assertFalse(first[1]["available"])
        second = self.batch(2, self.frame(5, 2, classes=(1,)))
        result = self.merge(first, second)
        self.assertEqual(set(result), {2, 5})
        self.assertEqual(result[2]["obj_counter"]["car"]["max_val"], 1)
        self.assertEqual(result[5]["obj_counter"]["person"]["max_val"], 1)

    def test_configured_sources_exclude_unused_batch_capacity(self):
        self.callback.input_sources = {0: "Only camera"}
        result = self.merge(self.batch(8, self.frame(0, 1, classes=(0,))))
        self.assertEqual(set(result), {0})
        self.assertTrue(result[0]["available"])

    def test_unknown_class_and_source_ids_are_reported_not_miscounted(self):
        batch = self.batch(2, self.frame(0, classes=(-1, 0, 3)),
                           self.frame(-1, classes=(1,)))
        self.assertEqual(batch[0]["obj_counter"], [1, 0, 0])
        self.assertFalse(batch[1]["available"])
        self.assertGreaterEqual(self.logger.warning.call_count, 2)

    def test_empty_window_and_missing_class_labels_are_serializable(self):
        self.assertEqual(self.merge(), {})
        self.callback.pgie_classes = None
        result = self.merge(self.batch(1, self.frame()))
        self.assertEqual(result[0]["obj_counter"], {})
        json.dumps(result, allow_nan=False)

    def test_invalid_or_incomplete_metadata_is_reported(self):
        for payload in (None, {}, {"batch_meta": {"max_frames_in_batch": -1,
                                                  "num_frames_in_batch": 0,
                                                  "frame_meta_list": []}}):
            with self.subTest(payload=payload):
                self.assertEqual(self.callback.parse_batch_meta(payload), [])
        incomplete = self.frame()
        del incomplete["obj_meta_list"]
        self.assertFalse(self.batch(1, incomplete)[0]["available"])
        self.assertGreaterEqual(self.logger.warning.call_count, 4)

    @unittest.skipUnless(shutil.which("node"), "Node.js is required for callback-to-flow test")
    def test_real_callback_output_preserves_missing_data_through_flow(self):
        result = self.merge(self.batch(2, self.frame(0, classes=(0, 0, 1))))
        script = """
            const fs = require("node:fs");
            const flow = JSON.parse(fs.readFileSync(process.argv[1], "utf8"));
            const body = flow.find((node) => node.id === "aipv1emi0001normalize").func;
            const normalize = new Function("msg", "node", "env", body);
            let input = "";
            process.stdin.on("data", (chunk) => input += chunk);
            process.stdin.on("end", () => {
                const message = { payload: JSON.parse(input), eais: { pipelineId: "test" } };
                const result = normalize(message, { warn: (warning) => { throw Error(warning); } },
                    { get: () => undefined });
                process.stdout.write(JSON.stringify(result.payload));
            });
        """
        process = subprocess.run(
            ["node", "-e", script, str(ROOT / "logic/flows.json")],
            input=json.dumps(result, allow_nan=False), capture_output=True, text=True, check=True,
        )
        data = json.loads(process.stdout)
        self.assertEqual(data["sources"][0]["total"], 3)
        self.assertFalse(data["sources"][1]["available"])
        self.assertIsNone(data["sources"][1]["counts"]["car"])
        self.assertIsNone(data["totals"]["objects"])


class ModelFlavorSelectionTests(unittest.TestCase):
    """initialize() points the pipeline's private AI Processor copy at the flavor chosen by the option."""

    @classmethod
    def setUpClass(cls):
        modules = {
            name: types.ModuleType(name)
            for name in ("aiprocessors", "aiprocessors.callback", "aiprocessors.callback.custom",
                         "common", "common.logmanager")
        }
        if not NUMPY_AVAILABLE:
            modules["numpy"] = types.ModuleType("numpy")
        modules["aiprocessors.callback.custom"].CustomCallback = type("CustomCallback", (), {})
        cls.logger = Mock()
        modules["common.logmanager"].get_logger = lambda **_kwargs: cls.logger
        spec = importlib.util.spec_from_file_location("aip_callback_flavor_test", ROOT / "callback.py")
        cls.module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(cls.module)

    def setUp(self):
        self.logger.reset_mock()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.station = Station(directory.name)
        self.aip = self.station.root
        self.station.add_flavor_sources("yolo26")
        self.model_dir = self.aip / flavors.MODEL_DIR
        for flavor_id in flavors.flavor_ids(self.aip):
            engine = self.model_dir / "1" / flavors.load(self.aip, flavor_id)["engine"]
            engine.parent.mkdir(parents=True, exist_ok=True)
            engine.write_text(f"{flavor_id} engine")

    def callback(self, **options):
        callback = self.module.UserCustomCallback()
        callback.options = options
        callback.local_aip_dir_path = str(self.aip)
        return callback

    def selected(self):
        return ((self.aip / "configs" / flavors.DEFAULT_INFER_CONFIG).read_bytes(),
                (self.model_dir / "config.pbtxt").read_bytes())

    def test_the_callback_knows_the_layout_written_by_the_tooling(self):
        self.assertEqual(self.module.MODEL_FLAVOR_OPTION, flavors.OPTION)
        self.assertEqual(self.module.model_dir_of(str(self.aip)), str(self.model_dir))
        self.assertEqual(self.module.SELECTED_INFER_CONFIG, flavors.DEFAULT_INFER_CONFIG)
        self.assertEqual(self.module.INFER_VARIANT, flavors.INFER_VARIANT)
        self.assertEqual(self.module.TRITON_VARIANT, flavors.TRITON_VARIANT)
        for flavor_id in flavors.flavor_ids(self.aip):
            self.assertTrue(self.module.FLAVOR_ID.fullmatch(flavor_id))

    def test_each_flavor_selects_its_own_configuration_and_engine(self):
        for flavor_id in ("yolov7", "yolov10", "yolo26", "yolov7"):
            with self.subTest(flavor=flavor_id):
                self.callback(model_flavor=flavor_id).initialize()
                configs = self.aip / "configs"
                self.assertEqual(self.selected(), (
                    (configs / flavors.INFER_VARIANT.format(id=flavor_id)).read_bytes(),
                    (configs / flavors.TRITON_VARIANT.format(id=flavor_id)).read_bytes()))
                engine = flavors.load(self.aip, flavor_id)["engine"]
                self.assertIn(f'default_model_filename: "{engine}"', (self.model_dir / "config.pbtxt").read_text())
                self.assertIn(engine, self.logger.info.call_args.args[0])
        problems = flavors.differences(self.aip, flavors.load(self.aip, "yolov7"))
        self.assertEqual([p for p in problems if p.startswith(("configs/", "models/"))], [])

    def test_the_default_flavor_leaves_the_package_as_shipped(self):
        before = self.selected()
        self.callback(model_flavor=flavors.default_flavor_id(self.aip)).initialize()
        self.assertEqual(self.selected(), before)

    def test_without_the_option_nothing_is_touched(self):
        before = self.selected()
        for callback in (self.callback(), self.module.UserCustomCallback()):
            callback.initialize()
            self.assertEqual(self.selected(), before)
        self.assertTrue(callback.data_parser_config["obj_meta_list"])

    def test_a_failed_selection_raises_and_leaves_the_package_as_shipped(self):
        before = self.selected()
        (self.model_dir / "1" / flavors.load(self.aip, "yolov10")["engine"]).write_text("")
        (self.aip / "configs" / flavors.TRITON_VARIANT.format(id="yolov7")).unlink()
        broken = (self.aip / "configs" / flavors.TRITON_VARIANT.format(id="yolo26"))
        broken.write_text(broken.read_text().replace("default_model_filename", "other"))
        for flavor, message in (("yolov10", "missing or empty"), ("yolov7", "not packaged"),
                                ("yolo26", "does not name an engine"), ("yolov99", "not packaged"),
                                ("../yolov7", "invalid"), ("", "invalid"), (7, "invalid")):
            with self.subTest(flavor=flavor), self.assertRaisesRegex(Exception, message):
                self.callback(model_flavor=flavor).initialize()
            self.assertEqual(self.selected(), before)

    def test_a_renamed_copy_of_the_package_is_found_through_its_manifest(self):
        manifest = self.aip / "manifest.json"
        data = json.loads(manifest.read_text())
        renamed = self.aip / "models" / "AIPV1EMI9999_Yolo_Detector"
        self.model_dir.rename(renamed)
        data["primary_processor"]["name"] = renamed.name
        manifest.write_text(json.dumps(data))
        self.callback(model_flavor="yolov7").initialize()
        engine = flavors.load(self.aip, "yolov7")["engine"]
        self.assertIn(f'default_model_filename: "{engine}"', (renamed / "config.pbtxt").read_text())

    def test_an_unusable_manifest_name_raises(self):
        manifest = self.aip / "manifest.json"
        before = self.selected()
        for name in ("../models", "", None, "a/b"):
            data = json.loads(manifest.read_text())
            data["primary_processor"]["name"] = name
            manifest.write_text(json.dumps(data))
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "primary_processor name"):
                self.callback(model_flavor="yolov7").initialize()
            self.assertEqual(self.selected(), before)

    def test_selection_needs_the_private_copy_of_the_package(self):
        callback = self.callback(model_flavor="yolov7")
        callback.local_aip_dir_path = None
        with self.assertRaisesRegex(RuntimeError, "private AI Processor copy"):
            callback.initialize()

    def test_a_linked_file_is_replaced_and_the_shared_original_is_not_written(self):
        shared = self.aip / "shared.txt"
        shared.write_text("shared")
        target = self.model_dir / "config.pbtxt"
        target.unlink()
        target.symlink_to(shared)
        self.callback(model_flavor="yolov7").initialize()
        self.assertFalse(target.is_symlink())
        self.assertEqual(shared.read_text(), "shared")
        self.assertEqual(sorted(p.name for p in self.model_dir.glob(".flavor-*")), [])


if __name__ == "__main__":
    unittest.main()
