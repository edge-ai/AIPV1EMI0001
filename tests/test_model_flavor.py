import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

import flavors  # noqa: E402
from station import Station  # noqa: E402

with patch.object(sys, "path", [str(ROOT), *sys.path]):
    model_flavor = importlib.import_module("aip_utils.model_flavor")


class ModelFlavorTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        station = Station(directory.name)
        self.aip = station.root
        station.add_flavor_sources("yolo26")
        self.model_dir = self.aip / flavors.MODEL_DIR
        for flavor_id in flavors.flavor_ids(self.aip):
            engine = self.model_dir / "1" / flavors.load(self.aip, flavor_id)["engine"]
            engine.parent.mkdir(parents=True, exist_ok=True)
            engine.write_text(f"{flavor_id} engine")

    def select(self, flavor):
        return model_flavor.select_model_flavor(str(self.aip), flavor)

    def selected(self):
        return ((self.aip / "configs" / flavors.DEFAULT_INFER_CONFIG).read_bytes(),
                (self.model_dir / "config.pbtxt").read_bytes())

    def test_each_flavor_selects_its_own_configuration_and_engine(self):
        for flavor_id in ("yolov7", "yolov10", "yolo26", "yolov7"):
            with self.subTest(flavor=flavor_id):
                engine = self.select(flavor_id)
                configs = self.aip / "configs"
                self.assertEqual(self.selected(), (
                    (configs / flavors.INFER_VARIANT.format(id=flavor_id)).read_bytes(),
                    (configs / flavors.TRITON_VARIANT.format(id=flavor_id)).read_bytes()))
                self.assertEqual(engine, flavors.load(self.aip, flavor_id)["engine"])
                self.assertIn(f'default_model_filename: "{engine}"',
                              (self.model_dir / "config.pbtxt").read_text())
        problems = flavors.differences(self.aip, flavors.load(self.aip, "yolov7"))
        self.assertEqual([p for p in problems if p.startswith(("configs/", "models/"))], [])

    def test_the_default_flavor_leaves_the_package_as_shipped(self):
        before = self.selected()
        self.select(flavors.default_flavor_id(self.aip))
        self.assertEqual(self.selected(), before)

    def test_a_failed_validation_raises_before_replacing_either_configuration(self):
        before = self.selected()
        (self.model_dir / "1" / flavors.load(self.aip, "yolov10")["engine"]).write_text("")
        (self.aip / "configs" / flavors.TRITON_VARIANT.format(id="yolov7")).unlink()
        broken = self.aip / "configs" / flavors.TRITON_VARIANT.format(id="yolo26")
        broken.write_text(broken.read_text().replace("default_model_filename", "other"))
        cases = (
            ("yolov10", FileNotFoundError, "missing or empty"),
            ("yolov7", FileNotFoundError, "not packaged"),
            ("yolo26", ValueError, "does not name an engine"),
            ("yolov99", FileNotFoundError, "not packaged"),
            ("../yolov7", ValueError, "invalid"),
            ("", ValueError, "invalid"),
            (7, ValueError, "invalid"),
        )
        for flavor, error, message in cases:
            with self.subTest(flavor=flavor), self.assertRaisesRegex(error, message):
                self.select(flavor)
            self.assertEqual(self.selected(), before)

    def test_a_renamed_copy_of_the_package_is_found_through_its_manifest(self):
        manifest = self.aip / "manifest.json"
        data = json.loads(manifest.read_text())
        renamed = self.aip / "models" / "AIPV1EMI9999_Yolo_Detector"
        self.model_dir.rename(renamed)
        data["primary_processor"]["name"] = renamed.name
        manifest.write_text(json.dumps(data))
        self.select("yolov7")
        engine = flavors.load(self.aip, "yolov7")["engine"]
        self.assertIn(f'default_model_filename: "{engine}"',
                      (renamed / "config.pbtxt").read_text())

    def test_an_unusable_manifest_name_raises(self):
        manifest = self.aip / "manifest.json"
        before = self.selected()
        for name in ("../models", "", None, "a/b"):
            data = json.loads(manifest.read_text())
            data["primary_processor"]["name"] = name
            manifest.write_text(json.dumps(data))
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "primary_processor name"):
                self.select("yolov7")
            self.assertEqual(self.selected(), before)

    def test_a_linked_file_is_replaced_and_the_shared_original_is_not_written(self):
        shared = self.aip / "shared.txt"
        shared.write_text("shared")
        target = self.model_dir / "config.pbtxt"
        target.unlink()
        target.symlink_to(shared)
        self.select("yolov7")
        self.assertFalse(target.is_symlink())
        self.assertEqual(shared.read_text(), "shared")
        self.assertEqual(sorted(p.name for p in self.model_dir.glob(".flavor-*")), [])


if __name__ == "__main__":
    unittest.main()
