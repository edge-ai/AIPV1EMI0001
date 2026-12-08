import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

import flavors  # noqa: E402
from public_reference import assert_no_private_references  # noqa: E402

RELEASE = (ROOT / ".github/workflows/release.yml").read_text()


class ReleaseSafeguardsTests(unittest.TestCase):
    def test_engine_asset_is_either_complete_or_absent(self):
        for flavor_id in flavors.flavor_ids(ROOT):
            asset = flavors.load(ROOT, flavor_id)["engine_asset"]
            with self.subTest(flavor=flavor_id):
                self.assertEqual(set(asset), {"url", "sha256"})
                if asset["url"] is not None or asset["sha256"] is not None:
                    self.assertTrue(asset["url"].startswith("https://"))
                    self.assertRegex(asset["sha256"], r"^[0-9a-f]{64}$")

    def test_every_v7_flavor_pins_the_camera_test_deployment_engine(self):
        expected = {
            "yolo26": "0cb26f248c60759893471f9966d293b62faa812a7d98bd69183d0c99a7f96802",
            "yolov10": "8add86b6a31ec672381cf5b23d56f62c8cfcb0f30812d1591d039cc67300c85f",
            "yolov7": "c9da0f95ec3f10cc2d5cd213dbfc364a932478a4e884b1d873cf69919842fa5c",
        }
        revision = "ae3bd8c672013b3bb04a9af262130dcbaa41a109"
        for flavor_id, sha256 in expected.items():
            flavor = flavors.load(ROOT, flavor_id)
            asset = flavor["engine_asset"]
            with self.subTest(flavor=flavor_id):
                self.assertEqual(asset["sha256"], sha256)
                self.assertIn(f"/resolve/{revision}/orin-nx-16gb-jp6.0/{flavor['engine']}", asset["url"])
                self.assertNotIn("/resolve/main/", asset["url"])

    def test_release_takes_the_engine_of_every_flavor_and_verifies_it(self):
        self.assertIn("python3 tools/flavors.py check", RELEASE)
        self.assertLess(RELEASE.index('python3 tools/flavors.py use "$DEFAULT_FLAVOR"'),
                        RELEASE.index("python3 tools/flavors.py check"))
        self.assertIn("git diff --exit-code -- options.json manifest.json store.json LICENSE.weights", RELEASE)
        download = RELEASE.split("Download the TensorRT engine of every flavor", 1)[1].split("- name:", 1)[0]
        self.assertIn("for FLAVOR in $(python3 tools/flavors.py ids); do", download)
        for field in ("engine_asset.url", "engine_asset.sha256"):
            self.assertIn(field, download)
        self.assertLess(download.index("for FLAVOR in"), download.index("sha256sum -c -"))
        self.assertLess(RELEASE.index("sha256sum -c -"), RELEASE.index("Build ARM64 custom parser"))

    def test_release_stops_when_a_flavor_has_no_published_engine(self):
        guard = RELEASE.split('"$SHA256" = "null"', 1)[1].split("\n            fi", 1)[0]
        self.assertIn("::error::", guard)
        self.assertIn("exit 1", guard)

    def test_release_ships_every_flavor_and_checks_them_before_packaging(self):
        assemble = RELEASE.split("name: Assemble distribution", 1)[1].split("- name:", 1)[0]
        self.assertIn("options.json", assemble)
        self.assertNotIn("if [ -f options.json ]", assemble)
        self.assertIn("cp -R configs/. dist/configs/", assemble)
        validate = RELEASE.split("name: Validate distribution contents", 1)[1].split("- name:", 1)[0]
        for expected in ('for FLAVOR in $(python3 tools/flavors.py ids); do', "triton_$FLAVOR.pbtxt",
                         "get \"$FLAVOR\" engine", "get \"$FLAVOR\" infer_config",
                         "dist/options.json", "dist/configs/config_infer_primary_detector.txt",
                         "$MODEL/config.pbtxt"):
            self.assertIn(expected, validate)

    def test_release_uses_immutable_inputs(self):
        self.assertNotIn("/resolve/main", RELEASE)
        self.assertNotIn("/releases/latest", RELEASE)
        self.assertRegex(RELEASE, r"PARSER_BUILD_IMAGE: nvcr\.io/nvidia/deepstream@sha256:[0-9a-f]{64}")

    def test_release_runs_every_test_and_the_package_check(self):
        self.assertIn("python3 -m unittest discover -s tests", RELEASE)
        self.assertIn("node --test tests/*.test.cjs", RELEASE)
        self.assertIn("python3 tools/check_package.py --archive", RELEASE)

    def test_weights_licence_ships_with_the_package(self):
        self.assertIn("LICENSE.weights", (ROOT / ".include").read_text())
        notice = (ROOT / "LICENSE.weights").read_text()
        for flavor_id in flavors.flavor_ids(ROOT):
            flavor = flavors.load(ROOT, flavor_id)
            with self.subTest(flavor=flavor_id):
                self.assertIn(flavor["display_name"], notice)
                self.assertIn((ROOT / flavor["weights_license"]).read_text().strip(), notice)
        self.assertIn("LICENSE.weights", RELEASE)

    def test_ci_installs_the_dependencies_the_tests_import(self):
        pull_request = (ROOT / ".github/workflows/pull-request.yml").read_text()
        for workflow in (pull_request, RELEASE):
            self.assertIn("python3 -m pip install -r tests/requirements-accuracy.txt", workflow)
        self.assertIn("pycocotools==2.0.10", (ROOT / "tools/requirements-accuracy.txt").read_text())

    def test_public_files_contain_no_station_identity(self):
        paths = [ROOT / name for name in ("README.md", "CHANGELOG.md", "PRODUCT.md", "bin/build.sh")]
        paths += sorted((ROOT / "doc").glob("*.md")) + sorted((ROOT / "tools").glob("*.py"))
        paths += sorted((ROOT / "tests").glob("*.py")) + sorted((ROOT / "flavors").glob("*/*"))
        for path in paths:
            with self.subTest(file=str(path.relative_to(ROOT))):
                assert_no_private_references(self, path.read_text(), path.name)

    def test_the_manifest_licence_names_the_packaged_weights(self):
        manifest = json.loads((ROOT / "manifest.json").read_text())
        licenses = set()
        for flavor_id in flavors.flavor_ids(ROOT):
            flavor = flavors.load(ROOT, flavor_id)
            self.assertRegex(flavor["license"], r"^Apache-2\.0 AND A?GPL-3\.0-only$")
            licenses.add(flavor["license"].split(" AND ", 1)[1])
        self.assertEqual(manifest["license"], " AND ".join(["Apache-2.0", *sorted(licenses)]))


if __name__ == "__main__":
    unittest.main()
