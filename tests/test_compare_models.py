import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import compare_models  # noqa: E402
import flavors  # noqa: E402

BATCHES = (1, 4, 8)
VARIANTS = ("ONNX Runtime CUDA FP32", "TensorRT FP32", "TensorRT FP16")
CANONICAL_DATASET = json.loads(
    (ROOT / "doc/benchmarks/orin-nx-16gb-jp6.0/yolo26-accuracy.json").read_text()
)["dataset"]


def latency_report(scale):
    results = []
    for index, variant in enumerate(VARIANTS):
        for batch in BATCHES:
            median = scale * batch * (3.0 - index)
            results.append({"variant": variant, "batch": batch, "median_ms": median, "ms_per_image": median / batch,
                            "serial_images_per_second": batch * 1000 / median, "speedup_vs_onnxruntime": 3.0 / (3.0 - index)})
    return {"versions": {"tensorrt_python": "8.6.2.3", "onnxruntime": "1.19.0"}, "results": results}


def accuracy_report(fp32, fp16):
    def metrics(value):
        return {"map_50_95": value, "ap_50": value + 0.15, "aip_map_50_95": value + 0.02,
                "ap_50_95_by_class": {"car": value + 0.1, "person": value, "truck": value - 0.05}}
    results = [{"variant": variant, "batch": batch, "metrics": metrics(value)}
               for variant, value in (("TensorRT FP32", fp32), ("TensorRT FP16", fp16)) for batch in (1, 8)]
    return {"dataset": deepcopy(CANONICAL_DATASET),
            "platform": {"l4t": "# R36 (release), REVISION: 3.0"}, "results": results}


class CompareModelsTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name)

    def publish(self, flavor_id, scale, fp32, fp16):
        (self.path / f"{flavor_id}-latency.json").write_text(json.dumps(latency_report(scale)))
        (self.path / f"{flavor_id}-accuracy.json").write_text(json.dumps(accuracy_report(fp32, fp16)))

    def test_collects_the_measured_flavors_in_repository_order(self):
        self.publish("yolo26", 1.0, 0.399, 0.399)
        self.publish("yolov7", 2.0, 0.371, 0.370)
        entries = compare_models.collect(self.path, ROOT)
        self.assertEqual([entry["flavor"]["id"] for entry in entries],
                         [flavor_id for flavor_id in flavors.flavor_ids(ROOT) if flavor_id in ("yolov7", "yolo26")])

    def test_stops_when_nothing_was_measured(self):
        with self.assertRaises(compare_models.CompareError):
            compare_models.collect(self.path, ROOT)

    def test_a_flavor_with_only_one_report_is_left_out(self):
        self.publish("yolo26", 1.0, 0.399, 0.399)
        (self.path / "yolov7-latency.json").write_text(json.dumps(latency_report(2.0)))
        self.assertEqual([entry["flavor"]["id"] for entry in compare_models.collect(self.path, ROOT)], ["yolo26"])

    def test_rejects_mixed_accuracy_datasets(self):
        self.publish("yolo26", 1.0, 0.399, 0.399)
        self.publish("yolov10", 1.1, 0.384, 0.383)
        path = self.path / "yolov10-accuracy.json"
        original = json.loads(path.read_text())
        for field, changes in (
                ("image_count", {"image_count": 200, "image_ids": list(range(200))}),
                ("total_dataset_images", {"total_dataset_images": 5001}),
                ("annotations_sha256", {"annotations_sha256": "c" * 64}),
                ("image_content_sha256", {"image_content_sha256": "c" * 64}),
                ("image_ids", {"image_ids": list(range(1, 5001))})):
            with self.subTest(field=field):
                report = deepcopy(original)
                report["dataset"].update(changes)
                path.write_text(json.dumps(report))
                with self.assertRaisesRegex(compare_models.CompareError, field):
                    compare_models.collect(self.path, ROOT)

    def test_rejects_matching_but_noncanonical_full_dataset_fingerprints(self):
        for flavor_id in ("yolo26", "yolov10"):
            self.publish(flavor_id, 1.0, 0.399, 0.399)
            path = self.path / f"{flavor_id}-accuracy.json"
            report = json.loads(path.read_text())
            report["dataset"].update(annotations_sha256="c" * 64, image_content_sha256="d" * 64)
            path.write_text(json.dumps(report))
        with self.assertRaisesRegex(compare_models.CompareError, "canonical COCO val2017 annotations"):
            compare_models.collect(self.path, ROOT)

    def test_rejects_full_dataset_with_noncanonical_image_ids(self):
        self.publish("yolo26", 1.0, 0.399, 0.399)
        path = self.path / "yolo26-accuracy.json"
        report = json.loads(path.read_text())
        report["dataset"]["image_ids"] = list(range(5000))
        path.write_text(json.dumps(report))
        with self.assertRaisesRegex(compare_models.CompareError, "full-dataset accuracy identity"):
            compare_models.collect(self.path, ROOT)

    def test_requires_complete_and_valid_dataset_identity(self):
        self.publish("yolo26", 1.0, 0.399, 0.399)
        path = self.path / "yolo26-accuracy.json"
        original = json.loads(path.read_text())
        for field in ("image_count", "total_dataset_images", "annotations_sha256",
                      "image_content_sha256", "image_ids"):
            with self.subTest(missing=field):
                report = deepcopy(original)
                del report["dataset"][field]
                path.write_text(json.dumps(report))
                with self.assertRaisesRegex(compare_models.CompareError, field):
                    compare_models.collect(self.path, ROOT)
        for field, value in (("image_count", True), ("image_count", 0),
                             ("total_dataset_images", 200),
                             ("image_ids", [1] * 5000),
                             ("image_ids", list(range(200))),
                             ("annotations_sha256", "unverified"),
                             ("image_content_sha256", None)):
            with self.subTest(invalid=field, value_type=type(value).__name__):
                report = deepcopy(original)
                report["dataset"][field] = value
                path.write_text(json.dumps(report))
                with self.assertRaisesRegex(compare_models.CompareError, field):
                    compare_models.collect(self.path, ROOT)

    def test_renderers_reject_mixed_in_memory_datasets_before_output(self):
        self.publish("yolo26", 1.0, 0.399, 0.399)
        self.publish("yolov10", 1.1, 0.384, 0.383)
        entries = compare_models.collect(self.path, ROOT)
        entries[1]["accuracy"]["dataset"]["annotations_sha256"] = "c" * 64
        for render in (compare_models.render_markdown, compare_models.summary_table,
                       compare_models.accuracy_table, compare_models.parity_table):
            with self.subTest(renderer=render.__name__):
                with self.assertRaisesRegex(compare_models.CompareError, "annotations_sha256"):
                    render(entries)
        with self.assertRaisesRegex(compare_models.CompareError, "annotations_sha256"):
            compare_models.render_chart(entries, self.path / "comparison.png")
        self.assertFalse((self.path / "comparison.png").exists())

    def test_equivalent_subsets_are_accepted_and_disclosed(self):
        for flavor_id in ("yolo26", "yolov10"):
            self.publish(flavor_id, 1.0, 0.399, 0.399)
            path = self.path / f"{flavor_id}-accuracy.json"
            report = json.loads(path.read_text())
            report["dataset"].update(image_count=200, image_ids=CANONICAL_DATASET["image_ids"][:200])
            path.write_text(json.dumps(report))
        text = compare_models.render_markdown(compare_models.collect(self.path, ROOT))
        self.assertIn("200 of 5000 COCO val2017 images", text)
        self.assertIn("subset", text.lower())
        self.assertIn("not directly comparable", text)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "matplotlib not installed")
    def test_subset_chart_does_not_compare_against_full_dataset_reference_bars(self):
        import matplotlib.pyplot as plt

        self.publish("yolo26", 1.0, 0.399, 0.399)
        entries = compare_models.collect(self.path, ROOT)
        entries[0]["accuracy"]["dataset"].update(
            image_count=200, image_ids=CANONICAL_DATASET["image_ids"][:200])
        with patch.object(plt, "close", wraps=plt.close) as close:
            compare_models.render_chart(entries, self.path / "comparison.png")
        accuracy_plot = close.call_args.args[0].axes[1]
        self.assertIn("200/5000", accuracy_plot.get_title())
        self.assertEqual(len(accuracy_plot.patches), 1)
        self.assertAlmostEqual(accuracy_plot.patches[0].get_height(), 39.9)
        self.assertTrue((self.path / "comparison.png").is_file())

    def test_command_does_not_overwrite_outputs_for_mixed_datasets(self):
        for flavor_id in ("yolo26", "yolov10"):
            self.publish(flavor_id, 1.0, 0.399, 0.399)
        path = self.path / "yolov10-accuracy.json"
        report = json.loads(path.read_text())
        report["dataset"].update(image_count=200, image_ids=list(range(200)))
        path.write_text(json.dumps(report))
        for name in ("comparison.md", "comparison.png"):
            (self.path / name).write_bytes(b"previous output")
        output, errors = StringIO(), StringIO()
        with redirect_stdout(output), redirect_stderr(errors), patch.object(compare_models, "render_chart") as chart:
            self.assertEqual(compare_models.main([str(self.path), "--root", str(ROOT)]), 1)
        chart.assert_not_called()
        self.assertEqual(output.getvalue(), "")
        self.assertIn("ERROR:", errors.getvalue())
        self.assertIn("image_count", errors.getvalue())
        for name in ("comparison.md", "comparison.png"):
            self.assertEqual((self.path / name).read_bytes(), b"previous output")

    def test_tables_copy_the_measured_numbers(self):
        self.publish("yolo26", 1.0, 0.399, 0.397)
        entries = compare_models.collect(self.path, ROOT)
        accuracy = compare_models.accuracy_table(entries)
        self.assertIn("| YOLO26n | 40.1 | 39.70 | 54.70 | 41.70 | 49.70 | 39.70 | 34.70 |", accuracy)
        self.assertIn("| YOLO26n | 8 | 39.90 | 39.70 | -0.20 |", compare_models.parity_table(entries))
        self.assertIn("| YOLO26n | 8 | 24.0 ms | 16.0 ms | 8.0 ms |", compare_models.precision_table(entries))
        self.assertIn("1.00 (1000 img/s, 3.0x ORT)", compare_models.latency_table(entries))

    def test_a_flavor_without_a_published_figure_shows_not_available(self):
        self.publish("yolov7", 2.0, 0.371, 0.370)
        entry = compare_models.collect(self.path, ROOT)[0]
        self.assertIsNone(entry["flavor"]["reference"]["coco_map50_95"])
        self.assertIn("| YOLOv7-tiny | n/a | 37.00 |", compare_models.accuracy_table([entry]))

    def test_the_report_states_where_and_how_it_was_measured(self):
        self.publish("yolo26", 1.0, 0.399, 0.399)
        text = compare_models.render_markdown(compare_models.collect(self.path, ROOT))
        for expected in ("R36 (release), REVISION: 3.0", "TensorRT 8.6.2.3", "ONNX Runtime 1.19.0", "5000 COCO val2017 images",
                         "latency uses synthetic GPU-resident inputs", "separate runs",
                         "whole-request median divided by batch size, not the response time of one image",
                         "Median milliseconds for the **whole request**, not per image",
                         "mAP 50:95 is the metric Ultralytics reports",
                         "- **YOLO26n** (40.1): Ultralytics, mAP val 50-95 (e2e) column"):
            self.assertIn(expected, text)

    def test_a_missing_variant_is_reported(self):
        self.publish("yolo26", 1.0, 0.399, 0.399)
        report = json.loads((self.path / "yolo26-latency.json").read_text())
        report["results"] = [item for item in report["results"] if item["variant"] != "TensorRT FP16"]
        (self.path / "yolo26-latency.json").write_text(json.dumps(report))
        with self.assertRaises(compare_models.CompareError):
            compare_models.latency_table(compare_models.collect(self.path, ROOT))

    def test_the_command_writes_the_markdown_and_tolerates_a_missing_chart_library(self):
        self.publish("yolo26", 1.0, 0.399, 0.399)
        output, errors = StringIO(), StringIO()
        with redirect_stdout(output), redirect_stderr(errors):
            status = compare_models.main([str(self.path), "--root", str(ROOT)])
        self.assertEqual(status, 0, errors.getvalue())
        self.assertTrue((self.path / "comparison.md").read_text().startswith("# Model comparison"))

    def test_the_report_regeneration_command_accepts_the_results_directory(self):
        self.publish("yolo26", 1.0, 0.399, 0.399)
        text = compare_models.render_markdown(compare_models.collect(self.path, ROOT))
        command = re.search(r"`(python3 tools/compare_models\.py[^`]*)`", text).group(1)
        result = subprocess.run(["sh", "-c", command], cwd=ROOT,
                                env={**os.environ, "RESULTS": str(self.path)},
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.path / "comparison.md").is_file())
        self.assertNotIn(str(self.path), text)

    def test_measurement_conditions_are_copied_into_the_report_when_present(self):
        self.publish("yolo26", 1.0, 0.399, 0.399)
        entries = compare_models.collect(self.path, ROOT)
        self.assertNotIn("Measurement conditions", compare_models.render_markdown(entries, compare_models.conditions(self.path)))
        (self.path / "conditions.md").write_text("A video pipeline shared the GPU.\n")
        text = compare_models.render_markdown(entries, compare_models.conditions(self.path))
        self.assertIn("## Measurement conditions\n\nA video pipeline shared the GPU.\n", text)

    def test_the_summary_table_copies_accuracy_and_the_smallest_and_largest_batch(self):
        self.publish("yolo26", 1.0, 0.399, 0.397)
        self.publish("yolov7", 2.0, 0.371, 0.370)
        table = compare_models.summary_table(compare_models.collect(self.path, ROOT))
        self.assertIn("FP16 ms per image, batch 1 | FP16 ms per image, batch 8 |", table)
        self.assertIn("| YOLOv7-tiny | 37.00 (n/a) | 39.00 | 2.0 | 2.0 |", table)
        self.assertIn("| YOLO26n | 39.70 (40.1) | 41.70 | 1.0 | 1.0 |", table)

    def test_the_command_fails_without_measurements(self):
        errors = StringIO()
        with redirect_stderr(errors):
            self.assertEqual(compare_models.main([str(self.path), "--root", str(ROOT)]), 1)
        self.assertIn("ERROR", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
