import importlib
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT), *sys.path]):
    tracker_backend = importlib.import_module("aip_utils.tracker_backend")


def make_tracker_workspace(test_case):
    """Copy the packaged tracker configs and manifest into a pipeline-local AIP folder."""
    temporary = tempfile.TemporaryDirectory()
    test_case.addCleanup(temporary.cleanup)
    root = Path(temporary.name)
    (root / "configs").mkdir()
    for name in (tracker_backend.CUDA_CONFIG, tracker_backend.ACTIVE_CONFIG,
                 tracker_backend.PVA_CONFIG):
        shutil.copy2(ROOT / "configs" / name, root / "configs" / name)
    shutil.copy2(ROOT / "manifest.json", root / "manifest.json")
    return root


def fake_vpi(status, message=b""):
    def write_message(buffer, _length):
        buffer.value = message
        return status

    return types.SimpleNamespace(
        vpiStreamCreate=Mock(return_value=status),
        vpiStreamDestroy=Mock(),
        vpiGetLastStatusMessage=Mock(side_effect=write_message),
    )


class TrackerBackendTests(unittest.TestCase):
    def setUp(self):
        self.root = make_tracker_workspace(self)
        self.active = self.root / "configs" / tracker_backend.ACTIVE_CONFIG
        self.cuda = (self.root / "configs" / tracker_backend.CUDA_CONFIG).read_bytes()

    def select(self, options, pva_qualified=True):
        return tracker_backend.select_tracker_backend(options, self.root,
                                                      pva_qualified=pva_qualified)

    def test_default_restores_the_packaged_cuda_baseline(self):
        self.active.write_text("stale PVA selection")
        selection = self.select({}, pva_qualified=False)
        self.assertEqual(selection.message,
                         "Tracker backend requested=cuda, effective=cuda: CUDA default")
        self.assertFalse(selection.warn)
        self.assertEqual(self.active.read_bytes(), self.cuda)
        self.assertEqual(self.cuda,
                         (ROOT / "configs" / tracker_backend.ACTIVE_CONFIG).read_bytes())

    def test_auto_and_pva_keep_cuda_until_qualified(self):
        for requested in ("auto", "pva"):
            with self.subTest(requested=requested):
                self.active.write_text("previous pipeline-local selection")
                selection = self.select({"tracker_backend": requested}, pva_qualified=False)
                self.assertEqual(selection.effective, "cuda")
                self.assertIn("not qualified", selection.reason)
                self.assertEqual(selection.warn, requested == "pva")
                self.assertEqual(self.active.read_bytes(), self.cuda)

    def test_invalid_input_warns_and_keeps_cuda(self):
        for options in (None, {"tracker_backend": "gpu"}):
            with self.subTest(options=options):
                self.active.write_text("stale")
                selection = self.select(options)
                self.assertEqual((selection.requested, selection.effective, selection.warn),
                                 ("cuda", "cuda", True))
                self.assertEqual(self.active.read_bytes(), self.cuda)

        selection = tracker_backend.select_tracker_backend({"tracker_backend": "pva"}, None,
                                                           pva_qualified=True)
        self.assertEqual(selection.message, "Tracker backend requested=pva, effective=cuda: "
                                            "pipeline-local AIP directory is unavailable")
        self.assertTrue(selection.warn)

        (self.root / "configs" / tracker_backend.CUDA_CONFIG).unlink()
        with patch.object(tracker_backend, "pva_available") as probe:
            selection = self.select({"tracker_backend": "auto"})
        probe.assert_not_called()
        self.assertEqual(selection.effective, "cuda")
        self.assertIn("CUDA tracker baseline is missing", selection.reason)
        self.assertTrue(selection.warn)

    def test_invalid_or_over_capacity_pva_candidate_keeps_cuda(self):
        pva_config = self.root / "configs" / tracker_backend.PVA_CONFIG
        original_pva = pva_config.read_text()
        cases = (
            ("missing", None),
            ("capacity", original_pva.replace("maxTargetsPerStream: 50",
                                                "maxTargetsPerStream: 65")),
            ("setting", original_pva.replace("useHog: 1", "useHog: 0")),
        )
        for case, contents in cases:
            with self.subTest(case=case):
                pva_config.write_text(original_pva if contents is None else contents)
                if case == "missing":
                    pva_config.unlink()
                with patch.object(tracker_backend, "pva_available",
                                  return_value=(True, "mocked PVA capability")):
                    selection = self.select({"tracker_backend": "pva"})
                self.assertEqual(selection.effective, "cuda")
                self.assertIn("PVA tracker candidate rejected", selection.reason)
                self.assertEqual(self.active.read_bytes(), self.cuda)
                pva_config.write_text(original_pva)

    def test_pva_probe_uses_native_vpi_without_python_binding(self):
        vpi = fake_vpi(0)
        with patch.dict(sys.modules, {"vpi": None}), \
                patch.object(tracker_backend.ctypes, "CDLL", return_value=vpi) as cdll:
            available, reason = tracker_backend.pva_available()
        self.assertTrue(available, reason)
        cdll.assert_called_once_with("libnvvpi.so.3")
        self.assertEqual(vpi.vpiStreamCreate.call_args.args[0], 1 << 2)
        vpi.vpiStreamDestroy.assert_called_once()

    def test_pva_probe_failure_falls_back_to_cuda(self):
        cases = (
            ("library", {"side_effect": OSError("libnvvpi.so.3: cannot open")},
             "native VPI library is unavailable"),
            ("stream", {"return_value": fake_vpi(12, b"(EGL_NOT_INITIALIZED)")},
             "(status 12): (EGL_NOT_INITIALIZED)"),
        )
        for case, cdll, expected in cases:
            with self.subTest(case=case):
                with patch.object(tracker_backend.ctypes, "CDLL", **cdll):
                    selection = self.select({"tracker_backend": "pva"})
                self.assertEqual(selection.effective, "cuda")
                self.assertTrue(selection.warn)
                self.assertIn(expected, selection.message)
                self.assertEqual(self.active.read_bytes(), self.cuda)
                if case == "stream":
                    cdll["return_value"].vpiStreamDestroy.assert_not_called()


if __name__ == "__main__":
    unittest.main()
