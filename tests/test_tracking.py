import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

import tracking  # noqa: E402
from public_reference import assert_public_evidence  # noqa: E402


def server_frame(opcode, payload, *, fin=True):
    """An unmasked frame as a server sends it."""
    length = len(payload)
    if length < 126:
        header = bytes([(0x80 if fin else 0) | opcode, length])
    else:
        header = bytes([(0x80 if fin else 0) | opcode, 126]) + length.to_bytes(2, "big")
    return header + payload


class ArmTests(unittest.TestCase):
    def test_pva_feature_set_on_cuda_differs_from_pva_arm_only_in_the_backend(self):
        cuda = tracking.arm_config(tracking.ARMS["B"]).decode().splitlines()
        pva = tracking.arm_config(tracking.ARMS["C"]).decode().splitlines()
        changed = [(left, right) for left, right in zip(cuda, pva) if left != right]
        self.assertEqual(len(cuda), len(pva))
        self.assertEqual([(left.split(":")[0].strip(), left.split(":")[1].split("#")[0].strip(),
                           right.split(":")[1].split("#")[0].strip()) for left, right in changed],
                         [("vpiBackend4DcfTracker", "1", "2")])

    def test_backend_edit_refuses_a_missing_or_repeated_line(self):
        for text in (b"vpiBackend4DcfTracker: 1\n", b"vpiBackend4DcfTracker: 2\nvpiBackend4DcfTracker: 2\n"):
            with self.assertRaisesRegex(tracking.CapacityError, "exactly one"):
                tracking.edit_once(text, "vpiBackend4DcfTracker", "2", "1")

    def test_deepstream_arms_come_from_the_sample_directory(self):
        read = mock.Mock(return_value=b"TargetManagement: {}\n")
        tracking.arm_config(tracking.ARMS["D"], ds_samples="/samples", reader=read)
        read.assert_called_once_with(Path("/samples/config_tracker_NvSORT.yml"))

    def test_schedule_alternates_arm_order_between_repeats(self):
        arms = tracking.parse_arms("a,b,c")
        order = [(attempt, count, arm.key) for attempt, count, arm in tracking.schedule(arms, [1, 7], 2)]
        self.assertEqual(order[:3], [(1, 1, "A"), (1, 1, "B"), (1, 1, "C")])
        self.assertEqual(order[6:9], [(2, 1, "C"), (2, 1, "B"), (2, 1, "A")])
        self.assertEqual(len(order), 12)
        with self.assertRaises(tracking.CapacityError):
            tracking.parse_arms("A,A")

    def test_pipeline_requests_the_arm_backend_and_counts_one_line_per_input(self):
        aip = {"pk": "aip-pk"}
        setup = tracking.tracking_setup("cap-x", aip, ["m1", "m2"], tracking.ARMS["F"])["pipeline"]
        self.assertEqual(setup["ai_processor_setup"]["callback_options"], {"tracker_backend": "pva"})
        self.assertEqual(setup["ai_processor_setup"]["push_interval"], 5000)
        counted = tracking.tracking_setup("cap-x", aip, ["m1"], tracking.ARMS["A"], push_interval=1000)
        self.assertEqual(counted["pipeline"]["ai_processor_setup"]["push_interval"], 1000)
        for entry in setup["inputs"]:
            crossing = entry["analytic_setup"]["line_crossing"]
            self.assertTrue(crossing["enable"])
            self.assertEqual(crossing["class_id"], [0])
            self.assertEqual([[point["x"], point["y"]] for point in crossing["line_crossing"]["lane"]],
                             tracking.LINE["direction"] + tracking.LINE["line"])


class ConfigSlotTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.configs = self.root / "aip/configs"
        self.configs.mkdir(parents=True)
        for name, text in ((tracking.CUDA_SLOT, b"cuda\n"), (tracking.ACTIVE_SLOT, b"cuda\n"),
                           (tracking.PVA_SLOT, b"pva\n")):
            (self.configs / name).write_bytes(text)
        self.inode = (self.configs / tracking.CUDA_SLOT).stat().st_ino
        self.out = self.root / "results.jsonl"

    def test_arm_is_installed_in_place_and_originals_come_back_after_an_error(self):
        with self.assertRaisesRegex(RuntimeError, "trial broke"):
            with tracking.arm_slots(self.root / "aip", self.out, log=lambda *_: None) as slots:
                slots.install(b"arm configuration\n")
                for name in tracking.INSTALLED_SLOTS:
                    self.assertEqual((self.configs / name).read_bytes(), b"arm configuration\n")
                self.assertEqual((self.configs / tracking.CUDA_SLOT).stat().st_ino, self.inode)
                raise RuntimeError("trial broke")
        self.assertEqual((self.configs / tracking.CUDA_SLOT).read_bytes(), b"cuda\n")
        self.assertEqual((self.configs / tracking.ACTIVE_SLOT).read_bytes(), b"cuda\n")
        self.assertEqual((self.configs / tracking.PVA_SLOT).read_bytes(), b"pva\n")
        self.assertFalse(tracking.state_dir(self.out).exists())

    def test_unrestored_backup_blocks_the_next_run_until_restore(self):
        slots = tracking.ConfigSlots(self.root / "aip", tracking.state_dir(self.out))
        slots.save()
        slots.install(b"left behind\n")
        with self.assertRaisesRegex(tracking.CapacityError, "unrestored backup"):
            tracking.ConfigSlots(self.root / "aip", tracking.state_dir(self.out)).save()
        tracking.ConfigSlots(self.root / "aip", tracking.state_dir(self.out)).restore()
        self.assertEqual((self.configs / tracking.ACTIVE_SLOT).read_bytes(), b"cuda\n")

    def test_restore_keeps_the_backup_when_a_file_does_not_verify(self):
        slots = tracking.ConfigSlots(self.root / "aip", tracking.state_dir(self.out))
        slots.save()
        (self.configs / tracking.PVA_SLOT).write_bytes(b"changed by someone else\n")
        with self.assertRaisesRegex(tracking.CapacityError, "differ from the backup"):
            slots.restore()
        self.assertTrue(tracking.state_dir(self.out).exists())

    def test_aip_check_rejects_diverged_tracker_slots(self):
        (self.configs / tracking.ACTIVE_SLOT).write_bytes(b"pva\n")
        with self.assertRaisesRegex(tracking.CapacityError, "differ before the run"):
            tracking.check_aip_dir(self.root / "aip")


class InferenceStreamTests(unittest.TestCase):
    def test_frames_decode_across_reads_and_extended_lengths(self):
        long_text = json.dumps({"payload": "x" * 300}).encode()
        stream = server_frame(0x1, b"hello") + server_frame(0x1, long_text) + server_frame(0x9, b"hi")
        frames, rest = tracking.decode_frames(stream[:-3])
        self.assertEqual([(opcode, payload) for _, opcode, payload in frames], [(1, b"hello"), (1, long_text)])
        frames, rest = tracking.decode_frames(rest + stream[-3:])
        self.assertEqual(frames, [(True, 0x9, b"hi")])
        self.assertEqual(rest, b"")

    def test_client_frames_are_masked_and_decode_back(self):
        frame = tracking.encode_frame(0xA, b"pong", mask=b"\x01\x02\x03\x04")
        self.assertTrue(frame[1] & 0x80)
        self.assertEqual(tracking.decode_frames(frame), ([(True, 0xA, b"pong")], b""))

    def test_fragmented_message_and_ping_are_handled(self):
        client = tracking.WebSocket.__new__(tracking.WebSocket)
        client.sock = mock.Mock()
        client.sock.recv.return_value = (server_frame(0x1, b'{"a"', fin=False) + server_frame(0x9, b"p")
                                         + server_frame(0x0, b": 1}"))
        client.buffer, client.fragments, client.closed = b"", None, False
        self.assertEqual(client.receive(1), ['{"a": 1}'])
        sent = tracking.decode_frames(client.sock.sendall.call_args.args[0])[0]
        self.assertEqual(sent, [(True, 0xA, b"p")])

    def test_crossing_totals_keep_the_highest_cumulative_count(self):
        def message(value):
            return [{"since": 1, "until": 2, "data": {"0": {"obj_counter": {"car": 3}, "analytics_obj_cnt": {
                "objInROIcnt": {}, "objLCCurrCnt": {"lane": 0},
                "objLCCumCnt": {"lane": {"max_val": value, "min_val": value - 1, "last_val": value}}}}}}]
        totals = tracking.crossing_totals(message(4))
        tracking.crossing_totals(message(9), totals)
        tracking.crossing_totals([{"data": {"0": {"obj_counter": {}}}}], totals)
        self.assertEqual(totals, {"0": {"lane": 9}})

    def test_server_status_messages_are_recorded_but_not_counted_as_metadata(self):
        data = json.dumps([{"data": {"0": {"analytics_obj_cnt": {"objLCCumCnt": {"lane": 5}}}}}])
        stopped = json.dumps({"status_code": 422, "reason": "Pipeline 01ABC is stopped."})
        stream = mock.Mock(receive=mock.Mock(return_value=[data, stopped, "not json"]))
        totals, codes = {}, []
        self.assertEqual(tracking.TrackingSession.read_crossings(stream, 1.0, totals, codes), 1)
        self.assertEqual((totals, codes), ({"0": {"lane": 5}}, [422]))


class ResultTests(unittest.TestCase):
    def record(self, **extra):
        return {"kind": "load", "arm": "C", "n": 7, "run": "07011200abcd", "pipeline": "cap-07011200abcd-trkc",
                "started": "2030-01-01T00:00:00Z", "sample_start_unix": 1893456000.0,
                "sample_end_unix": 1893456120.0, "device": "ex5-orin-nx-16gb-maxn", "pass": True, "min_fps": 30.0,
                "reasons": [], "samples": [{"t": 0.0, "inputs": {}}], "active_config_sha256": "a" * 64,
                "aip": {"unique_id": "AIPV1EMI9011", "pk": "01M97ZANEF1PC8GFXB0G1MWN6K", "name": "QA build",
                        "model": "YOLO26n", "version": "7.1.0"},
                "pva": {"active_ms": 118000, "active_fraction": 0.983, "status_after": "active"},
                "tegrastats": {"gpu_percent": {"mean": 40.0, "max": 52.0}}, **extra}

    def test_publish_drops_identifiers_clock_times_and_invalid_trials(self):
        published = tracking.publish([self.record(), self.record(error="POST /pipeline returned 500"),
                                      {"kind": "note"}])
        self.assertEqual(len(published), 1)
        self.assertEqual(published[0]["aip"], {"model": "YOLO26n", "version": "7.1.0"})
        self.assertNotIn("samples", published[0])
        self.assertEqual(published[0]["pva"]["active_fraction"], 0.983)
        assert_public_evidence(self, published[0], "published tracking record")

    def test_summary_reports_each_arm_and_names_excluded_trials(self):
        count = {"kind": "count", "arm": "A", "n": 1, "crossings_total": 41}
        summary = tracking.summarize([self.record(), self.record(error="boom"), count])
        self.assertIn("| C | 7 | 1/1 | 30.00 | 40 |", summary)
        self.assertIn("98%", summary)
        self.assertIn("| A | 41 |", summary)
        self.assertIn("1 invalid trial(s) excluded: C load n=7: boom", summary)

    def test_summary_table_joins_load_and_count_per_arm_at_one_camera_count(self):
        records = [self.record(), self.record(**{"pass": False, "min_fps": 27.5}),
                   self.record(arm="A", pva=None, tegrastats={"gpu_percent": {"mean": 50.0},
                                                               "power_mw": {"mean": 12345}}),
                   {"kind": "count", "arm": "C", "n": 1, "crossings_total": 20},
                   {"kind": "count", "arm": "C", "n": 1, "crossings_total": 21},
                   {"kind": "count", "arm": "A", "n": 1, "crossings_total": 20, "error": "boom"}]
        table = tracking.summary_table(records, 7)
        self.assertIn("| A | NvDCF, package default (CUDA) | 1/1 | 50 | 12.35 | n/a | n/a |", table)
        self.assertIn("| C | NvDCF, PVA feature set on PVA | 1/2 | 40 | n/a | 98% | 20, 21 |", table)
        with self.assertRaisesRegex(tracking.CapacityError, "1 cameras"):
            tracking.summary_table(records, 1)

    def test_pass_table_crosses_arms_with_camera_counts_and_marks_untested_cells(self):
        records = [self.record(), self.record(**{"pass": False}), self.record(arm="A", n=1),
                   self.record(arm="A", n=7, error="boom")]
        self.assertEqual(tracking.pass_table(records).splitlines(),
                         ["| Arm | 1 camera | 7 cameras |", "|---|---:|---:|", "| A | 1/1 | – |", "| C | – | 1/2 |"])
        self.assertEqual(tracking.pass_table([]), "")

    def test_arm_legend_names_each_configuration_and_the_backend_edit(self):
        legend = tracking.arms_table()
        self.assertEqual(len(legend.splitlines()), 2 + len(tracking.ARMS))
        self.assertIn("`configs/config_tracker_NvDCF_pva.yml` with `vpiBackend4DcfTracker: 1` | GPU | `cuda` |", legend)
        self.assertIn("| C | NvDCF, PVA feature set on PVA: `configs/config_tracker_NvDCF_pva.yml` | PVA |", legend)
        self.assertIn("DeepStream 7.0 sample `config_tracker_IOU.yml` | none (no visual tracker) |", legend)
        self.assertIn("| GPU | `pva` |", legend)

    def test_chart_draws_each_arm_at_one_camera_count_and_skips_invalid_trials(self):
        records = [self.record(), self.record(arm="A", tegrastats={"gpu_percent": {"mean": 50.0},
                                                                  "power_mw": {"mean": 12000}}),
                   self.record(arm="B", error="boom"), self.record(arm="D", n=1)]
        svg = tracking.chart(records, 7)
        self.assertEqual(svg.count(">Arm C</text>"), 2)
        self.assertIn(">Arm A</text>", svg)
        self.assertNotIn(">Arm B</text>", svg)
        self.assertNotIn(">Arm D</text>", svg)
        self.assertIn(">12.00</text>", svg)
        with self.assertRaisesRegex(tracking.CapacityError, "8 cameras"):
            tracking.chart(records, 8)

    def test_pva_activity_is_absent_without_a_pva(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(tracking.pva_reading(Path(directory) / "missing"))
            root = Path(directory)
            (root / "runtime_active_time").write_text("1500\n")
            (root / "runtime_status").write_text("active\n")
            before = tracking.pva_reading(root)
        after = {"active_ms": 61500, "status": "suspended"}
        self.assertEqual(tracking.pva_activity(before, after, 120),
                         {"active_ms": 60000, "active_fraction": 0.5, "status_after": "suspended"})
        self.assertIsNone(tracking.pva_activity(None, after, 120))


class CommandLineTests(unittest.TestCase):
    def test_help_names_no_internal_service(self):
        text = tracking.parser().format_help() + "".join(
            action.format_help() for action in tracking.parser()._subparsers._group_actions[0].choices.values())
        self.assertNotRegex(text.lower(), r"\bms\d\b")


if __name__ == "__main__":
    unittest.main()
