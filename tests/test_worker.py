import io
import sys
from urllib.error import HTTPError
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from generate import GraphError, aligned_frames, build_graph, run_graph
from worker import upload


class WorkerTests(unittest.TestCase):
    def test_missing_rife_can_fall_back_without_exposing_server_text(self):
        body = b"""{"error":{"details":"Node ID '#rife'","message":"private"},"node_errors":{}}"""
        error = HTTPError("http://localhost", 400, "invalid", {}, io.BytesIO(body))
        with patch("generate.comfy_request", side_effect=error), self.assertRaises(GraphError) as caught:
            run_graph({"rife": {"class_type": "RIFE VFI"}}, 81, 0)
        self.assertEqual(caught.exception.node, "rife")
        self.assertNotIn("private", str(caught.exception))

    def test_missing_required_node_is_fatal(self):
        body = b'{"node_errors":{"sample":{"errors":[]}}}'
        error = HTTPError("http://localhost", 400, "invalid", {}, io.BytesIO(body))
        with patch("generate.comfy_request", side_effect=error), self.assertRaises(GraphError) as caught:
            run_graph({"sample": {"class_type": "WanVideoSampler"}}, 81, 0)
        self.assertEqual(caught.exception.node, "sample")

    def test_windows(self):
        for seconds, frames in [(0.5, 81), (81 / 25, 81), (3.241, 153), (153 / 25, 153),
                                (153 / 25 + .001, 225), (50, 1305)]:
            with self.subTest(seconds=seconds):
                self.assertEqual(aligned_frames(seconds), frames)

    def test_retry_upload(self):
        send = Mock(side_effect=[(28, 0), (0, 429), (0, 503), (0, 200)])
        sleep = Mock()
        upload("https://example.test", Path("video.mp4"), send=send, sleep=sleep)
        self.assertEqual(send.call_count, 4)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [1, 2, 4])

    def test_refusal_and_maximum_attempts(self):
        for response, attempts in [((0, 403), 1), ((0, 503), 4), ((35, 403), 1)]:
            send = Mock(return_value=response)
            with self.assertRaisesRegex(RuntimeError, "upload S3 echec"):
                upload("https://example.test", Path("video.mp4"), send=send, sleep=Mock())
            self.assertEqual(send.call_count, attempts)

    def test_global_upload_deadline(self):
        send = Mock(return_value=(28, 0))
        clock = Mock(side_effect=[0, 0, 960, 960])
        with self.assertRaises(RuntimeError):
            upload("https://example.test", Path("video.mp4"), send=send, clock=clock, sleep=Mock())
        send.assert_called_once()

    def test_graph_options(self):
        for arch, vram, rife, attention, blocks in [
            ("12.0", 32768, True, "sageattn", 10), ("8.9", 24564, False, "sdpa", 20),
        ]:
            graph = build_graph("img", "wav", "out", 720, 1280, 153, arch, vram, rife, 4)
            self.assertEqual(graph["model"]["inputs"]["attention_mode"], attention)
            self.assertEqual(graph["swap"]["inputs"]["blocks_to_swap"], blocks)
            self.assertEqual(graph["sample"]["inputs"]["steps"], 4)
            self.assertEqual(graph["video"]["inputs"]["frame_rate"], 50 if rife else 25)
            self.assertEqual("rife" in graph, rife)


    @patch.dict("os.environ", {"IT_ATTENTION": "sdpa", "IT_BLOCKSWAP": "40"})
    def test_gpu_settings_override_detected_defaults(self):
        graph = build_graph("img", "wav", "out", 720, 1280, 153, "12.0", 32768, False, 4)
        self.assertEqual(graph["model"]["inputs"]["attention_mode"], "sdpa")
        self.assertEqual(graph["swap"]["inputs"]["blocks_to_swap"], 40)
