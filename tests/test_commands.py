from concurrent.futures import ThreadPoolExecutor
from io import BytesIO, StringIO
from queue import Queue
from unittest import TestCase
from unittest.mock import Mock, call, patch

from tts_core import const
from tts_core.bridge import Bridge, CommandQueue
from tts_core.protocol import CancelCommand, ConsumedCommand
from tts_core.runtime import SpeechRuntime, VoXtreamAPI


class CommandLoopTests(TestCase):
    def test_bridge_validates_once_and_preserves_pending_command_on_eof(self):
        queue = CommandQueue()
        bridge = Bridge(queue, StringIO())
        line = b'{"action":"speak","id":"a","params":{"text":"Hello","language":"en","voice":"male","cleanup":true}}\n'
        runtime = SpeechRuntime(queue, VoXtreamAPI(bridge.emit))
        self.addCleanup(runtime.api.close)
        with (
            patch.object(bridge, "parse_command", wraps=bridge.parse_command) as parse,
            patch.object(queue, "put", wraps=queue.put) as put,
            patch.object(runtime.api, "speak") as speak,
        ):
            bridge.read(BytesIO(line))
            runtime.main()
        parse.assert_called_once_with(line)
        command = put.call_args.args[0]
        speak.assert_called_once_with("a", command.params)
        self.assertIs(speak.call_args.args[1], command.params)
        self.assertIsNone(queue.get())

    def test_invalid_input_never_reaches_the_queue(self):
        for line in (b"\xff", b" " * const.MAX_INPUT_BYTES + b"\n", b'{"action":"skip","id":"a","sentenceIndex":-1}'):
            with self.subTest(length=len(line)):
                bridge = Bridge(CommandQueue(), StringIO())
                with self.assertLogs("tts_core.bridge", level="ERROR"):
                    bridge.read(BytesIO(line))
                self.assertEqual(bridge.exit_code, 2)
                self.assertIsNone(bridge.queue.get())

    def test_disconnect_releases_waiting_producer_and_discards_pending_command(self):
        stream = Mock()
        stream.write.side_effect = BrokenPipeError
        queue = CommandQueue()
        bridge = Bridge(queue, stream)
        self.assertTrue(queue.put(CancelCommand(id="old")))
        with ThreadPoolExecutor(max_workers=1) as pool:
            producer = pool.submit(queue.put, ConsumedCommand(id="old"))
            with self.assertRaises(BrokenPipeError):
                bridge.emit({"event": "completed", "id": "old"})
            self.assertFalse(producer.result(timeout=2))
        self.assertEqual(bridge.exit_code, 1)
        self.assertIsNone(queue.get())

    def test_command_error_is_reported_without_leaking_input_and_loop_continues(self):
        events = []
        runtime = SpeechRuntime(CommandQueue(), VoXtreamAPI(events.append))
        self.addCleanup(runtime.api.close)
        bridge = Bridge(runtime.queue, StringIO())
        source = BytesIO(b'{"action":"cancel","id":"first"}\n{"action":"cancel","id":"next"}\n')
        with (
            patch.object(runtime.api, "cancel", side_effect=[ValueError("private text"), None]) as cancel,
            self.assertLogs("tts_core.runtime", level="ERROR") as logs,
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            reader = pool.submit(bridge.read, source)
            runtime.main()
            reader.result(timeout=2)
        self.assertEqual(cancel.call_args_list, [call("first"), call("next")])
        self.assertEqual(len(events), 1)
        self.assertEqual((events[0]["id"], events[0]["event"]), ("first", "error"))
        self.assertIn("ValueError", logs.output[0])
        self.assertNotIn("private text", str(logs.output) + str(events))

    def test_model_error_is_reported_and_next_speak_still_works(self):
        events = Queue()
        engine = Mock(sample_rate=24_000)
        engine.iter_pcm.side_effect = [RuntimeError("private text"), (frame for frame in [b"\x01\x02"])]
        runtime = SpeechRuntime(CommandQueue(), VoXtreamAPI(events.put, lambda: engine))
        self.addCleanup(runtime.api.close)
        bridge = Bridge(runtime.queue, StringIO())
        params = b'{"text":"Hello","language":"en","voice":"male","cleanup":true}'
        with ThreadPoolExecutor(max_workers=1) as pool:
            loop = pool.submit(runtime.main)
            try:
                with self.assertLogs("tts_core.runtime", level="ERROR") as logs:
                    bridge.dispatch(b'{"id":"a","action":"speak","params":' + params + b'}')
                    self.assertEqual(events.get(timeout=2)["event"], "started")
                    failure = events.get(timeout=2)
                self.assertEqual(failure["event"], "error")
                self.assertNotIn("private text", str(failure) + str(logs.output))
                bridge.dispatch(b'{"id":"b","action":"speak","params":' + params + b'}')
                self.assertEqual([events.get(timeout=2)["event"] for _ in range(3)], ["started", "audio", "completed"])
            finally:
                runtime.queue.close()
                loop.result(timeout=2)
