"""Lifecycle and CLI contract checks without an actual CUDA runtime."""
import argparse
import importlib.util
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, call, patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("local_services", ROOT / "scripts/local_services.py")
manager = importlib.util.module_from_spec(spec)
spec.loader.exec_module(manager)


class ManagedServices(unittest.TestCase):
    def setUp(self):
        self.args = argparse.Namespace(model="cineevolve-final", policy_url="http://127.0.0.1:18000",
                                       flux_url="http://127.0.0.1:18080", local=True)

    def test_no_managed_process_for_existing_services(self):
        self.args.local = False
        check = Mock()
        with patch.object(manager, "launch_specs") as specs, manager.services(self.args, check):
            specs.assert_not_called()
            check.assert_called_once_with(self.args)

    def test_validate_target_and_devices_before_startup(self):
        for value in ("0", "0,0", "1,01", "-1,2"):
            with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=value), self.assertRaises(ValueError):
                manager.launch_specs(self.args)
        self.args.flux_url = "http://127.0.0.1:18081"
        with self.assertRaisesRegex(ValueError, "custom services"):
            manager.launch_specs(self.args)

    def test_managed_cleanup_on_startup_or_generation_failure(self):
        for failure in ("startup", "generation", "none"):
            processes = [Mock(pid=i) for i in (123, 456)]
            for proc in processes:
                proc.poll.return_value = None
            check = Mock()
            if failure == "startup":
                processes[1].poll.return_value = 1
            specs = [("policy", ["a"], {}), ("image", ["b"], {})]
            with tempfile.TemporaryDirectory() as tmp, patch.object(manager, "ROOT", Path(tmp)), \
                    patch.object(manager, "launch_specs", return_value=specs), \
                    patch.object(manager.subprocess, "Popen", side_effect=processes) as popen, \
                    patch.object(manager, "stop_children") as stop:
                try:
                    with manager.services(self.args, check):
                        self.assertNotEqual(failure, "startup")
                        if failure == "generation":
                            raise RuntimeError("test failure")
                except RuntimeError as exc:
                    self.assertIn({"startup": "image exited", "generation": "test failure"}[failure], str(exc))
                for call in popen.call_args_list:
                    self.assertTrue(call.kwargs["start_new_session"])
                stop.assert_called_once_with(processes)
                self.assertEqual(check.call_count, int(failure != "startup"))

    @unittest.skipUnless(os.name == "posix", "POSIX process groups")
    def test_cleanup_when_group_leader_exits_first(self):
        child = Mock(pid=427)
        child.poll.return_value = 0
        with patch.object(manager.os, "killpg") as kill, patch.object(manager.time, "sleep"), \
                patch.object(manager.time, "monotonic", side_effect=[0, 1, 21]):
            manager.stop_children([child])
        self.assertEqual(kill.call_args_list, [call(427, manager.signal.SIGTERM), call(427, 0),
                                             call(427, manager.signal.SIGKILL)])
        child.wait.assert_called_once_with()

    @unittest.skipUnless(os.name == "posix", "POSIX process groups")
    def test_cleanup_does_not_force_a_finished_group(self):
        child = Mock(pid=428)
        with patch.object(manager.os, "killpg", side_effect=[None, ProcessLookupError]) as kill, \
                patch.object(manager.time, "sleep"):
            manager.stop_children([child])
        self.assertEqual(kill.call_args_list, [call(428, manager.signal.SIGTERM), call(428, 0)])
        child.wait.assert_called_once_with()

    @unittest.skipUnless(os.name == "posix", "POSIX process groups")
    def test_interrupt_is_forwarded_and_previous_handlers_are_restored(self):
        import signal
        child = Mock(pid=429)
        child.poll.return_value = None
        old = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
        with tempfile.TemporaryDirectory() as tmp, patch.object(manager, "ROOT", Path(tmp)), \
                patch.object(manager, "launch_specs", return_value=[("policy", ["a"], {})]), \
                patch.object(manager.subprocess, "Popen", return_value=child), \
                patch.object(manager.os, "killpg", side_effect=[None, ProcessLookupError]) as kill:
            with self.assertRaises(KeyboardInterrupt), manager.services(self.args, Mock()):
                signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
            self.assertEqual(kill.call_args_list[0], call(child.pid, signal.SIGTERM))
            for sig in old:
                self.assertEqual(signal.getsignal(sig), old[sig])

    @unittest.skipUnless(os.name == "posix", "POSIX process groups")
    def test_interrupt_before_popen_returns_reaps_all_started_sessions(self):
        popen = subprocess.Popen
        command = [sys.executable, "-I", "-S", "-c", "import time; time.sleep(60)"]
        specs = [(name, command, os.environ.copy()) for name in ("policy", "image")]
        for sig, index in ((signal.SIGINT, 1), (signal.SIGTERM, 2)):
            previous = signal.getsignal(sig)
            children = []
            check = Mock()

            def launch(*args, **kwargs):
                child = popen(*args, **kwargs)
                # Reap even an unregistered child if the regression returns.
                self.addCleanup(child.wait)
                self.addCleanup(child.kill)
                children.append(child)
                if len(children) == index:
                    self.assertTrue(callable(signal.getsignal(sig)))
                    signal.raise_signal(sig)
                return child

            with self.subTest(sig=sig), tempfile.TemporaryDirectory() as tmp, \
                    patch.object(manager, "ROOT", Path(tmp)), \
                    patch.object(manager, "launch_specs", return_value=specs), \
                    patch.object(manager.subprocess, "Popen", side_effect=launch):
                with self.assertRaises(KeyboardInterrupt), manager.services(self.args, check):
                    self.fail("Startup continued after interrupt")
                check.assert_not_called()
                self.assertEqual([child.returncode for child in children], [-signal.SIGTERM] * index)
                self.assertEqual(signal.getsignal(sig), previous)

    @unittest.skipUnless(hasattr(signal, "SIGHUP"), "POSIX hangup")
    def test_hangup_cleans_up_owned_sessions_during_startup_and_inference(self):
        previous = signal.signal(signal.SIGHUP, signal.SIG_DFL)
        self.addCleanup(signal.signal, signal.SIGHUP, previous)
        for during_launch in (True, False):
            child = Mock(pid=429)

            def launch(*args, **kwargs):
                if during_launch:
                    signal.getsignal(signal.SIGHUP)(signal.SIGHUP, None)
                return child

            with self.subTest(during_launch=during_launch), tempfile.TemporaryDirectory() as tmp, \
                    patch.object(manager, "ROOT", Path(tmp)), \
                    patch.object(manager, "launch_specs", return_value=[("policy", ["a"], {})]), \
                    patch.object(manager.subprocess, "Popen", side_effect=launch), \
                    patch.object(manager.os, "killpg", side_effect=[None, ProcessLookupError]) as kill:
                child.poll.return_value = None
                with self.assertRaises(KeyboardInterrupt), manager.services(self.args, Mock()):
                    self.assertFalse(during_launch)
                    signal.getsignal(signal.SIGHUP)(signal.SIGHUP, None)
                kill.assert_any_call(child.pid, signal.SIGTERM)
                child.wait.assert_called_once_with()
                self.assertEqual(signal.getsignal(signal.SIGHUP), signal.SIG_DFL)

    @unittest.skipUnless(hasattr(signal, "SIGHUP"), "POSIX hangup")
    def test_nohup_keeps_ignoring_hangups(self):
        previous = signal.signal(signal.SIGHUP, signal.SIG_IGN)
        self.addCleanup(signal.signal, signal.SIGHUP, previous)
        with tempfile.TemporaryDirectory() as tmp, patch.object(manager, "ROOT", Path(tmp)), \
                patch.object(manager, "launch_specs", return_value=[]):
            with manager.services(self.args, Mock()):
                self.assertEqual(signal.getsignal(signal.SIGHUP), signal.SIG_IGN)
        self.assertEqual(signal.getsignal(signal.SIGHUP), signal.SIG_IGN)

    def test_readmes_keep_same_commands(self):
        en, zh = [(ROOT / file).read_text(encoding="utf-8") for file in ("README.md", "README.zh-CN.md")]
        pattern = r"`{3}bash\n(.*?)`{3}"
        blocks = re.findall(pattern, en, re.DOTALL)
        self.assertTrue(blocks)
        self.assertEqual(blocks, re.findall(pattern, zh, re.DOTALL))
