"""Desktop staging and launch failure paths without network or optional dependencies."""

from contextlib import redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from _minilm_fixture import model_files
from guarded_lattice_pruning import _minilm_desktop as desktop
from guarded_lattice_pruning.minilm_preflight import MODEL, _TINY


TOOLS = Path(__file__).resolve().parents[1] / "tools"


class DesktopTests(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(TemporaryDirectory()))
        with patch.object(sys, "path", sys.path.copy()):
            self.script = runpy.run_path(str(TOOLS / "prepare_minilm.py"))
        self.enterContext(redirect_stdout(StringIO()))

    def test_download_is_bounded_and_revision_pinned(self):
        download = self.script["download"]
        with patch.dict(download.__globals__) as scope:
            opener = self.enterContext(patch("urllib.request.OpenerDirector.open"))
            opener.return_value = BytesIO(b"abc")
            self.assertEqual(download(MODEL, "config.json", 3), b"abc")
            url = opener.call_args.args[0].full_url
            self.assertEqual(url, f"https://huggingface.co/{MODEL[0]}/resolve/{MODEL[1]}/config.json")
            opener.return_value = BytesIO(b"abcd")
            with self.assertRaisesRegex(ValueError, "length"):
                download(MODEL, "config.json", 3)
            for url in ("http://huggingface.co/", "https://hf.co.example.org/", "https://localhost/"):
                with self.assertRaisesRegex(ValueError, "redirect"):
                    scope["_HubRedirect"]().redirect_request(None, None, 302, "", {}, url)

    def test_bad_config_does_not_publish_a_snapshot(self):
        with self.assertRaisesRegex(ValueError, "unexpected MiniLM file"):
            self.script["prepare"](self.base, False, lambda *_: b"x" * 612)
        self.assertEqual(list(self.base.iterdir()), [])

    def test_read_only_cache_checked_every_time(self):
        def fake_model(root, fetch):
            directory = root / "model"
            directory.mkdir()
            for name, content in model_files().items():
                (directory / name).write_bytes(content)
            return {}

        prepare = self.script["prepare"]
        with (patch.dict(prepare.__globals__, _model=fake_model),
              patch.object(desktop, "_MINILM", _TINY)):
            prepare(self.base, False)
            root = self.base / "encoder"
            desktop.verify(root, dataset=False)
            with patch.dict(prepare.__globals__, _model=self.fail):
                prepare(self.base, False)
            receipt = json.loads((root / "model.json").read_bytes())
            self.assertIn("no independent review", receipt["license_review"])
            weights = root / "model/model.safetensors"
            self.assertEqual(weights.stat().st_mode & 0o222, 0)
            weights.chmod(0o600)
            weights.write_bytes(bytes(weights.stat().st_size))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                prepare(self.base, False)

    def test_missing_receipt_and_mixed_review_stop_before_loading(self):
        def launch(*options, **env):
            result = subprocess.run(
                [sys.executable, "-IBS", str(TOOLS / "run_minilm_trial.py"), *options],
                cwd=self.base, env=dict(HOME=str(self.base), **env), text=True, capture_output=True,
                timeout=10,
            )
            self.assertNotEqual(result.returncode, 0)
            return result.stderr

        self.assertIn("--desktop", launch())
        self.assertIn("prepare_minilm.py", launch("--desktop"))
        self.assertIn("framework review", launch("--desktop", GLP_FRAMEWORK_PROFILE="external"))
