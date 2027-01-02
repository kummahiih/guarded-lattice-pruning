"""Verify the GLP-23 fixture's launch rules without importing the model stack."""

from contextlib import redirect_stderr
from io import StringIO
import os
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch


FIXTURE = Path(__file__).resolve().parents[1] / "tests_optional/models/test_bert_adapter.py"


class BertFixtureModeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = runpy.run_path(str(FIXTURE))

    def test_default_and_mistyped_flag_still_check_the_profile(self):
        for env in ({}, {"GLP23_LOCAL_DEV": "0"}, {"GLP23_LOCAL_DEV": "yes"}):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                with self.assertRaisesRegex(RuntimeError, "GLP-22 framework hold"):
                    self.fixture["_check_launch"]()

    def test_development_cannot_override_supplied_review_inputs(self):
        for key in ("GLP_FRAMEWORK_PROFILE", "GLP_FRAMEWORK_INVENTORY"):
            env = {"GLP23_LOCAL_DEV": "1", key: "external.json"}
            with self.subTest(key=key), patch.dict(os.environ, env, clear=True):
                with self.assertRaisesRegex(RuntimeError, "separately"):
                    self.fixture["_check_launch"]()

    def test_local_fixture_is_labelled_and_keeps_offline_controls(self):
        output = StringIO()
        env = {"GLP23_LOCAL_DEV": "1", "HF_TOKEN": "fixture", "CUDA_VISIBLE_DEVICES": "0"}
        with patch.dict(os.environ, env, clear=True), redirect_stderr(output):
            self.fixture["_check_launch"]()
            clean = self.fixture["_environment"]("fresh")
        self.assertIn("local development only", output.getvalue())
        self.assertEqual(clean["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(clean["HF_HUB_OFFLINE"], "1")
        self.assertEqual(clean["USE_HUB_KERNELS"], "0")
        self.assertNotIn("HF_TOKEN", clean)
        self.assertNotIn("GLP23_LOCAL_DEV", clean)
