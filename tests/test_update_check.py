"""
The update check sends a request to Hugging Face each time a released model loads. It is off unless
STEPPE_CHECK_UPDATES=1, so an offline or shared ComfyUI makes no request.

Usage (no ComfyUI, no torch):
    python -m unittest tests/test_update_check.py
"""

import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def load_catalog():
    spec = importlib.util.spec_from_file_location("steppe_catalog_under_test", REPOSITORY_ROOT / "steppe" / "catalog.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class UpdateCheckTest(unittest.TestCase):
    def setUp(self):
        self.calls = []
        hub = types.ModuleType("huggingface_hub")

        def hf_hub_download(**kwargs):
            self.calls.append(kwargs)
            raise OSError("offline")

        hub.hf_hub_download = hf_hub_download
        patcher = mock.patch.dict(sys.modules, {"huggingface_hub": hub})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.catalog = load_catalog()

    def test_no_request_by_default(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STEPPE_CHECK_UPDATES", None)
            self.catalog.report_updates("TensorForger/Steppe-Flux.2", "model.safetensors", "1.0")
        self.assertEqual(self.calls, [])

    def test_no_request_for_other_values(self):
        for value in ("", "0", "false", "no"):
            with mock.patch.dict(os.environ, {"STEPPE_CHECK_UPDATES": value}):
                self.catalog.report_updates("TensorForger/Steppe-Flux.2", "model.safetensors", "1.0")
        self.assertEqual(self.calls, [])

    def test_request_when_enabled(self):
        with mock.patch.dict(os.environ, {"STEPPE_CHECK_UPDATES": "1"}):
            self.catalog.report_updates("TensorForger/Steppe-Flux.2", "model.safetensors", "1.0")
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.calls[0]["repo_id"], "TensorForger/Steppe-Flux.2")


if __name__ == "__main__":
    unittest.main()
