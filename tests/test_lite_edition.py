"""Verify HarnessDrift Lite ships share/world and never leaks Pro-only modules (stdlib unittest)."""
from __future__ import annotations

import importlib
import unittest

import harnessdrift
from harnessdrift.cli import build_parser


class TestLiteEditionBoundaries(unittest.TestCase):
    def test_lite_edition_marker_and_shared_index_exports(self) -> None:
        self.assertEqual(harnessdrift.__edition__, "lite")
        for name in (
            "build_share_payload",
            "compare_local_to_world",
            "query_world_index",
            "submit_share_payload",
            "validate_share_payload",
        ):
            self.assertTrue(hasattr(harnessdrift, name), f"Missing Lite export: {name}")

    def test_lite_does_not_ship_pro_modules(self) -> None:
        for pro_module in ("alias_watch", "retirements", "replay", "html_report", "bisect", "calibration"):
            with self.assertRaises(ModuleNotFoundError):
                importlib.import_module(f"harnessdrift.{pro_module}")

    def test_lite_cli_has_share_world_and_no_pro_subcommands(self) -> None:
        parser = build_parser()
        sub_names = set()
        for action in parser._actions:
            if hasattr(action, "choices") and isinstance(action.choices, dict):
                sub_names.update(action.choices.keys())
        self.assertTrue({"analyze", "fingerprint", "paired", "share", "world"}.issubset(sub_names))
        for pro_cmd in ("alias-check", "retirements", "replay", "bisect", "calibrate"):
            self.assertNotIn(pro_cmd, sub_names)


if __name__ == "__main__":
    unittest.main()
