"""Path-only integration checks; no real datasets, checkpoints or GPU required."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import os

from project_paths import input_root, legacy_path, REPO


class ReleasePathTests(unittest.TestCase):
    def launch(self, root, modality, input_dir=None, output_dir=None, dry=False):
        cmd = [sys.executable, str(REPO / 'run_experiment.py'), 'run', modality,
               f'experiments/support/{modality}/scan_model_collection.py']
        if input_dir is not None:
            cmd += ['--input-root', str(input_dir)]
        if output_dir is not None:
            cmd += ['--output-root', str(output_dir)]
        if dry:
            cmd += ['--dry-run']
        env = os.environ.copy()
        env.pop('PRF_INPUT_ROOT', None)
        return subprocess.run(cmd, cwd=root, env=env, text=True, capture_output=True, timeout=30)

    def test_repository_relative_defaults(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(Path(input_root()), REPO / 'external_data')
        with tempfile.TemporaryDirectory() as td:
            result = self.launch(td, 'vision', dry=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(str(REPO / 'external_data'), result.stdout)
            self.assertIn(str(REPO / 'results' / 'vision'), result.stdout)

    def test_actual_isolated_inventory_runs(self):
        with tempfile.TemporaryDirectory(prefix='prf relocation ') as td:
            root = Path(td)
            outputs = root / 'separate results'
            for modality in ('vision', 'nlp'):
                inputs = root / f'{modality} inputs'
                marker = inputs / 'saved_models' / f'{modality}_sample' / 'architecture' / 'aug1' / 'model1' / 'final.pth'
                marker.parent.mkdir(parents=True)
                marker.write_bytes(b'dummy checkpoint for inventory only')
                before = marker.read_bytes()
                result = self.launch(root, modality, inputs, outputs)
                self.assertEqual(result.returncode, 0, result.stderr)
                inventory = outputs / modality / 'model_collection_audit' / 'model_checkpoint_inventory.csv'
                with inventory.open(encoding='utf-8-sig', newline='') as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]['dataset'], f'{modality}_sample')
                self.assertEqual(marker.read_bytes(), before)
                self.assertFalse((inputs / 'model_collection_audit').exists())
            self.assertTrue((outputs / 'vision' / 'model_collection_audit').is_dir())
            self.assertTrue((outputs / 'nlp' / 'model_collection_audit').is_dir())

    def test_reject_input_output_overlap_in_both_directions(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for inputs, outputs in [(root, root / 'out'), (root / 'vision' / 'inputs', root)]:
                result = self.launch(root, 'vision', inputs, outputs, dry=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('disjoint', result.stderr)

    def test_reject_modality_symlink_alias(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            outputs = root / 'out'
            (outputs / 'vision').mkdir(parents=True)
            try:
                (outputs / 'nlp').symlink_to(outputs / 'vision', target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest('Symlinks unavailable')
            result = self.launch(root, 'nlp', root / 'inputs', outputs, dry=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('workspaces must be separate', result.stderr)


if __name__ == '__main__':
    unittest.main()
