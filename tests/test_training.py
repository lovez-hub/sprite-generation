import argparse
import contextlib
import csv
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import evaluate
import train
from models import LATENT_DIM, VAE

ROOT = Path(__file__).resolve().parents[1]


class TrainingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / 'artifacts'
        self.checkpoints = self.root / 'checkpoints'
        self.checkpoints.mkdir()
        (self.output / 'grids').mkdir(parents=True)
        self.images = torch.zeros(4, 3, 32, 32)
        torch.set_num_threads(1)

    def test_published_models_can_generate_deterministic_rgb_samples(self):
        for kind in ('vae', 'gan'):
            model = evaluate.load_model(kind, ROOT / f'artifacts/{kind}.pt')
            with torch.inference_mode():
                first = evaluate.generate(model, kind, evaluate.noise(4, 91))
                second = evaluate.generate(model, kind, evaluate.noise(4, 91))
            self.assertEqual(tuple(first.shape), (4, 3, 32, 32))
            self.assertTrue(torch.isfinite(first).all())
            self.assertLessEqual(first.abs().max().item(), 1)
            torch.testing.assert_close(first, second)

    def test_mismatched_noise_is_never_silently_truncated(self):
        with self.assertRaisesRegex(ValueError, 'noise'):
            train.evaluate_vae(VAE(), self.images, torch.zeros(2, LATENT_DIM), 2)

    def test_training_needs_no_test_split(self):
        args = argparse.Namespace(seed=2026, epochs=1, batch_size=2, interval=1, patience=1,
                                  checkpoints=self.checkpoints, artifacts=self.output)
        with patch.object(train, 'ROOT', self.root), contextlib.redirect_stdout(io.StringIO()):
            train.fit('vae', {'train': self.images, 'val': self.images}, args)
        with (self.output / 'vae.csv').open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 1)
        self.assertIn('val_loss', rows[0])
        self.assertNotIn('test_loss', rows[0])
        self.assertTrue((self.checkpoints / 'vae_e001.pt').is_file())

    def test_invalid_calculation_options_fail_before_io(self):
        for option in ('epochs', 'interval', 'batch-size', 'threads', 'patience'):
            with self.subTest(option=option), patch.object(train, 'ROOT', self.root), \
                    patch.object(sys, 'argv', ['train.py', '--' + option, '0']), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as failure:
                train.main()
            self.assertEqual(failure.exception.code, 2)

    def test_missing_model_never_replaces_selected_weights(self):
        (self.checkpoints / 'vae_e001.pt').write_bytes(b'candidate')
        original = self.output / 'vae.pt'
        original.write_bytes(b'previous')
        options = argparse.Namespace(threads=1, weights=None, checkpoints=self.checkpoints,
                                     artifacts=self.output, saved=False)
        rows = [{'split': name} for name in ('val', 'val', 'test', 'test')]
        with patch.object(evaluate, 'ROOT', self.root), \
                patch.object(evaluate, 'load_images', return_value=(rows, self.images)), \
                patch.object(evaluate, 'load_model'), patch.object(evaluate, 'prepare_fid'), \
                patch.object(evaluate, 'generate'), patch.object(evaluate, 'score', return_value=0.25), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(FileNotFoundError):
            evaluate.evaluate(options)
        self.assertEqual(original.read_bytes(), b'previous')

    def test_failed_test_metric_keeps_previous_results(self):
        options = argparse.Namespace(threads=1, weights=None, checkpoints=self.checkpoints,
                                     artifacts=self.output, saved=False)
        for kind in ('vae', 'gan'):
            (self.checkpoints / f'{kind}_e001.pt').write_bytes((ROOT / f'artifacts/{kind}.pt').read_bytes())
            (self.output / f'{kind}.pt').write_bytes(b'previous')
        rows = [{'split': name} for name in ('val', 'val', 'test', 'test')]
        with patch.object(evaluate, 'ROOT', self.root), \
                patch.object(evaluate, 'load_images', return_value=(rows, self.images)), \
                patch.object(evaluate, 'prepare_fid'), \
                patch.object(evaluate, 'score', side_effect=[0.1, 0.2, float('nan'), 0.4, 0.5, 0.6]), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
            evaluate.evaluate(options)
        for kind in ('vae', 'gan'):
            self.assertEqual((self.output / f'{kind}.pt').read_bytes(), b'previous')
