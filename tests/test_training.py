import argparse
import contextlib
import csv
import io
import shutil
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

    def test_nonfinite_images_are_not_converted_to_ordinary_pixels(self):
        for value in (float('nan'), float('inf'), -float('inf')):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'finite'):
                pixels = self.images.clone()
                pixels[0, 0, 0, 0] = value
                evaluate.uint8_rgb(pixels)

    def test_finite_rgb_values_are_clamped_and_rounded(self):
        samples = torch.tensor([-1.2, -1.0, 0.0, 1.0, 1.2])
        self.assertEqual(evaluate.uint8_rgb(samples).tolist(), [0, 0, 128, 255, 255])

    def bundle(self):
        selected = {kind: self.checkpoints / f'{kind}.pt' for kind in ('vae', 'gan')}
        for kind, file in selected.items():
            file.write_bytes(f'new {kind}'.encode())
        return selected

    def test_publication_rolls_back_after_any_failed_replacement(self):
        selected = self.bundle()
        previous = {'vae.pt': b'old vae', 'gan.pt': b'old gan', 'evaluation.json': b'{}'}
        replace = Path.replace
        for originals in (previous, {}):
            for failed in previous:
                with self.subTest(previous=bool(originals), failed=failed), tempfile.TemporaryDirectory() as tmp:
                    target = Path(tmp)
                    for name, old in originals.items():
                        (target / name).write_bytes(old)
                    failed_once = False

                    def interrupt(path, dest, reject=target / failed):
                        nonlocal failed_once
                        if dest == reject and not failed_once:
                            failed_once = True
                            raise OSError('interrupted replacement')
                        return replace(path, dest)

                    with patch.object(Path, 'replace', interrupt), self.assertRaisesRegex(OSError, 'interrupted'):
                        evaluate.publish(target, selected, {'test': 1})
                    self.assertEqual({p.name: p.read_bytes() for p in target.iterdir()}, originals)
                    evaluate.publish(target, selected, {'test': 2})
                    for kind, file in selected.items():
                        self.assertEqual((target / f'{kind}.pt').read_bytes(), file.read_bytes())

    def test_unfinished_rollback_blocks_readers_and_writers_until_recovery(self):
        selected = self.bundle()
        previous = {'vae.pt': b'old vae', 'gan.pt': b'old gan',
                    'evaluation.json': b'{"models":{"vae":{"epoch":1},"gan":{"epoch":2}}}'}
        for name, old in previous.items():
            (self.output / name).write_bytes(old)
        replace = Path.replace
        interrupted = False

        def interrupt(path, dest):
            nonlocal interrupted
            if dest == self.output / 'gan.pt':
                interrupted = True
            if interrupted:
                raise OSError('disk unavailable')
            return replace(path, dest)

        with patch.object(Path, 'replace', interrupt), self.assertRaises(OSError):
            evaluate.publish(self.output, selected, {'test': 1})
        options = argparse.Namespace(threads=1, saved=True, artifacts=self.output, weights=None)
        with patch.object(evaluate, 'load_images', side_effect=AssertionError('mixed results')), \
                self.assertRaisesRegex(RuntimeError, 'recover'):
            evaluate.evaluate(options)
        with self.assertRaisesRegex(RuntimeError, 'recover'):
            evaluate.publish(self.output, selected, {'test': 2})
        evaluate.recover(self.output)
        for name, old in previous.items():
            self.assertEqual((self.output / name).read_bytes(), old)
        evaluate.publish(self.output, selected, {'test': 3})
        self.assertEqual((self.output / 'vae.pt').read_bytes(), b'new vae')

    def test_reader_refuses_a_bundle_replaced_during_snapshot(self):
        selected = self.bundle()
        evaluate.publish(self.output, selected, {'test': 1})
        copy = shutil.copyfile
        updated = False

        def update(src, dest):
            nonlocal updated
            result = copy(src, dest)
            if src == self.output / 'vae.pt' and not updated:
                updated = True
                selected['vae'].write_bytes(b'changed')
                evaluate.publish(self.output, selected, {'test': 2})
            return result

        with (
            patch.object(shutil, 'copyfile', update),
            self.assertRaisesRegex(RuntimeError, 'changed'),
            evaluate.saved_snapshot(self.output),
        ):
            self.fail('accepted files from different runs')
        with evaluate.saved_snapshot(self.output) as saved:
            self.assertEqual((saved / 'vae.pt').read_bytes(), b'changed')

    def test_backup_error_leaves_live_files_alone(self):
        selected = self.bundle()
        evaluate.publish(self.output, selected, {'test': 1})
        before = {p.name: p.read_bytes() for p in self.output.iterdir() if p.is_file()}
        copy = shutil.copyfile

        def stop(src, dest):
            if src == self.output / 'vae.pt':
                raise OSError('backup failed')
            return copy(src, dest)

        with patch.object(shutil, 'copyfile', stop), self.assertRaisesRegex(OSError, 'backup failed'):
            evaluate.publish(self.output, selected, {'test': 2})
        self.assertEqual({p.name: p.read_bytes() for p in self.output.iterdir() if p.is_file()}, before)
        with evaluate.saved_snapshot(self.output) as saved:
            self.assertEqual((saved / 'evaluation.json').read_bytes(), before['evaluation.json'])
