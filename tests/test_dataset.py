import csv
import hashlib
import io
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image

from collect_data import COMMIT, RELEASE, collect, group_variants
from models import load_images

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ['path', 'group', 'label', 'source', 'sha256']


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


class DatasetTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.data = self.root / 'data'
        self.rows = []
        for i, original in enumerate(sorted((ROOT / 'samples').glob('*/*.png'))):
            path = self.data / 'images' / original.parent.name / original.name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, path)
            with Image.open(path) as image:
                digest = hashlib.sha256(image.convert('RGB').tobytes()).hexdigest()
            self.rows.append({
                'path': path.relative_to(self.root).as_posix(),
                'group': str(i), 'label': original.parent.name,
                'source': original.name, 'sha256': digest, 'split': ('train', 'val', 'test')[i % 3],
            })
        self.write_rows()

    def write_rows(self):
        write_csv(self.data / 'manifest.csv', self.rows, FIELDS)
        write_csv(self.data / 'split.csv', self.rows, [*FIELDS, 'split'])

    def test_loading_checks_shapes_and_ranges(self):
        rows, images = load_images(self.root)
        self.assertEqual(len(rows), 6)
        self.assertEqual(tuple(images.shape), (6, 3, 32, 32))
        self.assertTrue(images.min() >= -1 and images.max() <= 1)

    def test_training_does_not_read_held_out_pixels(self):
        (self.root / self.rows[2]['path']).unlink()
        rows, images = load_images(self.root, splits={'train', 'val'})
        self.assertEqual({r['split'] for r in rows}, {'train', 'val'})
        self.assertEqual(len(images), 4)

    def test_tampering_with_pixels_fails_before_training(self):
        shutil.copyfile(self.root / self.rows[1]['path'], self.root / self.rows[0]['path'])
        with self.assertRaisesRegex(ValueError, 'checksum'):
            load_images(self.root)

    def test_duplicate_pixels_are_rejected(self):
        self.rows[1]['sha256'] = self.rows[0]['sha256']
        self.write_rows()
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            load_images(self.root)

    def test_no_group_can_cross_splits(self):
        self.rows[1]['group'] = self.rows[0]['group']
        self.write_rows()
        with self.assertRaisesRegex(ValueError, 'group'):
            load_images(self.root)

    def test_split_cannot_drift_from_manifest(self):
        self.rows[0]['label'] = 'monster'
        write_csv(self.data / 'split.csv', self.rows, [*FIELDS, 'split'])
        with self.assertRaisesRegex(ValueError, 'manifest'):
            load_images(self.root)

    def test_unknown_partition_is_rejected(self):
        self.rows[0]['split'] = 'training'
        self.write_rows()
        with self.assertRaisesRegex(ValueError, 'split'):
            load_images(self.root)

    def test_partial_split_is_rejected(self):
        write_csv(self.data / 'split.csv', self.rows[:-1], [*FIELDS, 'split'])
        with self.assertRaisesRegex(ValueError, 'manifest'):
            load_images(self.root)

    def test_image_paths_are_confined_to_dataset(self):
        self.rows[0]['path'] = 'data/images/../../other.png'
        self.write_rows()
        with self.assertRaisesRegex(ValueError, 'path'):
            load_images(self.root)

    def test_archive_cannot_write_outside_image_directory(self):
        archive = self.root / 'bad.zip'
        data = io.BytesIO()
        Image.new('RGB', (32, 32), 'red').save(data, format='PNG')
        with zipfile.ZipFile(archive, 'w') as file:
            file.comment = COMMIT.encode()
            file.writestr('folder/ARTISTS.md', 'test')
            file.writestr(f'folder/{RELEASE}/item/../../outside.png', data.getvalue())
        with self.assertRaisesRegex(ValueError, 'path'):
            collect(archive, self.root)
        self.assertFalse((self.data / 'outside.png').exists())

    def test_transitive_family_and_mask_matches_stay_together(self):
        rows = [
            {'source': 'A', 'mask': '1', 'family': 'alpha'},
            {'source': 'B', 'mask': '1', 'family': 'beta'},
            {'source': 'C', 'mask': '2', 'family': 'beta'},
            {'source': 'D', 'mask': '3', 'family': 'delta'},
        ]
        group_variants(rows)
        self.assertEqual(len({r['group'] for r in rows[:3]}), 1)
        self.assertNotEqual(rows[0]['group'], rows[3]['group'])
