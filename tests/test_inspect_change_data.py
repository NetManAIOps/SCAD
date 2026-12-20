import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from scripts.inspect_change_data import read_metadata, summarize


class ChangeDataTest(unittest.TestCase):
    def setUp(self):
        self.files = {
            'faults.csv': 'timestamp,root_cause_node\n9,a\n10,a;b\n26,c\n',
            'drift.txt': '10',
            'system_change.json': json.dumps([
                ['raw', [0, 9]], ['x', [10, 15]], ['y', [16, 20]], ['x', [21, 26]]
            ]),
        }

    def test_archive_and_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'B').mkdir()
            with ZipFile(root / 'B.zip', 'w') as archive:
                for name, text in self.files.items():
                    archive.writestr('B/' + name, text)
                    (root / 'B' / name).write_text(text)
            report = summarize(*read_metadata(root / 'B.zip'))
            self.assertEqual(report, summarize(*read_metadata(root)))
            self.assertEqual(report, summarize(*read_metadata(root / 'B')))
        self.assertEqual((report['pre'], report['post'], report['multi_root']), (1, 2, 1))
        self.assertEqual([w['cases'] for w in report['windows']], [1, 0, 1])
        self.assertEqual(report['windows_with_cases'], 2)
        self.assertFalse(report['graph_sources'])
        self.assertFalse(report['adapted_metrics'])

    def test_incomplete_or_ambiguous_assignment(self):
        for intervals in [[['x', [11, 26]]], [['x', [10, 26]], ['y', [26, 30]]]]:
            self.files['system_change.json'] = json.dumps(intervals)
            with self.assertRaises(ValueError):
                summarize(set(), self.files)


if __name__ == '__main__':
    unittest.main()
