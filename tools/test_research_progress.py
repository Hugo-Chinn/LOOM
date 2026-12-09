import json
from pathlib import Path
import tempfile
import unittest
from datetime import datetime, timezone
from check_research_progress import scan


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.task = self.root / 'tasks/T001-test'
        self.task.mkdir(parents=True)
        (self.task / 'brief.md').write_text('question')
        self.data = dict(id='T001-test', title='test', status='in_progress', kind='open', owner='student', reviewer='mentor', budget='1 run', acceptance=['analysis'], update_every_days=7)
        self.save()

    def save(self):
        (self.task / 'task.json').write_text(json.dumps(self.data))

    def test_empty_active_task_warns(self):
        row = scan(self.root)[0]
        self.assertFalse(row['errors'])
        self.assertIn('no submissions', row['alerts'])

    def test_accepted_needs_review(self):
        self.data['status'] = 'accepted'; self.save()
        self.assertTrue(scan(self.root)[0]['errors'])

    def test_stale_incomplete_experiment(self):
        p = self.task / 'submissions/20260101-01'; p.mkdir(parents=True)
        (p / 'report.md').write_text('negative result')
        (p / 'submission.json').write_text(json.dumps(dict(id=p.name, author='student', stage='experiment', summary='negative', submitted_at='2026-01-01T00:00:00Z', report='report.md', evidence=[], next_step='analyze')))
        row = scan(self.root, datetime(2026, 2, 1, tzinfo=timezone.utc))[0]
        self.assertFalse(row['errors'])
        self.assertIn('no self-reported update within 7 days', row['alerts'])
        self.assertTrue(any('missing evidence' in x for x in row['alerts']))

    def test_malformed_record_does_not_crash(self):
        (self.task / 'task.json').write_text('[]')
        self.assertTrue(scan(self.root)[0]['errors'])


if __name__ == '__main__':
    unittest.main()
