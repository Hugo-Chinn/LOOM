import json
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys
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
        self.assertTrue(row['errors'])
        self.assertIn('no self-reported update within 7 days', row['alerts'])
        self.assertTrue(any('requires nonempty evidence' in x for x in row['errors']))

    def test_malformed_record_does_not_crash(self):
        (self.task / 'task.json').write_text('[]')
        self.assertTrue(scan(self.root)[0]['errors'])

    def submission(self, **overrides):
        p = self.task / 'submissions/20260101-01'
        p.mkdir(parents=True, exist_ok=True)
        (p / 'report.md').write_text('negative result')
        (p / 'metrics.json').write_text('{"result": "negative"}')
        data = dict(id=p.name, author='student', stage='experiment',
                    summary='negative result', submitted_at='2026-01-01T00:00:00Z',
                    report='report.md', code_commit='abc123', command='python train.py',
                    config='config.yaml', evidence=['metrics.json'], next_step='analyze')
        data.update(overrides)
        (p / 'submission.json').write_text(json.dumps(data))
        return p

    def cli(self):
        return subprocess.run([sys.executable, str(Path(__file__).with_name('check_research_progress.py')),
                               '--root', str(self.root), '--strict', '--json'],
                              capture_output=True, text=True)

    def test_valid_result_and_remote_limitations(self):
        self.submission(evidence=['metrics.json', 'https://example.org/run.json'])
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        row = json.loads(result.stdout)[0]
        self.assertEqual([x['status'] for x in row['submissions'][0]['evidence_checks']],
                         ['local_exists', 'remote_unverified'])
        self.assertTrue(any('not accessed or verified' in x for x in row['alerts']))

    def test_missing_experiment_fields_fail_strict(self):
        for stage in ('experiment', 'analysis'):
            for field in ('evidence', 'code_commit', 'command', 'config'):
                with self.subTest(stage=stage, field=field):
                    self.submission(stage=stage, **{field: [] if field == 'evidence' else '  '})
                    result = self.cli()
                    self.assertEqual(result.returncode, 1)
                    self.assertNotIn('Traceback', result.stderr)

    def test_plan_and_blocked_do_not_require_results(self):
        for stage in ('plan', 'blocked'):
            self.submission(stage=stage, evidence=[], code_commit='', command='', config='')
            self.assertFalse(scan(self.root)[0]['errors'])

    def test_bad_local_references_fail(self):
        for locator in ('missing.json', 'repo:missing.json', '/tmp/metrics.json',
                        '../../../../../outside.json', 'metrics.json\x00',
                        'https://', 'ftp://example.org/data', {}, None):
            with self.subTest(locator=locator):
                self.submission(evidence=[locator])
                result = self.cli()
                self.assertEqual(result.returncode, 1)
                self.assertNotIn('Traceback', result.stderr)

    def test_repository_relative_evidence(self):
        (self.root / 'shared.json').write_text('{}')
        self.submission(evidence=['repo:shared.json'])
        self.assertFalse(scan(self.root)[0]['errors'])

    def test_external_symlink_is_not_portable_evidence(self):
        p = self.submission()
        with tempfile.TemporaryDirectory() as d:
            outside = Path(d) / 'data.json'; outside.write_text('{}')
            (p / 'linked.json').symlink_to(outside)
            self.submission(evidence=['linked.json'])
            self.assertTrue(scan(self.root)[0]['errors'])

    def test_invalid_enum_types_do_not_crash_or_hide_other_tasks(self):
        other = self.root / 'tasks/T002-other'; other.mkdir()
        (other / 'task.json').write_text(json.dumps({**self.data, 'id': other.name}))
        (other / 'brief.md').write_text('other task')
        for field in ('status', 'kind'):
            for value in ([], {}, None, 3, True):
                with self.subTest(field=field, value=value):
                    data = {**self.data, field: value}
                    (self.task / 'task.json').write_text(json.dumps(data))
                    result = self.cli()
                    self.assertEqual(result.returncode, 1)
                    self.assertNotIn('Traceback', result.stderr)
                    rows = json.loads(result.stdout)
                    self.assertEqual(len(rows), 2)
                    self.assertTrue(rows[0]['errors'])
                    self.assertFalse(rows[1]['errors'])

    def test_invalid_submission_stage_is_readable_error(self):
        for value in ([], {}, None, 3):
            self.submission(stage=value)
            result = self.cli()
            self.assertEqual(result.returncode, 1)
            self.assertNotIn('Traceback', result.stderr)
            self.assertIn('stage must be a supported string', result.stdout)


if __name__ == '__main__':
    unittest.main()
