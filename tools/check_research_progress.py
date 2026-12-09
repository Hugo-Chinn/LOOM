#!/usr/bin/env python3
"""Inspect task records without executing student code or fetching evidence."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

STATUSES = {'draft', 'ready', 'in_progress', 'blocked', 'awaiting_review', 'accepted', 'paused', 'closed'}


def scan(root, now=None):
    root = Path(root).resolve()
    now = now or datetime.now(timezone.utc)
    rows = []
    for folder in sorted((root / 'tasks').glob('T*')):
        if not folder.is_dir():
            continue
        errors, alerts, dates = [], [], []
        row = {'id': folder.name, 'errors': errors, 'alerts': alerts, 'submissions': []}
        rows.append(row)
        try:
            task = json.loads((folder / 'task.json').read_text())
            if not isinstance(task, dict):
                raise ValueError('task must be an object')
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
            continue
        row.update(title=task.get('title'), owner=task.get('owner'), status=task.get('status'))
        if task.get('id') != folder.name:
            errors.append('id must match task directory')
        if task.get('status') not in STATUSES or task.get('kind') not in {'open', 'quantitative', 'reproduction'}:
            errors.append('invalid status or kind')
        days = task.get('update_every_days')
        if type(days) is not int or days < 1:
            errors.append('update_every_days must be a positive integer')
            days = 7
        if not task.get('title') or not task.get('budget') or not isinstance(task.get('acceptance'), list) or not task['acceptance']:
            errors.append('title, budget and nonempty acceptance list required')
        if not task.get('owner'):
            alerts.append('unassigned')
        if not task.get('reviewer'):
            alerts.append('reviewer not assigned')

        def local_file(base, value):
            if not isinstance(value, str) or not value:
                return False
            p = (base / value).resolve()
            return p.is_relative_to(folder.resolve()) and p.is_file()

        if not (folder / 'brief.md').is_file():
            errors.append('brief.md missing')
        if task.get('status') == 'accepted' and not local_file(folder, task.get('review')):
            errors.append('accepted task requires a local review record (authorship still needs human verification)')
        if task.get('status') == 'awaiting_review':
            alerts.append('mentor review pending')
        for sub in sorted((folder / 'submissions').glob('*')):
            if not sub.is_dir():
                continue
            try:
                data = json.loads((sub / 'submission.json').read_text())
                if not isinstance(data, dict):
                    raise ValueError('submission must be an object')
                stamp = datetime.fromisoformat(data.get('submitted_at', '').replace('Z', '+00:00'))
                if stamp.tzinfo is None or stamp > now:
                    raise ValueError('timestamp must have timezone and not be in the future')
                dates.append(stamp)
                if data.get('id') != sub.name or not data.get('author') or not data.get('summary') or not data.get('next_step'):
                    errors.append(f'{sub.name}: id, author, summary, next_step required')
                stage = data.get('stage')
                if stage not in {'plan', 'experiment', 'analysis', 'blocked'}:
                    errors.append(f'{sub.name}: invalid stage')
                if not local_file(sub, data.get('report')):
                    errors.append(f'{sub.name}: report missing or outside task')
                evidence = data.get('evidence')
                if not isinstance(evidence, list) or any(not isinstance(x, str) or not x.strip() for x in evidence):
                    errors.append(f'{sub.name}: evidence must be a list of nonempty locators')
                if stage in {'experiment', 'analysis'}:
                    for key in ('code_commit', 'command', 'config', 'evidence'):
                        if not data.get(key):
                            alerts.append(f'{sub.name}: missing {key}')
                row['submissions'].append({'id': sub.name, 'stage': stage, 'submitted_at': stamp.isoformat(), 'evidence_status': 'references only; not verified'})
            except (OSError, ValueError, TypeError, AttributeError) as exc:
                errors.append(f'{sub.name}: {exc}')
        row['latest_self_reported_at'] = max(dates).isoformat() if dates else None
        if task.get('status') in {'ready', 'in_progress', 'blocked', 'awaiting_review'}:
            if not dates:
                alerts.append('no submissions')
            elif (now - max(dates)).total_seconds() > days * 86400:
                alerts.append(f'no self-reported update within {days} days')
        try:
            result = subprocess.run(['git', '-C', str(root), 'log', '-1', '--format=%cI', '--', str(folder.relative_to(root))], capture_output=True, text=True, timeout=5)
            row['last_git_commit_at'] = result.stdout.strip() if result.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            row['last_git_commit_at'] = None
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--json', action='store_true')
    parser.add_argument('--strict', action='store_true')
    args = parser.parse_args()
    rows = scan(args.root)
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        print('Local checkout only. Submission timestamps and evidence references are not independently verified.')
        for row in rows:
            print(f"{row['id']} | {row.get('status', 'invalid')} | {row.get('owner') or 'unassigned'} | {len(row['submissions'])} submissions")
            for item in row['errors']:
                print('  ERROR:', item)
            for item in row['alerts']:
                print('  ALERT:', item)
    return int(args.strict and any(row['errors'] for row in rows))


if __name__ == '__main__':
    raise SystemExit(main())
