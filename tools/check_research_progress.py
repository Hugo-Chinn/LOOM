#!/usr/bin/env python3
"""Inspect task records without executing student code or fetching evidence."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from urllib.parse import urlsplit

STATUSES = {'draft', 'ready', 'in_progress', 'blocked', 'awaiting_review', 'accepted', 'paused', 'closed'}


def nonempty_text(value):
    return isinstance(value, str) and bool(value.strip())


def local_file(base, value, boundary):
    if not nonempty_text(value) or Path(value).is_absolute():
        return False
    try:
        path = (base / value).resolve()
        return path.is_relative_to(boundary.resolve()) and path.is_file()
    except (OSError, RuntimeError, ValueError):
        return False


def check_evidence(root, sub, locator):
    """Return existence classification, never an assertion of scientific validity."""
    if not nonempty_text(locator):
        return 'invalid'
    if locator.startswith('repo:'):
        return 'local_exists' if local_file(root, locator[5:], root) else 'invalid'
    if '://' in locator:
        try:
            url = urlsplit(locator)
            if url.scheme in {'http', 'https', 'ssh', 's3', 'gs'} and url.netloc and not any(c.isspace() for c in locator):
                return 'remote_unverified'
        except ValueError:
            pass
        return 'invalid'
    return 'local_exists' if local_file(sub, locator, root) else 'invalid'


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
        status = task.get('status')
        kind = task.get('kind')
        if not isinstance(status, str) or status not in STATUSES:
            errors.append('status must be a supported string')
            status = None
        if not isinstance(kind, str) or kind not in {'open', 'quantitative', 'reproduction'}:
            errors.append('kind must be a supported string')
        for key in ('owner', 'reviewer'):
            if not isinstance(task.get(key), str):
                errors.append(f'{key} must be a string (empty for an unassigned draft)')
        days = task.get('update_every_days')
        if type(days) is not int or days < 1:
            errors.append('update_every_days must be a positive integer')
            days = 7
        if not nonempty_text(task.get('title')) or not nonempty_text(task.get('budget')) or not isinstance(task.get('acceptance'), list) or not task['acceptance'] or not all(nonempty_text(x) for x in task['acceptance']):
            errors.append('title, budget and nonempty acceptance list required')
        if not task.get('owner'):
            alerts.append('unassigned')
        if not task.get('reviewer'):
            alerts.append('reviewer not assigned')

        if not (folder / 'brief.md').is_file():
            errors.append('brief.md missing')
        if status == 'accepted' and not local_file(folder, task.get('review'), folder):
            errors.append('accepted task requires a local review record (authorship still needs human verification)')
        if status == 'awaiting_review':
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
                if data.get('id') != sub.name or not all(nonempty_text(data.get(k)) for k in ('author', 'summary', 'next_step')):
                    errors.append(f'{sub.name}: id, author, summary, next_step required')
                stage = data.get('stage')
                if not isinstance(stage, str) or stage not in {'plan', 'experiment', 'analysis', 'blocked'}:
                    errors.append(f'{sub.name}: stage must be a supported string')
                    stage = None
                if not local_file(sub, data.get('report'), folder):
                    errors.append(f'{sub.name}: report missing or outside task')
                evidence = data.get('evidence')
                evidence_checks = []
                if not isinstance(evidence, list):
                    errors.append(f'{sub.name}: evidence must be a list of locators')
                else:
                    for locator in evidence:
                        checked = check_evidence(root, sub, locator)
                        evidence_checks.append({'locator': locator, 'status': checked})
                        if checked == 'invalid':
                            errors.append(f'{sub.name}: invalid or missing evidence file: {locator!r}')
                        elif checked == 'remote_unverified':
                            alerts.append(f'{sub.name}: remote evidence not accessed or verified: {locator}')
                if stage in {'experiment', 'analysis'}:
                    for key in ('code_commit', 'command', 'config'):
                        if not nonempty_text(data.get(key)):
                            errors.append(f'{sub.name}: missing or invalid {key}')
                    if not isinstance(evidence, list) or not evidence:
                        errors.append(f'{sub.name}: experiment/analysis requires nonempty evidence')
                row['submissions'].append({
                    'id': sub.name, 'stage': stage, 'submitted_at': stamp.isoformat(),
                    'evidence_checks': evidence_checks,
                    'evidence_status': 'local file existence checked; contents and remote references not verified',
                })
            except (OSError, ValueError, TypeError, AttributeError) as exc:
                errors.append(f'{sub.name}: {exc}')
        row['latest_self_reported_at'] = max(dates).isoformat() if dates else None
        if status in {'ready', 'in_progress', 'blocked', 'awaiting_review'}:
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
