#!/usr/bin/env python3
"""Keep a population training run alive and restart it from its SQLite checkpoint.

The watchdog is deliberately separate from the trainer. It adopts an already
running instance, checks both its process and progress heartbeats, and only
restarts a stalled/dead run when the GPU temperature guard permits it.
"""
from __future__ import annotations

import argparse
from collections import deque
import csv
import fcntl
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / 'runs/population_voc0712_40/population.sqlite'
DEFAULT_LOG = Path('/tmp/yolo_swarm_4.log')
POLL_SECONDS = 10
RESOURCE_HEARTBEAT_SECONDS = 30
COOLING_STALL_SECONDS = 180
RESTART_GRACE_SECONDS = 30
EMERGENCY_STOP_C = 80
EMERGENCY_RESUME_C = 25


def note(message: str) -> None:
    print(f"[WATCHDOG {time.strftime('%F %T')}] {message}", flush=True)


def configured_database(args: list[str], cwd: Path) -> Path | None:
    """Resolve a population trainer's database, including its default launch."""
    script_index = next((i for i, arg in enumerate(args)
                         if Path(arg).name == 'population_train.py'), None)
    if script_index is None:
        return None
    trailing = args[script_index + 1:]
    if trailing and trailing[0] == '--dry-run':
        return None
    if trailing and not trailing[0].startswith('-'):
        candidate = Path(trailing[0])
        return (candidate if candidate.is_absolute() else cwd / candidate).resolve()
    # `python population_train.py` uses PopulationConfig.OUTPUT by default.
    from population_config import PopulationConfig
    return (Path(PopulationConfig.OUTPUT) / 'population.sqlite').resolve()


def trainer_pids(database: Path) -> list[int]:
    """Find only Python trainers whose positional database matches this run."""
    found = []
    proc = Path('/proc')
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            executable = Path(os.readlink(entry / 'exe')).name
            args = (entry / 'cmdline').read_bytes().decode(errors='replace').split('\0')
            args = [arg for arg in args if arg]
            cwd = Path(os.readlink(entry / 'cwd'))
        except (OSError, UnicodeError):
            continue
        if not executable.startswith('python'):
            continue
        try:
            if configured_database(args, cwd) == database.resolve():
                found.append(pid)
        except (ValueError, IndexError, OSError, ImportError):
            continue
    return sorted(found)


def gpu_temperature() -> float | None:
    try:
        result = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=temperature.gpu', '--format=csv,noheader,nounits'],
            text=True, timeout=5)
        return float(result.splitlines()[0].strip())
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def database_state(database: Path) -> dict:
    uri = database.resolve().as_uri() + '?mode=ro'
    with sqlite3.connect(uri, uri=True, timeout=5) as connection:
        row = connection.execute('SELECT payload FROM manifest WHERE id=1').fetchone()
    if not row:
        raise RuntimeError(f'No committed population state in {database}')
    return json.loads(row[0])


def complete(state: dict) -> bool:
    return int(state['round']) > int(state['options']['TOTAL_EPOCHS'])


def emergency_unresolved(events_path: Path) -> bool:
    latest = None
    try:
        for line in events_path.read_text().splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get('kind') in ('emergency_cooling_started', 'emergency_cooling_finished'):
                latest = event['kind']
    except OSError:
        pass
    return latest == 'emergency_cooling_started'


def resource_status(path: Path) -> tuple[float, str, float]:
    """Return age, last phase, and current cooling duration from the CSV."""
    try:
        age = max(0.0, time.time() - path.stat().st_mtime)
        with path.open(newline='') as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            return age, 'unknown', 0.0
        phase = rows[-1].get('phase', 'unknown')
        duration = 0.0
        if phase == 'cooling':
            last_elapsed = float(rows[-1]['elapsed_seconds'])
            for row in reversed(rows):
                if row.get('phase') != 'cooling':
                    break
                duration = last_elapsed - float(row['elapsed_seconds'])
        return age, phase, duration
    except (OSError, ValueError, KeyError, csv.Error):
        return float('inf'), 'unknown', 0.0


def descendants(pid: int) -> set[int]:
    """Snapshot descendants so a wedged trainer cannot orphan its workers."""
    children: dict[int, list[int]] = {}
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry / 'stat').read_text().split()
            children.setdefault(int(fields[3]), []).append(int(entry.name))
        except (OSError, ValueError, IndexError):
            continue
    result: set[int] = set()
    todo = [pid]
    while todo:
        parent = todo.pop()
        for child in children.get(parent, ()):
            if child not in result:
                result.add(child)
                todo.append(child)
    return result


def interrupt_trainer(pid: int) -> None:
    children = descendants(pid)
    try:
        os.kill(pid, signal.SIGINT)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + RESTART_GRACE_SECONDS
    while time.monotonic() < deadline:
        if not Path(f'/proc/{pid}').exists():
            return
        time.sleep(1)
    # The trainer normally catches SIGINT and cleans up workers. Force-clean
    # any remaining process tree only if that orderly shutdown failed.
    for child in sorted(children, reverse=True):
        try:
            os.kill(child, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    time.sleep(2)
    for child in sorted(children, reverse=True):
        try:
            os.kill(child, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=DEFAULT_DB)
    parser.add_argument('--training-log', type=Path, default=DEFAULT_LOG)
    parser.add_argument('--stale-seconds', type=int, default=900,
                        help='Restart a non-cooling run with no training/checkpoint progress this long (default: 900)')
    parser.add_argument('--once', action='store_true', help='Print one status check and exit; do not start or stop training')
    args = parser.parse_args()
    database = args.database.resolve()
    output = database.parent
    events_path = output / 'population_workers.jsonl'
    resources_path = output / 'population_resources.csv'
    lock_path = output / 'population_watchdog.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_handle = lock_path.open('a+')
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | (fcntl.LOCK_NB if args.once else 0))
    except BlockingIOError:
        note('another watchdog already owns this run; exiting')
        return 0

    try:
        restart_times: deque[float] = deque()
        last_heartbeat_log = 0.0
        while True:
            state = database_state(database)
            if complete(state):
                note(f"run complete at epoch {state['options']['TOTAL_EPOCHS']}; no restart needed")
                return 0

            pids = trainer_pids(database)
            temp = gpu_temperature()
            normal_resume = float(state['options'].get('GPU_RESUME_TEMPERATURE', 65))
            progress_mtime = max(
                (path.stat().st_mtime for path in (args.training_log, database) if path.exists()),
                default=0.0)
            progress_age = max(0.0, time.time() - progress_mtime) if progress_mtime else float('inf')
            resource_age, phase, cooling_duration = resource_status(resources_path)
            emergency = emergency_unresolved(events_path)
            status = (f"trainer={pids or 'down'} progress_age={progress_age:.0f}s "
                      f"monitor_age={resource_age:.0f}s phase={phase} temp={temp}")
            if args.once:
                note(status + f" emergency_wait={emergency}")
                return 0
            if time.monotonic() - last_heartbeat_log >= 600:
                note('heartbeat ' + status)
                last_heartbeat_log = time.monotonic()

            stalled = False
            reason = ''
            if pids:
                if resource_age > RESOURCE_HEARTBEAT_SECONDS:
                    stalled, reason = True, f'resource heartbeat stale {resource_age:.0f}s'
                elif progress_age > args.stale_seconds:
                    if emergency:
                        reason = 'emergency cooling is active; honoring the <=25C resume guard'
                    elif phase == 'cooling' and cooling_duration <= COOLING_STALL_SECONDS:
                        reason = f'normal cooldown active ({cooling_duration:.0f}s)'
                    elif phase == 'cooling' and temp is not None and temp > EMERGENCY_RESUME_C:
                        stalled, reason = True, f'cooldown made no training progress for {cooling_duration:.0f}s'
                    else:
                        stalled, reason = True, f'training progress stale {progress_age:.0f}s'
            elif temp is None:
                reason = 'GPU temperature unavailable; refusing to start blindly'
            elif emergency and temp > EMERGENCY_RESUME_C:
                reason = 'emergency cooling is active; waiting for <=25C before restart'
            elif temp >= EMERGENCY_STOP_C:
                reason = 'GPU is at/above 80C; waiting until <=25C before restart'
            elif temp > normal_resume:
                reason = f'GPU is above its normal resume limit ({normal_resume:.0f}C)'
            else:
                note('trainer is down; restarting from the committed SQLite checkpoint')
                stalled = True

            if stalled and pids:
                if emergency and (temp is None or temp > EMERGENCY_RESUME_C):
                    reason = 'emergency cooling is active; honoring the <=25C resume guard'
                    stalled = False
                elif temp is None:
                    reason = 'GPU temperature unavailable; refusing to interrupt/restart'
                    stalled = False
                elif temp >= EMERGENCY_STOP_C:
                    reason = 'GPU is at/above 80C; honoring the <=25C resume guard'
                    stalled = False
                elif temp > normal_resume:
                    reason = f'GPU is above its normal resume limit ({normal_resume:.0f}C); waiting before restart'
                    stalled = False
                else:
                    note(f'{status}; interrupting trainer safely: {reason}')
                    for pid in pids:
                        interrupt_trainer(pid)
                    pids = []
                    if trainer_pids(database):
                        note('trainer is still shutting down; will not start a duplicate')
                        time.sleep(POLL_SECONDS)
                        continue

            if not pids and (stalled or not trainer_pids(database)):
                now = time.monotonic()
                while restart_times and now - restart_times[0] > 3600:
                    restart_times.popleft()
                if len(restart_times) >= 5:
                    note('five restarts in the last hour; delaying another attempt to avoid a crash loop')
                    time.sleep(60)
                    continue
                temp = gpu_temperature()
                if temp is None:
                    reason = 'GPU temperature unavailable; refusing to start blindly'
                elif temp >= EMERGENCY_STOP_C or (emergency and temp > EMERGENCY_RESUME_C):
                    reason = f'waiting for GPU <=25C (current {temp:.0f}C) before restart'
                elif temp > normal_resume:
                    reason = f'waiting for GPU <= {normal_resume:.0f}C before restart (current {temp:.0f}C)'
                else:
                    log = args.training_log.resolve()
                    log.parent.mkdir(parents=True, exist_ok=True)
                    with log.open('a', buffering=1) as output_log:
                        process = subprocess.Popen(
                            [sys.executable, '-u', str(ROOT / 'population_train.py'), str(database)],
                            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=output_log,
                            stderr=subprocess.STDOUT, start_new_session=True)
                    restart_times.append(time.monotonic())
                    note(f'started trainer pid={process.pid} from {database}')
                    time.sleep(2)
                    continue

            if reason:
                note(status + '; ' + reason)
            time.sleep(POLL_SECONDS)
    except KeyboardInterrupt:
        note('watchdog stopped by request')
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
