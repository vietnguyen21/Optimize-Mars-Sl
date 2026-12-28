"""One session per run folder on Google Drive, through owner.json (random ids and a heartbeat, nothing personal).

The launcher holds the folders with `owned` and refreshes the heartbeat. Its child processes get the launch id in
RUN_OWNER and call `check_owner` before they write; without that variable the check does nothing.

Limit: Drive has no lock and a mount shows the writes of another machine late. Two machines started within the same
few minutes can both pass `owned`; the one whose owner.json is overwritten stops when its mount shows the change.
"""
from contextlib import contextmanager
from pathlib import Path
import json
import os
import tempfile
import threading
import time
import uuid

STALE_S = 20 * 60  # Without a heartbeat for this long, another session may take the run over.
BEAT_S = 60
ENV = 'RUN_OWNER'
SESSION_FILE = Path(tempfile.gettempdir()) / 'run_session_id'  # On the VM disk: a new VM is a new session.


class OwnershipLost(RuntimeError):
    pass


def session_id():
    if not SESSION_FILE.exists():
        SESSION_FILE.write_text(uuid.uuid4().hex)
    return SESSION_FILE.read_text()


def _read(folder):
    owner = json.loads((Path(folder) / 'owner.json').read_text(encoding='utf-8'))
    return owner['session'], owner['launch'], float(owner['heartbeat'])


def _write(folders, launch):
    for folder in folders:
        (Path(folder) / 'owner.json').write_text(
            json.dumps(dict(session=session_id(), launch=launch, heartbeat=time.time())), encoding='utf-8')


def check_owner(attempts=5):
    """Raises OwnershipLost unless this launch still owns its folders and its heartbeat is fresh.

    A stale own heartbeat counts as lost: another session may already have taken over, unseen by this mount."""
    if not os.environ.get(ENV):
        return
    mine = json.loads(os.environ[ENV])
    for folder in mine['folders']:
        for attempt in range(attempts):
            try:
                _, launch, beat = _read(folder)
                break
            except (OSError, ValueError, KeyError, TypeError) as exc:  # Read during a heartbeat, or a Drive error.
                if attempt == attempts - 1:
                    raise OwnershipLost(f'STOPPED: cannot read owner.json in {folder} ({exc!r}). '
                                        'Check Drive, then run the same command again.') from exc
                time.sleep(1)
        if launch != mine['launch']:
            raise OwnershipLost(f'STOPPED: a newer launch now runs {folder}. This one writes nothing more; close it.')
        if time.time() - beat >= STALE_S:
            raise OwnershipLost(f'STOPPED: no heartbeat in {folder} for {STALE_S // 60} minutes, so another session may '
                                'have taken it over. Make sure no other machine runs it, then run the same command again.')


def _refuse_other_session(folder):
    path = Path(folder) / 'owner.json'
    if not path.exists():
        return
    try:
        session, _, beat = _read(folder)
    except (ValueError, KeyError, TypeError):  # Torn write: the file time still tells when it was alive.
        session, beat = None, path.stat().st_mtime
    age = max(0.0, time.time() - beat)
    if session == session_id():
        return
    if age < STALE_S:
        raise SystemExit(
            f'REFUSED: another session is running {folder} (last heartbeat {age / 60:.0f} min ago). Only one machine may '
            f'run it. If that machine is still on, leave this one off. If it was cut, wait {(STALE_S - age) / 60 + 1:.0f} '
            'minutes and run the same command again: it resumes from the last save.')
    print(f'Taking over {folder}: its last session has been silent for {age / 60:.0f} min.', flush=True)


@contextmanager
def owned(folders):
    """Owns the folders for the block. A new launch of the same session replaces the old one at once."""
    folders = [str(folder) for folder in folders]
    for folder in folders:
        _refuse_other_session(folder)
    launch, stop = uuid.uuid4().hex, threading.Event()
    for folder in folders:
        Path(folder).mkdir(parents=True, exist_ok=True)
    _write(folders, launch)
    os.environ[ENV] = json.dumps(dict(launch=launch, folders=folders))

    def beat():
        while not stop.wait(BEAT_S):
            try:
                check_owner()  # Never overwrites the owner.json of a newer launch.
                _write(folders, launch)
            except (OwnershipLost, OSError) as exc:
                print(f'heartbeat: {exc}', flush=True)
    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        os.environ.pop(ENV, None)
