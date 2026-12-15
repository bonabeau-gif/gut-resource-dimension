"""An exclusive per-stage lock holding the owning pid.

A second writer on the same output shard is refused. A lock whose owning process
is gone is reclaimed, so a killed run never blocks its own resume.
"""
import json, os, time
from pathlib import Path


class StageBusy(RuntimeError):
    pass


def _alive(pid):
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class StageLock:
    def __init__(self, path, stage):
        self.path = Path(path)
        self.stage = stage

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            try:
                rec = json.loads(self.path.read_text())
            except Exception:
                rec = {}
            pid = rec.get('pid')
            if pid and _alive(pid) and int(pid) != os.getpid():
                raise StageBusy(
                    f'stage {self.stage!r} is already owned by live pid {pid}; '
                    f'refusing to start a second writer')
            self.path.unlink(missing_ok=True)
        self.path.write_text(json.dumps(
            dict(stage=self.stage, pid=os.getpid(), started=time.time()), indent=2) + '\n')
        return self

    def __exit__(self, *exc):
        self.path.unlink(missing_ok=True)
        return False
