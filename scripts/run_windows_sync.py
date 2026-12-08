"""Run scheduled sync under pythonw, which has no console output streams."""

import base64
import json
import os
import runpy
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path


def main() -> int:
    encoded, *sync_args = sys.argv[1:]
    environment, log_path = json.loads(base64.b64decode(encoded))
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with log_path.open("a", encoding="utf-8", errors="backslashreplace", buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            try:
                os.environ.update(environment)
                sys.argv = sync_args
                runpy.run_path(sync_args[0], run_name="__main__")
            except SystemExit as exc:
                if exc.code is None or exc.code == 0:
                    return 0
                status = exc.code if isinstance(exc.code, int) else 1
                detail = f"exit status {status}" if isinstance(exc.code, int) else str(exc.code)
                print(f"[scheduled sync] {datetime.now(timezone.utc).isoformat()} {detail}")
                return status
            except Exception:
                print(f"[scheduled sync] {datetime.now(timezone.utc).isoformat()} failed")
                traceback.print_exc()
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
