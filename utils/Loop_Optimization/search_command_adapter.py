"""Bridge trusted engine-specific programs to the checkpoint search protocol."""
import json
from pathlib import Path
import subprocess


def execute(action, request, spec, work):
    argv = spec["commands"][action]
    if not isinstance(argv, list) or not argv or not all(isinstance(v, str) for v in argv):
        raise ValueError(f"Expected a nonempty argument vector for {action}")
    context_file = work / "spec.json"
    context_file.write_text(json.dumps(spec, ensure_ascii=False))
    # Keep both streams for failed and interrupted attempts. stdout is the result object.
    with (work / "stdout.log").open("w") as out, (work / "stderr.log").open("a") as err:
        subprocess.run([*argv, str((work / "request.json").resolve()), str(context_file.resolve()),
                        str(work.resolve())], stdout=out, stderr=err, check=True)
    result = json.loads((work / "stdout.log").read_text())
    if not isinstance(result, dict):
        raise ValueError(f"Invalid JSON result for {action}")
    return result
