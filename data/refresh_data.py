"""Refresh this paper's frozen data from satp-data, on purpose, and record where it came from.

    python data/refresh_data.py [path to a satp-data clone, default ../satp-data]

Copies the files below from satp-data's data/ folder and writes the satp-data commit into
data/SOURCE.md. Commit the result, rerun what needs rerunning, and note the change in the paper.
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

FILES = ["perpetrator.csv", "action_type.csv", "target_type.csv"]
HERE = Path(__file__).resolve().parent
src = Path(sys.argv[1] if len(sys.argv) > 1 else HERE.parents[1] / "satp-data").expanduser()
if subprocess.run(["git", "-C", src, "status", "--porcelain", "data"], capture_output=True, text=True).stdout:
    sys.exit(f"{src}/data has uncommitted changes: commit them first, so the copy has a commit to name")
commit = subprocess.run(["git", "-C", src, "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True,
                        check=True).stdout.strip()
for f in FILES:
    shutil.copy2(src / "data" / f, HERE / f)
source = HERE / "SOURCE.md"
text = re.sub(r"<!-- commit -->.*<!-- /commit -->", f"<!-- commit -->satp-data `{commit}`<!-- /commit -->",
              source.read_text())
source.write_text(text)
print(f"copied {len(FILES)} files from satp-data {commit}")
