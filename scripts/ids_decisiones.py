"""Write the stable id of every row of docs/DECISIONES.md (P12 of the demo, phase 18).

Run once from the repository root: ``python scripts/ids_decisiones.py``. It only adds
``D-<phase>-<nn>`` at the start of each decision cell and checks that removing the ids gives
back the file byte for byte. Rows written later carry their id by hand (a test enforces it).
"""

from pathlib import Path

from qcclass.demo.decisiones import DECISIONS_FILE, add_ids, strip_ids

path = Path(DECISIONS_FILE)
before = path.read_bytes()
after = add_ids(before.decode("utf-8"))
if strip_ids(after).encode("utf-8") != before:
    raise SystemExit("removing the ids does not give back the file")
path.write_bytes(after.encode("utf-8"))
print(f"{path}: ids written")
