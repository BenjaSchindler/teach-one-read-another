# What differs between this tree and the lab's files

The files of this tree are copies of the files of the repository the experiments were run in (the lab). A copy differs from its original only in the ways listed here. No original was edited. `FILES.tsv` gives the SHA-256 of every original and, in the column `tree_sha256`, the SHA-256 of the copy where the two differ.

Of 2500 copied files, 322 differ from the original: 6 by a patch (section 2) and the rest by the table alone (section 1).

## 1. The substitution table

Applied to every text file, logs and JSON records included, in this order. PDF and PNG files are copied as they are. `<home>` stands for the home folder of the machine's user, which is not written in this tree.

| # | What is replaced | Replaced by | Files | Replacements |
|---|---|---|---|---|
| 1 | the lab's root folder, `<home>/Desktop/<lab>` | `.` | 40 | 91 |
| 2 | the interpreter, `<home>/venvs/<name>/bin/python` | `python` | 275 | 279 |
| 3 | any other path into the Python environment, `<home>/venvs/<name>` | `<venv>` | 7 | 33 |
| 4 | the Hugging Face cache under the home folder, `<home>/.cache` | `~/.cache` | 0 | 0 |
| 5 | any other path under the home folder, `<home>` | `~` | 0 | 0 |

After row 1 a path that the lab wrote in full reads as a path from the root of this tree (`./round11/...`). In a log or a record that is only a matter of reading. In a shell driver the interpreter is now `python`: the one on the caller's path.

## 2. Patches

Six files held the lab's root as a fixed path in code. In the copy the root is taken from the file's own place. `<lab root>` stands for the fixed path.

```diff
--- lab/o49/paper-neon/scripts/make_figures.py
+++ tree/o49/paper-neon/scripts/make_figures.py
@@ -10,3 +10,3 @@
 
-REPO = Path("<lab root>")
+REPO = Path(__file__).resolve().parents[3]
 OUT = REPO / "o49" / "paper-neon" / "figures"

--- lab/o49/paper-neon/scripts/verify_paper.py
+++ tree/o49/paper-neon/scripts/verify_paper.py
@@ -7,3 +7,3 @@
 
-REPO = Path("<lab root>")
+REPO = Path(__file__).resolve().parents[3]
 PAPER = REPO / "o49" / "paper-neon"

--- lab/round11/premise/V-17/dev.sh
+++ tree/round11/premise/V-17/dev.sh
@@ -4,3 +4,3 @@
 PY=python
-cd <lab root>/round11/premise/V-17
+cd "$(dirname "$0")"
 L=results/logs

--- lab/round11/premise/V-17/probeB.sh
+++ tree/round11/premise/V-17/probeB.sh
@@ -6,3 +6,3 @@
 PY=python
-cd <lab root>/round11/premise/V-17
+cd "$(dirname "$0")"
 L=results/logs

--- lab/round12/premise/V-21/items21.py
+++ tree/round12/premise/V-21/items21.py
@@ -28,3 +28,3 @@
 
-KNOWN = "<lab root>/round11/premise/V-17f/results/q4/known_99.json"     # W4's file, read only
+KNOWN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "round11", "premise", "V-17f", "results", "q4", "known_99.json")     # W4's file, read only
 TAIL = " Reply with the answer only."

--- lab/round12/premise/V-21/run21.py
+++ tree/round12/premise/V-21/run21.py
@@ -34,3 +34,3 @@
 LEDGER = os.path.join(HERE, "results", "gpu_time.json")
-LAB = "<lab root>"
+LAB = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
 ADAPTERS = {"T17_w4_f0": LAB + "/o49/tests/P-9/results/q4/adapters/T17_w4_f0.safetensors",          # W4's files, read only
```

## 3. A file under another name

- `o49/reproduce/README.md` of the lab is `o49/reproduce/README.es.md` here (the Spanish original); `o49/reproduce/README.md` here is its English version, written for the release.

## 4. Files written for the release

These files have no original in the lab's experiment folders:

- `README.md`, `MANIFEST.md`, `FILES.tsv`, `SUBSTITUTIONS.md`, `PROVENANCE.tsv`, `SAVED_FILES.tsv` at the root.
- `o49/reproduce/README.md`: the English version of `README.es.md`.
- `data/downloads-2026-12-06.md`: the rows of the article's seven models from the lab's record of its model downloads, at the path `o49/paper/scripts/o49data.py` reads. The lab's record holds other models too.
- `round3/premise/C-08a/data/taught.jsonl` and `pool.jsonl`: the 600 invented names the world generator recombines, one `name` field per line, at the path the code reads. The lab's files hold other fields of an earlier test; they are not copied.
