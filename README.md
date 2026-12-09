# Code and records for "Teach One Model, Read It in Another: Moving Fine-Tuned Facts Between LLMs Without Training"

This tree holds the article, and the code, the pre-registered plans, the reports and the analysis files of every
experiment in it. It also holds three short scripts that repeat the main results without any of the experiments'
code.

Licence: the code is under the MIT licence (see `LICENSE`). The article's text and figures are under CC BY 4.0.
The PopQA rows keep their own licence (see the section on data). The base models are not redistributed and keep
their own licences.

## How to cite

Benjamín Schindler (2026). *Teach One Model, Read It in Another: Moving Fine-Tuned Facts Between LLMs Without
Training.* Preprint. `CITATION.cff` holds the same data; the arXiv identifier is added once the preprint has one.

## What the article claims

- A LoRA adapter trained only to answer *True* or *False* to statements about invented people stores each person's
  value at the tokens of the person's name. With the adapter switched on only at the name, the frozen base model
  ranks the value it learned to call *True* first of 32 for 15 to 37% of facts, in seven models from five developers
  (3 to 9% with shuffled labels).
- The store follows the label, not the truth, and holds mainly for values the base model already knows.
- In Qwen3.5 the store is a vector at each name, written in the early layers. It is not necessary: an adapter
  confined to later layers learns the task without it. It is not a lookup table: after its key is deleted, 20 steps
  on one fact bring back the other two.
- A linear map fitted on unrelated names moves these vectors into untrained models of other sizes and developers,
  which then recall the taught value for 16 to 25% of facts (controls at most 10%). This transfer passes its
  pre-registered criteria only narrowly.

## Install

The experiments ran with Python 3.12.12 and these versions:

```
torch==2.14.0
transformers==5.20.2
safetensors==0.8.0
numpy==2.5.4
```

Nothing else is imported by the experiments or by the reproduction scripts. The figure scripts also need
matplotlib; it was not installed in the environment the experiments ran in, so no version is recorded for it.
Hardware: 2× RTX 3090 (24 GB each). Each reproduction script runs on one of them.

## Models and data

The code reads the models from the local Hugging Face cache (`~/.cache/huggingface/hub`) and downloads nothing.
Download these repositories first, at these revisions (all Apache-2.0). The models are not part of this tree.

| Repository | Revision (prefix) |
|---|---|
| `openbmb/MiniCPM5-2B` | `42433e90dad9` |
| `Qwen/Qwen3.5-2B` | `15852e8c1636` |
| `Qwen/Qwen3.5-4B` | `851bf6e806ef` |
| `Qwen/Qwen3.5-9B` | `c20223623576` |
| `google/gemma-4-E2B-it` | `4adf15748de9` |
| `ibm-granite/granite-4.1-3b` | `c0650403e44e` |
| `allenai/Olmo-3-7B-Instruct` | `6e5971d9eba4` |

`data/downloads-2026-12-06.md` gives the full revision, the licence line and the SHA-256 of every weight file.
The three reproduction scripts need only the two Qwen3.5 models of 2B and 4B.

**PopQA.** The experiments' training code reads the test file of the PopQA dataset (`akariasai/PopQA`, revision
`098765c7`) from the same cache, and the lists of known facts kept under `results/` (`known_*.json`) are rows of
PopQA that the base model answered right. PopQA is from Mallen et al., 2023 (*When Not to Trust Language Models:
Investigating Effectiveness of Parametric and Non-Parametric Memories*, ACL 2023, arXiv:2212.10511). The GitHub
repository that hosts the data (AlexTMallen/adaptive-retrieval, `data/popQA.tsv`) carries an MIT licence,
"Copyright (c) 2023 Alex Mallen"; the Hugging Face dataset card has no licence field.

**The names.** The invented people are recombinations of the first and last names of 600 invented names. Those
600 names come from the name list of the author's earlier, unpublished study and are reused here only as names.
They are in `round3/premise/C-08a/data/taught.jsonl` and `pool.jsonl`, the path the world generator reads.

## The three reproduction scripts

They are in `o49/reproduce/` and import none of the experiments' code. Run them from the root of this tree.
`o49/reproduce/README.md` describes each one, the agreement written down before each run and the result
(`README.es.md` is the Spanish original); the outputs of the original runs are in the `expected_output*.txt` files.

**From scratch, with nothing but this tree and the two base models** (about 20 minutes on one 24 GB card):

```
python o49/reproduce/train_one_fit.py                 # 1. trains a verdict adapter on Qwen3.5-4B (about 13 minutes, 20 GB)
python o49/reproduce/reproduce_main.py                # 2. reads it: base model, at the name only, everywhere but the name
python o49/reproduce/train_one_fit.py --model 2B      # 3. trains a verdict adapter on Qwen3.5-2B (about 6 minutes)
python o49/reproduce/reproduce_transfer.py            # 4. moves its difference into the untrained 4B, with three controls
```

A freshly trained adapter does not give the article's exact figures; `o49/reproduce/README.md` gives the ranges we
wrote down before trying this path and the result of our one run of it, started from a copy of this tree: 28.1% at
the name on the 4B (the article's two saved adapters: 32.6% and 35.4%) and 20.5% for the transfer (saved adapters:
16.5% and 17.4%), with every control at 1.4 to 2.9%.

**With the article's own adapters** (optional, 2.1 GB): the same two reading scripts also print a comparison with
the stored figures, fact by fact, when the saved files are present.

```
python fetch_saved_files.py                           # downloads the seven files below and checks their SHA-256
python o49/reproduce/reproduce_main.py                # every row equal to the stored reading on 192 of 192 facts
python o49/reproduce/reproduce_transfer.py            # 16.9% against a stored 16.9%
```

### The seven saved files

Three adapters of the 4B, two adapters of the 2B and two ridge maps. They are not committed with this tree; they
are attached to the release `saved-files` of the repository, and `fetch_saved_files.py` places them at these paths.
`SAVED_FILES.tsv` holds the same table.

<!-- saved-files:start -->
| File | Size | SHA-256 |
|---|---|---|
| `round11/premise/V-17f/results/q4/adapters/V_w4_f0.safetensors` | 519.5 MB | `3464a50afd3352e412ae8dbaef340e855984d288cbd8a50c89847ef85b36d9a3` |
| `round11/premise/V-17f/results/q4/adapters/V_w4_f1.safetensors` | 519.5 MB | `5b4ac59e6efee2f439d3faacbf2c3e601d38dd3941bf24b32f092eb7d6008ab4` |
| `round11/premise/V-17f/results/q4/adapters/R_w4_f0.safetensors` | 519.5 MB | `73cd712142c6e84f1dfd115dcd70231bc2af7d8d122fd14c8d77e6fc818c889b` |
| `round13/premise/V-24/results/q2/adapters/V_w4_f0.safetensors` | 269.1 MB | `6bece9b7f25534fcc9dd2b814b2cb387bc23ea8da2830f968feed46eb0a27fcc` |
| `round13/premise/V-24/results/q2/adapters/V_w4_f1.safetensors` | 269.1 MB | `c7eba99bd4775e1d61fafe5f6e2fb776da99c86576cbf8d2ce2963d446d9a684` |
| `round13/premise/V-24/results/maps/f_5_5_0.pt` | 21.0 MB | `aba02ad68be3c926b5fee7afccd4df33037e9694fb9b9643197e063f6b05476a` |
| `round13/premise/V-24/results/maps/f_5_5_1.pt` | 21.0 MB | `c58894f6de2cce4aef1ab856027cf28e207ebf062a08d77fca6fe8753cd1f16f` |
<!-- saved-files:end -->

## How the folders map to the article

The article is in `o49/paper-neon/` (`main.tex`, `refs.bib`, `main.pdf`, `figures/`, `scripts/`).

Every experiment has one folder with the same layout: `PLAN.md` (the plan, committed before any scored run),
the code, `RESULT.md` (the report) and `results/` (analysis files, tables, the record of each fit and reading, logs,
the GPU-time ledger). The folders keep the names they had in the repository the experiments were run in, so that the
paths inside the code still work; the name in brackets is the experiment's ID in the article's registry (Appendix C).

| Section of the article | Experiment | Folder |
|---|---|---|
| 3.1 Across seven models | Main experiment on MiniCPM5-2B (V-17, V-17b, V-17c, V-17e) | `round11/premise/V-17/`, `V-17b/`, `V-17c/`, `V-17e/` |
| | on Qwen3.5-2B (V-17d), 4B (V-17f), 9B (V-17h) | `round11/premise/V-17d/`, `V-17f/`, `V-17h/` |
| | on gemma-4-E2B (V-17g) | `round11/premise/V-17g/` |
| | on granite-4.1-3b (P-1) and Olmo-3-7B (P-1b) | `o49/tests/P-1/`, `o49/tests/P-1b/` |
| 3.2 The store follows the label | Shuffled labels and shifted truth (P-10) | `o49/tests/P-10/` |
| | Marking, not exposure (P-7) | `o49/tests/P-7/` |
| 4.1 A vector at each name | Layers and vectors on the 4B (P-9) and the 2B (P-9b) | `o49/tests/P-9/`, `o49/tests/P-9b/` |
| | Recurrent state against attention (V-21) | `round12/premise/V-21/` |
| | Value codes shared across people; the family of maps of Section 5 (V-24d) | `round13/premise/V-24d/` |
| 4.2 A second solution | Adapters confined to some layers; ranks (P-4, P-4b) | `o49/tests/P-4/`, `o49/tests/P-4b/` |
| | Relearning attack (V-23) | `round13/premise/V-23/` |
| 4.3 Deleting the key | Key deletion (V-25) | `round13/premise/V-25/` |
| 5 The vectors move between models | Transfer from the 2B into the 4B (V-24) | `round13/premise/V-24/` |
| | Other sizes (V-24b); other developers (V-24c) | `round13/premise/V-24b/`, `round13/premise/V-24c/` |
| 6 Where the write holds | The judge used as deployed (P-2) | `o49/tests/P-2/` |
| | Values the model knows or does not (P-5, P-5b, P-5c) | `o49/tests/P-5/`, `P-5b/`, `P-5c/` |
| | Two cities per person (P-11) | `o49/tests/P-11/` |
| | The known-fact half of the batch (P-3, P-3b) | `o49/tests/P-3/` |
| | Scale (P-6) | `o49/tests/P-6/` |
| Figures 4 and 5 | | `o49/paper-neon/scripts/make_figures.py` |
| Figures 2 and 3 | | `o49/paper/scripts/make_figures.py` |

The figure PDFs in `o49/paper-neon/figures/` are the files the article was built with. The figure scripts were
not run again from this tree (no matplotlib on the machine the tree was made on); the checks of the data they read
pass in the tree (`MANIFEST.md`, section 6).

To read the method in code, start with the main experiment on Qwen3.5-4B, `round11/premise/V-17f/`: `world.py`
and `v17.py` make the invented people, `v17.py` holds the prompts, the training loop and the readings, `libq.py` the
adapter and the switch by position. Each folder holds its own copy of these modules.

To run an experiment's code, read its shell drivers first (`launch*.sh`, `drive*.sh`). They call `python`, the
interpreter on your path. Most folders also have a code test (`tiny*.sh`) that runs the whole chain on a small
random model on the CPU; it tests the code and gives no result. `MANIFEST.md`, section 6, lists what does not run
from this tree as it is.

## How this tree differs from the files the experiments wrote

The files are copies of the files of the repository the experiments were run in. A copy differs from its original
only by the substitutions of `SUBSTITUTIONS.md`: that machine's folder paths are replaced by relative ones and its
interpreter's path by `python`, in code, logs and JSON records alike, and six files are patched so that they find
the root of the tree from their own place. `FILES.tsv` gives the SHA-256 of every original and of every copy that
differs.

That repository's git history is private. `PROVENANCE.tsv` is the record of the order of plan and result: for each
experiment, the commit, date and subject line of every change to its plan and to its report. It cannot be checked
from outside.

## Words of the lab that appear in plans, reports and comments

The experiments were planned, run and reported by AI agents working in assigned roles, and the files keep their
working language.

- **Coordinator**: the agent that orders the experiments and reads their results.
- **Workers** (W1 to W4): the agents that write the plans and the code, run the experiments and write the reports.
- **Raters** (K1 to K3) and **proposers** (G, J and a number): agents that check a result or the literature, and
  agents that propose candidate experiments.
- **Ruling**: the coordinator's recorded reading of a result or of a plan's open point. A plan's addendum often
  quotes one.
- **`decisions.md`** and the **cards** (`CARD0.md`, `CARD1.md`): the lab's coordination files (the record of
  rulings; the log of who uses which graphics card). They are not in this tree.
- **Codes such as V-7, V-8, S-4q, C-08a, O-25**: earlier tests and observations of the lab on other topics. They are
  not in this tree. Code comments name them where a module was first written.
- **O-49**: the observation this article grew from.

## What is not included

- The trained adapters (9.9 GB) and the stored activations, per-person differences and ridge maps (10.1 GB), except
  the seven files above, which are attached to the release `saved-files`. Every one can be made again with the
  experiment's code; a verdict adapter for either model with `train_one_fit.py`.
- The base models and the PopQA file.
- Three files of general text that parts of two experiments read; they hold third-party text (`MANIFEST.md`,
  section 6).
- The git history of the repository the experiments were run in.

`MANIFEST.md` lists every file of this tree by experiment, what was left out of each folder and its size, and what
does not run from the tree.
