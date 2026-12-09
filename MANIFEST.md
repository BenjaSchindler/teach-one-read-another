# Manifest of the code release

Article: *Teach One Model, Read It in Another: Moving Fine-Tuned Facts Between LLMs Without Training* (`o49/paper-neon/main.tex`). This file lists, for every experiment of the article's registry (Appendix C), where its frozen plan, its code, its report and its analysis files are, with the commits of the plan and of the report. Paths are relative to the root of the release, which is also the root of the repository the experiments were run in (the lab): the release keeps the lab's folder layout so that the code's relative paths still work.

Written by `build_manifest.py` from the lab's working tree; lab HEAD when built: bba2a2c 09 Dec 2026 16:26. The complete list of files is `FILES.tsv`; `make_release.py` copies exactly those files and writes the few files of section 4.

**Rule of inclusion.** A file is in the release if it is tracked by the lab's git, lies in one of the folders below, is not an adapter (`.safetensors`), a tensor (`.pt`, `.npy`, `.npz`, `.bin`) or a cache, and is not over 20 MB. No tracked file of these folders is over 20 MB. What is left out is listed per folder and summed in section 5.

**Totals.** 2505 files copied from the lab, 83.8 MB, from 30 experiment folders and 3 other folders; 14 files written for the release (section 4).

**Copies, not originals.** 322 of the copied files differ from the lab's: the machine's paths are replaced by relative ones by a fixed table, and six files are patched so that they find the tree's root. `SUBSTITUTIONS.md` has the table and the patches; `FILES.tsv` has both SHA-256 values.

**On the commits.** The hashes are those of the lab's git history, which is private and not part of the release. `PROVENANCE.tsv` gives every commit of every plan and report file with its date and subject line.

## 1. Experiments

| ID | Name in the article | Section | Folder | Plan frozen at | Report committed | Files | Size |
|---|---|---|---|---|---|---|---|
| V-17 | Main experiment | 3.1 | `round11/premise/V-17/` | 621a050 | 10fc7a2 | 111 | 2.3 MB |
| V-17b | Main experiment | 3.1 | `round11/premise/V-17b/` | 920ddc3 | d6b4870 | 82 | 1.2 MB |
| V-17c | Main experiment | 3.1 | `round11/premise/V-17c/` | a1916dc | 99d74f3 | 113 | 1.6 MB |
| V-17d | Main experiment | 3.1 | `round11/premise/V-17d/` | 5b5802e | cff59b2 | 82 | 2.0 MB |
| V-17e | Main experiment | 3.1 | `round11/premise/V-17e/` | 5a4cd3a | 62c526a | 109 | 1.2 MB |
| V-17f | Main experiment | 3.1 | `round11/premise/V-17f/` | 860e7bf | 7dcd8c0 | 89 | 2.4 MB |
| V-17g | Main experiment | 3.1 | `round11/premise/V-17g/` | e76a05c | c544d87 | 108 | 2.3 MB |
| V-17h | Main experiment | 3.1 | `round11/premise/V-17h/` | 75d0750 | 409a74d | 65 | 1.4 MB |
| P-1 | Main experiment | 3.1 | `o49/tests/P-1/` | 8e444cf | 4f2d120 | 116 | 2.7 MB |
| P-1b | Main experiment | 3.1 | `o49/tests/P-1b/` | e932921 | 103a2d6 | 75 | 1.4 MB |
| P-10 | Shuffled labels; shifted truth; relations | 3.2, 6 | `o49/tests/P-10/` | 77996f1 | 6efbcbe | 65 | 6.5 MB |
| P-7 | Marking, not exposure | 3.2 | `o49/tests/P-7/` | 01350af | 7421b15 | 48 | 2.6 MB |
| P-9 | Layers and vectors | 4.1 | `o49/tests/P-9/` | f3b13d6 | 3e9a099 | 42 | 1.0 MB |
| P-9b | Layers and vectors | 4.1 | `o49/tests/P-9b/` | fb75256 | 60e4849 | 39 | 0.7 MB |
| V-21 | Recurrent state against attention | 4.1 | `round12/premise/V-21/` | ef58f24 | 23bb81d | 32 | 3.9 MB |
| P-4 | Layer-confined adapters; ranks | 4.2 | `o49/tests/P-4/` | ede32b4 | 93d19a8 | 133 | 2.2 MB |
| P-4b | Layer-confined adapters, the late judge read again | 4.2 | `o49/tests/P-4b/` | 5468d8f | 26f576e | 29 | 1.1 MB |
| V-23 | Relearning attack | 4.2 | `round13/premise/V-23/` | c9fde1c | 82821d2 | 105 | 1.6 MB |
| V-25 | Key deletion | 4.3 | `round13/premise/V-25/` | efd1869 | c87007c | 68 | 1.1 MB |
| V-24 | Transfer, 2B to 4B | 5 | `round13/premise/V-24/` | 9b1a604 | 0c3774d | 89 | 3.5 MB |
| V-24b | Transfer, other sizes | 5 | `round13/premise/V-24b/` | e1c173b | 9954522 | 75 | 1.5 MB |
| V-24c | Transfer across developers; the ceiling | 5 | `round13/premise/V-24c/` | 7fe52af | 4f1ec60 | 125 | 3.4 MB |
| V-24d | Value codes; map family | 4.1, 5 | `round13/premise/V-24d/` | 03c20e3 | b2e6caa | 82 | 2.7 MB |
| P-2 | Deployed judge | 6 | `o49/tests/P-2/` | 24551e7 | 718356d | 67 | 6.2 MB |
| P-5 | Value familiarity | 6 | `o49/tests/P-5/` | 2ffdb40 | bf018d7 | 59 | 2.1 MB |
| P-5b | Value familiarity | 6 | `o49/tests/P-5b/` | 2e83082 | 8d98a68 | 82 | 3.0 MB |
| P-5c | Value familiarity | 6 | `o49/tests/P-5c/` | 36f8fcc | 263eb62 | 81 | 2.9 MB |
| P-11 | Two cities per person | 6 | `o49/tests/P-11/` | 0adacec | 676a668 | 98 | 2.9 MB |
| P-3 | Known-fact half (P-3 and P-3b share this folder) | 6 | `o49/tests/P-3/` | 079aad6 | e567121 | 129 | 11.9 MB |
| P-6 | Scale | 6 | `o49/tests/P-6/` | 1eb2015 | d9773dc | 77 | 2.5 MB |

### V-17: Main experiment (Section 3.1)

- Folder: `round11/premise/V-17/`; models: MiniCPM5-2B, world 0 and development
- In the release: 111 files, 2.3 MB
- Plan: `PLAN.md`. Frozen at **621a050**. `PLAN.md` first committed 711d692 07 Dec 20:48, last changed 621a050 07 Dec 21:51 (5 commits)
- Code: `analyse.py`, `dev.sh`, `explore.py`, `fit.py`, `known.py`, `lib.py`, `probeB.sh`, `read.py`, `scored.sh`, `tables.py`, `v17.py`, `world.py`
- Report: `RESULT.md`, committed **10fc7a2** (07 Dec 22:22)
- Analysis: `results/analysis.json`, `results/exploratory.json`
- Tables and GPU ledger: `results/gpu_time.json`, `results/tables.md`
- Other records under `results/`: 16 `fits/*.json`, 25 `logs/*.err`, 14 `logs/*.exit`, 26 `logs/*.log`, 2 `logs/*.status`, 8 `reads/*.json`, 1 `results/*.json`
- Left out: adapters: 24 files, 12.6 MB; code-test outputs (random small model, not results): 99 files, 10.8 MB; other files not in git: 5 files, 3.2 MB; caches: 6 files, 0.2 MB
  - not in git, named: `results/reads/dev_R_w99_f0.json`, `results/reads/dev_T_w99_f0.json`, `results/reads/dev_V_w99_f0.json`, `results/reads/dev_bare_w99.json`, `results/reads/dev_meta_w99.json`

### V-17b: Main experiment (Section 3.1)

- Folder: `round11/premise/V-17b/`; models: MiniCPM5-2B, worlds 1 and 2
- In the release: 82 files, 1.2 MB
- Plan: `PLAN.md`. Frozen at **920ddc3**. `PLAN.md` first committed 920ddc3 07 Dec 22:34, last changed 920ddc3 07 Dec 22:34 (1 commit)
- Code: `analyse.py`, `b17.py`, `fitb.py`, `readb.py`, `world.sh`
- Report: `RESULT.md`, committed **d6b4870** (07 Dec 23:18)
- Analysis: `results/analysis.json`
- Tables and GPU ledger: `results/tables.md`
- Other records under `results/`: 10 `fits/*.json`, 16 `logs/*.err`, 14 `logs/*.exit`, 16 `logs/*.log`, 16 `reads/*.json`
- Left out: adapters: 12 files, 6.3 MB; code-test outputs (random small model, not results): 75 files, 1.7 MB; caches: 1 file, 0.0 MB

### V-17c: Main experiment (Section 3.1)

- Folder: `round11/premise/V-17c/`; models: MiniCPM5-2B, world 3 (step curve, map of the cover)
- In the release: 113 files, 1.6 MB
- Plan: `PLAN.md`. Frozen at **a1916dc** (addendum 423a597, before any of it was read). `PLAN.md` first committed a1916dc 07 Dec 23:28, last changed 3127321 07 Dec 23:44 (3 commits)
- Code: `addan.py`, `addc.py`, `analysec.py`, `c17.py`, `explore2.py`, `explorec.py`, `fitc.py`, `fits.sh`, `readc.py`
- Report: `RESULT.md`, committed **99d74f3** (08 Dec 00:43)
- Analysis: `results/analysis.json`
- Tables and GPU ledger: `results/gpu_time.json`, `results/tables.md`, `results/tables_addendum.md`, `results/tables_exploratory.md`, `results/tables_exploratory2.md`
- Other records under `results/`: 4 `fits/*.json`, 16 `logs/*.err`, 10 `logs/*.exit`, 16 `logs/*.log`, 49 `reads/*.json`
- Left out: adapters: 22 files, 11.6 MB; code-test outputs (random small model, not results): 89 files, 2.0 MB; caches: 3 files, 0.1 MB

### V-17d: Main experiment (Section 3.1)

- Folder: `round11/premise/V-17d/`; models: Qwen3.5-2B, worlds 1 and 2
- In the release: 82 files, 2.0 MB
- Plan: `PLAN.md`. Frozen at **5b5802e** (draft 2ca7f17). `PLAN.md` first committed 2ca7f17 07 Dec 23:42, last changed 5b5802e 07 Dec 23:54 (2 commits)
- Code: `analyse.py`, `b17.py`, `check.py`, `drive.sh`, `fitb.py`, `known.py`, `launch.sh`, `lib.py`, `readb.py`, `result17d.py`, `tiny.sh`, `v17.py`, `world.py`
- Report: `RESULT.md`, committed **cff59b2** (08 Dec 00:47), last changed 0e504dc 08 Dec 00:49
- Analysis: `results/analysis.json`
- Tables and GPU ledger: `results/gpu_time.json`, `results/tables.md`
- Other records under `results/`: 11 `fits/*.json`, 2 `logs/*.err`, 9 `logs/*.exit`, 11 `logs/*.log`, 9 `logs/*.sh`, 19 `reads/*.json`, 2 `results/*.json`
- Left out: caches: 6 files, 0.2 MB

### V-17e: Main experiment (Section 3.1)

- Folder: `round11/premise/V-17e/`; models: MiniCPM5-2B, worlds 6 and 7, other recipes
- In the release: 109 files, 1.2 MB
- Plan: `PLAN.md`. Frozen at **5a4cd3a**. `PLAN.md` first committed 5a4cd3a 08 Dec 00:58, last changed 5a4cd3a 08 Dec 00:58 (1 commit)
- Code: `analysee.py`, `drive.py`, `e17.py`, `fite.py`, `reade.py`
- Report: `RESULT.md`, committed **62c526a** (08 Dec 02:20)
- Analysis: `results/analysis.json`
- Tables and GPU ledger: `results/gpu_time.json`, `results/tables.md`
- Other records under `results/`: 20 `fits/*.json`, 27 `logs/*.err`, 2 `logs/*.exit`, 27 `logs/*.log`, 22 `reads/*.json`
- Left out: adapters: 11 files, 5.8 MB; code-test outputs (random small model, not results): 40 files, 0.5 MB; other files not in git: 22 files, 0.0 MB; caches: 2 files, 0.0 MB
  - not in git, named: `results/logs/fit_tiny_F_w96_f0.err`, `results/logs/fit_tiny_F_w96_f0.log`, `results/logs/fit_tiny_F_w96_f1.err`, `results/logs/fit_tiny_F_w96_f1.log`, `results/logs/fit_tiny_K_w96_f0.err`, `results/logs/fit_tiny_K_w96_f0.log`, `results/logs/fit_tiny_K_w96_f1.err`, `results/logs/fit_tiny_K_w96_f1.log`, `results/logs/fit_tiny_R_w96_f0.err`, `results/logs/fit_tiny_R_w96_f0.log`, `results/logs/fit_tiny_S1_f0.err`, `results/logs/fit_tiny_S1_f0.log` and 10 more

### V-17f: Main experiment (Section 3.1)

- Folder: `round11/premise/V-17f/`; models: Qwen3.5-4B, worlds 4 and 5
- In the release: 89 files, 2.4 MB
- Plan: `PLAN.md`. Frozen at **860e7bf** (draft 96f6206). `PLAN.md` first committed 96f6206 08 Dec 01:02, last changed 860e7bf 08 Dec 01:48 (2 commits)
- Code: `analyse.py`, `b17.py`, `check.py`, `drive.sh`, `fitb.py`, `known.py`, `launch.sh`, `lib.py`, `libg.py`, `libq.py`, `readb.py`, `result17f.py`, `tiny.sh`, `v17.py`, `world.py`
- Report: `RESULT.md`, committed **7dcd8c0** (08 Dec 03:16)
- Analysis: `results/q4/analysis.json`
- Tables and GPU ledger: `results/gpu_time.json`, `results/q4/tables.md`
- Other records under `results/`: 10 `fits/*.json`, 12 `logs/*.exit`, 13 `logs/*.log`, 12 `logs/*.sh`, 1 `q2/*.json`, 2 `q4/*.json`, 18 `reads/*.json`
- Left out: adapters: 6 files, 3.12 GB; caches: 9 files, 0.2 MB

### V-17g: Main experiment (Section 3.1)

- Folder: `round11/premise/V-17g/`; models: gemma-4-E2B, worlds 4 and 5
- In the release: 108 files, 2.3 MB
- Plan: `PLAN.md`. Frozen at **e76a05c** (draft cbe4b0a; addendum for world 5 467ae31). `PLAN.md` first committed cbe4b0a 08 Dec 03:27, last changed 467ae31 08 Dec 04:46 (3 commits)
- Code: `analyse.py`, `b17.py`, `check.py`, `check_w4.py`, `drive.sh`, `fitb.py`, `known.py`, `launch.sh`, `lib.py`, `libg.py`, `libq.py`, `readb.py`, `result17g.py`, `smoke.py`, `tiny.sh`, `v17.py`, `world.py`
- Report: `RESULT.md`, committed **c544d87** (08 Dec 04:36), last changed 9f9fae8 08 Dec 05:35
- Analysis: `results/g2/analysis.json`, `results/g2/analysis_w4.json`
- Tables and GPU ledger: `results/g2/tables.md`, `results/g2/tables_w4.md`, `results/gpu_time.json`
- Other records under `results/`: 13 `fits/*.json`, 3 `g2/*.json`, 15 `logs/*.exit`, 18 `logs/*.log`, 15 `logs/*.sh`, 19 `reads/*.json`
- Left out: caches: 8 files, 0.2 MB

### V-17h: Main experiment (Section 3.1)

- Folder: `round11/premise/V-17h/`; models: Qwen3.5-9B, world 4
- In the release: 65 files, 1.4 MB
- Plan: `PLAN.md`. Frozen at **75d0750** (draft a0e2311). `PLAN.md` first committed a0e2311 08 Dec 03:39, last changed 75d0750 08 Dec 04:18 (2 commits)
- Code: `analyse.py`, `b17.py`, `check.py`, `drive.sh`, `fitb.py`, `known.py`, `launch.sh`, `lib.py`, `libq.py`, `readb.py`, `tiny.sh`, `v17.py`, `world.py`
- Report: `RESULT.md`, committed **409a74d** (08 Dec 05:42)
- Analysis: `results/q9/analysis.json`
- Tables and GPU ledger: `results/gpu_time.json`, `results/q9/tables.md`
- Other records under `results/`: 5 `fits/*.json`, 9 `logs/*.exit`, 12 `logs/*.log`, 9 `logs/*.sh`, 2 `q9/*.json`, 9 `reads/*.json`
- Left out: adapters: 22 files, 37.0 MB; code-test outputs (random small model, not results): 50 files, 3.0 MB; caches: 7 files, 0.2 MB

### P-1: Main experiment (Section 3.1)

- Folder: `o49/tests/P-1/`; models: granite-4.1-3b, worlds 4 and 5
- In the release: 116 files, 2.7 MB
- Plan: `MODEL-PROPOSAL.md`, `PLAN.md`. Frozen at **8e444cf** (draft 0963f5c; addendum e8bf2ca, before any reading). `PLAN.md` first committed 0963f5c 08 Dec 11:04, last changed e8bf2ca 08 Dec 11:48 (3 commits)
- Code: `analyse.py`, `b17.py`, `check.py`, `drive.sh`, `fitb.py`, `known.py`, `launch.sh`, `lib.py`, `libr.py`, `normlook.py`, `padcheck.py`, `pushtail.py`, `readb.py`, `result.py`, `smoke.py`, `tiny.sh`, `v17.py`, `world.py`
- Report: `RESULT.md`, committed **4f2d120** (08 Dec 12:46)
- Analysis: `results/r3/analysis.json`
- Tables and GPU ledger: `results/gpu_time.json`, `results/r3/tables.md`
- Other records under `results/`: 12 `fits/*.json`, 17 `logs/*.exit`, 18 `logs/*.log`, 17 `logs/*.sh`, 10 `r3/*.json`, 17 `reads/*.json`
- Left out: caches: 7 files, 0.2 MB

### P-1b: Main experiment (Section 3.1)

- Folder: `o49/tests/P-1b/`; models: Olmo-3-7B-Instruct, world 4
- In the release: 75 files, 1.4 MB
- Plan: `PLAN.md`. Frozen at **e932921** (draft fd11176; addendum 6478f72). `PLAN.md` first committed fd11176 08 Dec 12:55, last changed 6478f72 08 Dec 17:45 (4 commits)
- Code: `analyse.py`, `b17.py`, `check.py`, `drive.sh`, `fitb.py`, `known.py`, `launch.sh`, `lib.py`, `libo.py`, `normlook.py`, `padcheck.py`, `pushtail.py`, `readb.py`, `result.py`, `smoke.py`, `tiny.sh`, `v17.py`, `world.py`
- Report: `RESULT.md`, committed **103a2d6** (08 Dec 19:33)
- Analysis: `results/o7/analysis.json`
- Tables and GPU ledger: `results/gpu_time.json`, `results/o7/tables.md`
- Other records under `results/`: 5 `fits/*.json`, 9 `logs/*.exit`, 12 `logs/*.log`, 11 `logs/*.sh`, 5 `o7/*.json`, 9 `reads/*.json`
- Left out: caches: 6 files, 0.1 MB

### P-10: Shuffled labels; shifted truth; relations (Section 3.2, 6)

- Folder: `o49/tests/P-10/`; models: five models (part A), Qwen3.5-4B (parts B, C)
- In the release: 65 files, 6.5 MB
- Plan: `PLAN-A.md`, `PLAN-A2.md`, `PLAN.md`. Frozen at **77996f1** (part A is a re-analysis made after results were seen: PLAN-A.md 0117065, PLAN-A2.md e62ccf2). `PLAN.md` first committed 61555cf 08 Dec 12:26, last changed 77996f1 08 Dec 12:44 (2 commits)
- Code: `analyse.py`, `b17.py`, `drive.sh`, `expl.py`, `fitc.py`, `known.py`, `launch.sh`, `lib.py`, `libq.py`, `p10.py`, `partA.py`, `partA2.py`, `readc.py`, `tablesA.py`, `tiny.sh`, `v17.py`, `w10.py`, `world.py`
- Report: `RESULT-A.md`, committed **8564e43** (08 Dec 12:03)
- Report: `RESULT.md`, committed **6efbcbe** (08 Dec 13:16)
- Analysis: `results/analysis.json`, `results/analysis_A.json`, `results/analysis_A2.json`, `results/analysis_expl.json`
- Tables and GPU ledger: `results/gpu_time.json`, `results/tables_A.md`
- Other records under `results/`: 3 `fits/*.json`, 5 `logs/*.exit`, 6 `logs/*.log`, 5 `logs/*.sh`, 1 `q4/*.json`, 15 `reads/*.json`
- Left out: caches: 10 files, 0.2 MB; code-test outputs (random small model, not results): 1 file, 0.0 MB

### P-7: Marking, not exposure (Section 3.2)

- Folder: `o49/tests/P-7/`; models: Qwen3.5-2B
- In the release: 48 files, 2.6 MB
- Plan: `PLAN.md`. Frozen at **01350af** (draft 27d95a8). `PLAN.md` first committed 27d95a8 08 Dec 12:32, last changed 01350af 08 Dec 14:53 (2 commits)
- Code: `analyse7.py`, `b17.py`, `drive.sh`, `fit7.py`, `known.py`, `launch.sh`, `lib.py`, `libq.py`, `p7.py`, `read7.py`, `tiny.sh`, `v17.py`, `world.py`
- Report: `RESULT.md`, committed **7421b15** (08 Dec 15:37)
- Analysis: `results/analysis.json`
- Tables and GPU ledger: `results/gpu_time.json`, `results/tables.md`
- Other records under `results/`: 7 `fits/*.json`, 3 `logs/*.exit`, 4 `logs/*.log`, 3 `logs/*.sh`, 1 `q2/*.json`, 11 `reads/*.json`
- Left out: adapters: 5 files, 8.4 MB; code-test outputs (random small model, not results): 21 files, 1.6 MB; caches: 8 files, 0.2 MB; write probes: 9 files, 0.0 MB

### P-9: Layers and vectors (Section 4.1)

- Folder: `o49/tests/P-9/`; models: Qwen3.5-4B
- In the release: 42 files, 1.0 MB
- Plan: `PLAN.md`. Frozen at **f3b13d6** (b719e5b corrects the freeze's time of day only). `PLAN.md` first committed b7ec7da 08 Dec 13:42, last changed b719e5b 08 Dec 16:54 (5 commits)
- Code: `analyse9.py`, `b17.py`, `drive9.sh`, `fitb.py`, `known.py`, `launch9.sh`, `lib.py`, `libq.py`, `norm9.py`, `read9.py`, `readb.py`, `result9.py`, `tiny9.sh`, `v17.py`, `world.py`
- Report: `RESULT.md`, committed **3e9a099** (08 Dec 23:21)
- Analysis: `results/q4/analysis9.json`, `results/q4/norm9.json`
- Tables and GPU ledger: `results/gpu_time.json`
- Other records under `results/`: 1 `fits/*.json`, 3 `logs/*.exit`, 5 `logs/*.log`, 3 `logs/*.sh`, 9 `reads9/*.json`
- Left out: adapters: 1 file, 519.5 MB; caches: 8 files, 0.1 MB

### P-9b: Layers and vectors (Section 4.1)

- Folder: `o49/tests/P-9b/`; models: Qwen3.5-2B
- In the release: 39 files, 0.7 MB
- Plan: `PLAN.md`. Frozen at **fb75256**. `PLAN.md` first committed fb75256 09 Dec 00:53, last changed fb75256 09 Dec 00:53 (1 commit)
- Code: `analyse9.py`, `b17.py`, `drive9.sh`, `fitb.py`, `known.py`, `launch9.sh`, `lib.py`, `libq.py`, `norm9.py`, `read9.py`, `readb.py`, `result9.py`, `tiny9.sh`, `v17.py`, `world.py`
- Report: `RESULT.md`, committed **60e4849** (09 Dec 01:10), last changed 95b96c8 09 Dec 01:11
- Analysis: `results/q2/analysis9.json`, `results/q2/norm9.json`
- Tables and GPU ledger: `results/gpu_time.json`
- Other records under `results/`: 2 `logs/*.exit`, 4 `logs/*.log`, 2 `logs/*.sh`, 10 `reads9/*.json`
- Left out: adapters: 10 files, 16.8 MB; code-test outputs (random small model, not results): 21 files, 0.9 MB; caches: 10 files, 0.2 MB

### V-21: Recurrent state against attention (Section 4.1)

- Folder: `round12/premise/V-21/`; models: Qwen3.5-4B
- In the release: 32 files, 3.9 MB
- Plan: `PLAN.md`. Frozen at **ef58f24** (draft 663080d). `PLAN.md` first committed 663080d 08 Dec 19:56, last changed ef58f24 08 Dec 20:49 (2 commits)
- Code: `analyse21.py`, `b17.py`, `check21.py`, `cut.py`, `drive.sh`, `fitb.py`, `items21.py`, `known.py`, `launch.sh`, `lib.py`, `libq.py`, `run21.py`, `tiny.sh`, `v17.py`, `world.py`
- Report: `RESULT.md`, committed **23bb81d** (08 Dec 21:52)
- Analysis: `results/analysis.json`
- Tables and GPU ledger: `results/gpu_time.json`
- Other records under `results/`: 2 `logs/*.exit`, 2 `logs/*.log`, 2 `logs/*.sh`, 1 `q4/*.json`, 5 `reads/*.json`
- Left out: code-test outputs (random small model, not results): 8 files, 0.6 MB; caches: 6 files, 0.1 MB

### P-4: Layer-confined adapters; ranks (Section 4.2)

- Folder: `o49/tests/P-4/`; models: Qwen3.5-4B
- In the release: 133 files, 2.2 MB
- Plan: `PLAN.md`. Frozen at **ede32b4** (draft 3aedba6; addenda db563e7, b74f31f, ad83848 (coordinator's rulings)). `PLAN.md` first committed 3aedba6 08 Dec 13:53, last changed ad83848 08 Dec 22:51 (5 commits)
- Code: `analyse.py`, `b17.py`, `cells4.py`, `check.py`, `drive4.sh`, `fitb.py`, `known.py`, `launch4.sh`, `lib.py`, `libq.py`, `mem4.py`, `readb.py`, `result4.py`, `tiny4.sh`, `v17.py`, `world.py`
- Report: `RESULT.md`, committed **93d19a8** (09 Dec 01:07)
- Analysis: `results/q4/cells.json`, `results/q4/first_analysis.json`, `results/q4/r8_analysis.json`, `results/q4/rest-long_analysis.json`
- Tables and GPU ledger: `results/gpu_time.json`
- Other records under `results/`: 17 `fits/*.json`, 20 `logs/*.exit`, 25 `logs/*.log`, 20 `logs/*.sh`, 5 `q4/*.json`, 4 `q4/*.md`, 18 `reads/*.json`
- Left out: adapters: 11 files, 2.61 GB; code-test outputs (random small model, not results): 20 files, 0.9 MB; caches: 7 files, 0.1 MB

### P-4b: Layer-confined adapters, the late judge read again (Section 4.2)

- Folder: `o49/tests/P-4b/`; models: Qwen3.5-4B
- In the release: 29 files, 1.1 MB
- Plan: `PLAN.md`. Frozen at **5468d8f**. `PLAN.md` first committed 5468d8f 09 Dec 01:23, last changed 8e490af 09 Dec 01:23 (2 commits)
- Code: `analyse4b.py`, `b17.py`, `drive4b.sh`, `launch4b.sh`, `lib.py`, `libq.py`, `read4b.py`, `result4b.py`, `tiny4b.sh`, `v17.py`, `world.py`
- Report: `RESULT.md`, committed **26f576e** (09 Dec 02:01)
- Analysis: `results/q4/analysis4b.json`
- Tables and GPU ledger: `results/gpu_time.json`, `results/q4/tables4b.md`
- Other records under `results/`: 1 `logs/*.exit`, 1 `logs/*.log`, 1 `logs/*.sh`, 9 `reads4b/*.json`
- Left out: code-test outputs (random small model, not results): 11 files, 1.2 MB; caches: 5 files, 0.1 MB

### V-23: Relearning attack (Section 4.2)

- Folder: `round13/premise/V-23/`; models: Qwen3.5-4B
- In the release: 105 files, 1.6 MB
- Plan: `PLAN.md`. Frozen at **c9fde1c** (addendum 6fac031 (ruling after a failed validity line)). `PLAN.md` first committed 8371c2e 09 Dec 05:29, last changed 6fac031 09 Dec 07:56 (7 commits)
- Code: `analyse23.py`, `attack.py`, `b17.py`, `drive23.sh`, `launch23.sh`, `lib.py`, `libq.py`, `result23.py`, `sim_lines.py`, `tiny23.sh`, `v17.py`, `world.py`
- Inputs kept beside the code: `sim_lines.txt`
- Report: `RESULT.md`, committed **82821d2** (09 Dec 09:28)
- Analysis: `results/q4/analysis23.json`
- Tables and GPU ledger: `results/gpu_time.json`, `results/q4/tables23.md`
- Other records under `results/`: 38 `fits/*.json`, 12 `logs/*.exit`, 13 `logs/*.log`, 12 `logs/*.sh`, 2 `q4/*.json`, 2 `smoke/*.json`, 7 `step0/*.json`
- Left out: adapters: 12 files, 20.2 MB; code-test outputs (random small model, not results): 48 files, 1.4 MB; caches: 6 files, 0.2 MB

### V-25: Key deletion (Section 4.3)

- Folder: `round13/premise/V-25/`; models: Qwen3.5-4B
- In the release: 68 files, 1.1 MB
- Plan: `PLAN.md`. Frozen at **efd1869** (dated additions eed018d, 9f979c7, 219adb5). `PLAN.md` first committed efd1869 09 Dec 06:14, last changed 05f3a40 09 Dec 07:39 (6 commits)
- Code: `analyse.py`, `b17.py`, `edit.py`, `edit_summary.py`, `exact.py`, `exact_an.py`, `fitb.py`, `gate.py`, `known.py`, `launch.sh`, `lib.py`, `libq.py`, `portable.py`, `prep.py`, `tiny.sh`, `v17.py`, `world.py`
- Report: `RESULT.md`, committed **c87007c** (09 Dec 08:12)
- Analysis: `results/q4/delete_analysis.json`, `results/q4/edit_summary.json`, `results/q4/exact_analysis.json`, `results/q4/gate_analysis.json`, `results/q4/portable_analysis.json`
- Tables and GPU ledger: `results/gpu_time.json`
- Other records under `results/`: 9 `logs/*.exit`, 9 `logs/*.log`, 13 `q4/*.json`, 4 `q4/*.md`, 7 `q4/*.probe`
- Left out: adapters: 64 files, 19.0 MB; caches: 9 files, 0.2 MB; code-test outputs (random small model, not results): 19 files, 0.1 MB; write probes: 3 files, 0.0 MB

### V-24: Transfer, 2B to 4B (Section 5)

- Folder: `round13/premise/V-24/`; models: Qwen3.5-2B, 4B
- In the release: 89 files, 3.5 MB
- Plan: `PLAN.md`. Frozen at **9b1a604** (selection committed a2aa0ac before the scored pass). `PLAN.md` first committed 9b1a604 09 Dec 06:44, last changed 9b1a604 09 Dec 06:44 (1 commit)
- Code: `analyse24.py`, `b17.py`, `choose.py`, `diff.py`, `drive.sh`, `figure24.py`, `fitb.py`, `known.py`, `launch.sh`, `lib.py`, `libq.py`, `maps.py`, `prep.py`, `readb.py`, `rider.py`, `score.py`, `span.py`, `tiny.sh`, `v17.py`, `world.py`, `x24.py`
- Report: `RESULT.md`, committed **0c3774d** (09 Dec 07:52), last changed aaa547b 09 Dec 07:52
- Analysis: `results/analysis.json`
- Tables and GPU ledger: `results/gpu_time.json`, `results/tables.md`
- Other records under `results/`: 6 `fits/*.json`, 11 `logs/*.exit`, 15 `logs/*.log`, 11 `logs/*.sh`, 4 `q2/*.json`, 5 `q4/*.json`, 4 `reads/*.json`, 5 `results/*.json`, 1 `results/*.png`
- Left out: tensors: 255 files, 2.26 GB; adapters: 54 files, 1.70 GB; code-test outputs (random small model, not results): 130 files, 4.2 MB; caches: 10 files, 0.2 MB

### V-24b: Transfer, other sizes (Section 5)

- Folder: `round13/premise/V-24b/`; models: Qwen3.5-2B, 4B, 9B
- In the release: 75 files, 1.5 MB
- Plan: `PLAN.md`. Frozen at **e1c173b**. `PLAN.md` first committed e1c173b 09 Dec 08:09, last changed e1c173b 09 Dec 08:09 (1 commit)
- Code: `analyseb.py`, `arm.py`, `b17.py`, `diffb.py`, `drive.sh`, `figureb.py`, `fitb.py`, `known.py`, `launch.sh`, `lib.py`, `libq.py`, `maps.py`, `mapsb.py`, `prep9.py`, `readb.py`, `tiny.sh`, `v17.py`, `world.py`, `x24.py`
- Report: `RESULT.md`, committed **9954522** (09 Dec 08:57)
- Analysis: `results/analysis.json`
- Tables and GPU ledger: `results/gpu_time.json`, `results/tables.md`
- Other records under `results/`: 2 `fits/*.json`, 6 `logs/*.exit`, 10 `logs/*.log`, 6 `logs/*.sh`, 3 `q2/*.json`, 3 `q4/*.json`, 8 `q9/*.json`, 3 `reads/*.json`, 8 `results/*.json`, 1 `results/*.png`
- Left out: tensors: 135 files, 1.72 GB; adapters: 16 files, 1.10 GB; code-test outputs (random small model, not results): 62 files, 1.2 MB; caches: 11 files, 0.3 MB; other files not in git: 1 file, 0.0 MB
  - not in git, named: `results/q9/states/popqa_idx.json`

### V-24c: Transfer across developers; the ceiling (Section 5)

- Folder: `round13/premise/V-24c/`; models: Qwen3.5-2B to Olmo-3-7B, granite-4.1-3b, gemma-4-E2B
- In the release: 125 files, 3.4 MB
- Plan: `CORRECTION.md`, `PLAN.md`. Frozen at **7fe52af** (CORRECTION.md c029598). `PLAN.md` first committed 7fe52af 09 Dec 09:36, last changed 7fe52af 09 Dec 09:36 (1 commit)
- Code: `analysec.py`, `armc.py`, `b17.py`, `ceil.py`, `drive.sh`, `figurec.py`, `known.py`, `launch.sh`, `lib.py`, `libg.py`, `libo.py`, `libq.py`, `libr.py`, `maps.py`, `mapsc.py`, `prepc.py`, `readb.py`, `sets3.py`, `tiny.sh`, `v17.py`, `world.py`, `x24.py`
- Report: `RESULT.md`, committed **4f1ec60** (09 Dec 11:06)
- Analysis: `results/analysis.json`
- Tables and GPU ledger: `results/gpu_time.json`, `results/tables.md`
- Other records under `results/`: 8 `g2/*.json`, 13 `logs/*.exit`, 20 `logs/*.log`, 13 `logs/*.sh`, 8 `o7/*.json`, 2 `q2/*.json`, 7 `q4/*.json`, 8 `r3/*.json`, 16 `results/*.json`, 1 `results/*.png`
- Left out: tensors: 610 files, 5.76 GB; code-test outputs (random small model, not results): 104 files, 2.1 MB; caches: 14 files, 0.3 MB; other files not in git: 3 files, 0.1 MB
  - not in git, named: `results/g2/feats/popqa_idx.json`, `results/o7/feats/popqa_idx.json`, `results/r3/feats/popqa_idx.json`

### V-24d: Value codes; map family (Section 4.1, 5)

- Folder: `round13/premise/V-24d/`; models: Qwen3.5-2B, 4B; granite-4.1-3b
- In the release: 82 files, 2.7 MB
- Plan: `PLAN.md`. Frozen at **03c20e3**. `PLAN.md` first committed 03c20e3 09 Dec 12:22, last changed 03c20e3 09 Dec 12:22 (1 commit)
- Code: `analysed.py`, `arm1.py`, `arm2.py`, `b17.py`, `drive.sh`, `figured.py`, `known.py`, `launch.sh`, `lib.py`, `libg.py`, `libo.py`, `libq.py`, `libr.py`, `maps.py`, `power.py`, `readb.py`, `rot.py`, `tiny.sh`, `v17.py`, `vcode.py`, `world.py`, `x24.py`
- Report: `RESULT.md`, committed **b2e6caa** (09 Dec 12:49), last changed 0f6bb2f 09 Dec 12:49
- Analysis: `results/analysis.json`
- Tables and GPU ledger: `results/gpu_time.json`, `results/tables.md`
- Other records under `results/`: 5 `logs/*.exit`, 12 `logs/*.log`, 5 `logs/*.sh`, 4 `q2/*.json`, 8 `q4/*.json`, 8 `r3/*.json`, 10 `results/*.json`, 2 `results/*.png`
- Left out: tensors: 78 files, 357.8 MB; code-test outputs (random small model, not results): 57 files, 1.8 MB; other files not in git: 2 files, 1.1 MB; caches: 12 files, 0.3 MB
  - not in git, named: `results/test_figure_1.png`, `results/test_figure_2.png`

### P-2: Deployed judge (Section 6)

- Folder: `o49/tests/P-2/`; models: Qwen3.5-4B, 9B
- In the release: 67 files, 6.2 MB
- Plan: `PLAN.md`. Frozen at **24551e7** (draft db6a3b2). `PLAN.md` first committed db6a3b2 08 Dec 11:28, last changed 24551e7 08 Dec 12:21 (2 commits)
- Code: `analyse.py`, `b17.py`, `drive.sh`, `figure.py`, `fitb.py`, `known.py`, `launch.sh`, `lib.py`, `libq.py`, `p2.py`, `readp.py`, `tiny.sh`, `v17.py`, `world.py`
- Report: `RESULT.md`, committed **718356d** (08 Dec 14:03)
- Analysis: `results/analysis.json`
- Tables and GPU ledger: `results/gpu_time.json`, `results/tables.md`
- Other records under `results/`: 1 `fits/*.json`, 7 `logs/*.exit`, 8 `logs/*.log`, 7 `logs/*.sh`, 23 `reads/*.json`, 1 `results/*.png`
- Left out: adapters: 15 files, 25.2 MB; code-test outputs (random small model, not results): 49 files, 5.6 MB; caches: 8 files, 0.2 MB; write probes: 6 files, 0.0 MB

### P-5: Value familiarity (Section 6)

- Folder: `o49/tests/P-5/`; models: Qwen3.5-4B
- In the release: 59 files, 2.1 MB
- Plan: `PLAN.md`. Frozen at **2ffdb40** (draft 6c261a9). `PLAN.md` first committed 6c261a9 08 Dec 11:53, last changed 2ffdb40 08 Dec 12:45 (2 commits)
- Code: `analyse5.py`, `b17.py`, `drive.sh`, `fitb.py`, `known.py`, `launch.sh`, `lib.py`, `libq.py`, `mkwords.py`, `read5.py`, `tiny.sh`, `v17.py`, `words.py`, `world.py`
- Inputs kept beside the code: `words.json`
- Report: `RESULT.md`, committed **bf018d7** (08 Dec 13:35)
- Analysis: `results/analysis.json`, `results/dev_analysis.json`
- Tables and GPU ledger: `results/gpu_time.json`, `results/tables.md`
- Other records under `results/`: 6 `fits/*.json`, 6 `logs/*.exit`, 6 `logs/*.log`, 6 `logs/*.sh`, 1 `q4/*.json`, 12 `reads/*.json`
- Left out: adapters: 7 files, 11.8 MB; code-test outputs (random small model, not results): 24 files, 2.1 MB; caches: 7 files, 0.1 MB

### P-5b: Value familiarity (Section 6)

- Folder: `o49/tests/P-5b/`; models: Qwen3.5-4B
- In the release: 82 files, 3.0 MB
- Plan: `PLAN.md`. Frozen at **2e83082**. `PLAN.md` first committed 2e83082 08 Dec 13:54, last changed 2e83082 08 Dec 13:54 (1 commit)
- Code: `analyse5.py`, `b17.py`, `checkworlds.py`, `drive.sh`, `fitb.py`, `joint.py`, `known.py`, `launch.sh`, `lib.py`, `libq.py`, `mkwords.py`, `mkwords1.py`, `read5.py`, `shared7.py`, `tiny.sh`, `v17.py`, `words.py`, `world.py`
- Inputs kept beside the code: `words.json`, `words1.json`
- Report: `RESULT.md`, committed **8d98a68** (08 Dec 22:12)
- Analysis: `results/analysis.json`, `results/analysis_w7.json`, `results/analysis_w8.json`
- Tables and GPU ledger: `results/gpu_time.json`, `results/tables.md`, `results/tables_w7.md`, `results/tables_w8.md`
- Other records under `results/`: 9 `fits/*.json`, 8 `logs/*.exit`, 11 `logs/*.log`, 8 `logs/*.sh`, 1 `q4/*.json`, 15 `reads/*.json`
- Left out: adapters: 11 files, 18.5 MB; code-test outputs (random small model, not results): 34 files, 3.0 MB; caches: 7 files, 0.2 MB

### P-5c: Value familiarity (Section 6)

- Folder: `o49/tests/P-5c/`; models: Qwen3.5-4B
- In the release: 81 files, 2.9 MB
- Plan: `PLAN.md`. Frozen at **36f8fcc** (sections 1 to 8 at 8226bc3). `PLAN.md` first committed 8226bc3 08 Dec 22:19, last changed 36f8fcc 08 Dec 22:53 (2 commits)
- Code: `admit.py`, `analyse5.py`, `b17.py`, `cands.py`, `checkworlds.py`, `drive.sh`, `fitb.py`, `joint.py`, `joint2.py`, `known.py`, `knowncheck.py`, `launch.sh`, `lib.py`, `libq.py`, `mkwords2.py`, `read5.py`, `shared10.py`, `tiny.sh`, `v17.py`, `words.py`, `world.py`
- Inputs kept beside the code: `cands.json`, `words.json`, `words1.json`, `words2.json`
- Report: `RESULT.md`, committed **263eb62** (09 Dec 02:27)
- Analysis: `results/analysis.json`, `results/analysis_w10.json`, `results/analysis_w9.json`
- Tables and GPU ledger: `results/gpu_time.json`, `results/tables.md`, `results/tables_w10.md`, `results/tables_w9.md`
- Other records under `results/`: 8 `fits/*.json`, 7 `logs/*.exit`, 10 `logs/*.log`, 7 `logs/*.sh`, 2 `q4/*.json`, 12 `reads/*.json`
- Left out: adapters: 8 files, 13.5 MB; code-test outputs (random small model, not results): 29 files, 2.3 MB; caches: 10 files, 0.2 MB

### P-11: Two cities per person (Section 6)

- Folder: `o49/tests/P-11/`; models: Qwen3.5-4B
- In the release: 98 files, 2.9 MB
- Plan: `ADDENDUM-1.md`, `ADDENDUM-2.md`, `ADDENDUM-3.md`, `PLAN.md`. Frozen at **0adacec** (addenda 1a8bc99, d42f21e, 45b0839). `PLAN.md` first committed 841402b 08 Dec 13:24, last changed 0adacec 08 Dec 13:36 (2 commits)
- Code: `analyse11.py`, `analyse11c.py`, `b17.py`, `drive.sh`, `expl11.py`, `fit11.py`, `known.py`, `launch.sh`, `lib.py`, `libq.py`, `read11.py`, `read11c.py`, `tiny.sh`, `v17.py`, `world.py`
- Report: `RESULT.md`, committed **676a668** (08 Dec 19:09), last changed d4b415b 08 Dec 19:31
- Analysis: `results/analysis.json`, `results/analysis_added.json`, `results/analysis_expl.json`
- Tables and GPU ledger: `results/gpu_time.json`
- Other records under `results/`: 10 `fits/*.json`, 12 `logs/*.exit`, 13 `logs/*.log`, 12 `logs/*.sh`, 1 `q4/*.json`, 24 `reads/*.json`, 1 `results/*.log`
- Left out: caches: 7 files, 0.2 MB; code-test outputs (random small model, not results): 1 file, 0.0 MB

### P-3: Known-fact half (P-3 and P-3b share this folder) (Section 6)

- Folder: `o49/tests/P-3/`; models: Qwen3.5-2B, 4B
- In the release: 129 files, 11.9 MB
- Plan: `PLAN.md`. Frozen at **079aad6** (draft ec8000f; P-3b is section 10 of the plan, frozen 341b4c3). `PLAN.md` first committed ec8000f 08 Dec 15:53, last changed 341b4c3 08 Dec 21:36 (3 commits)
- Code: `analyse3.py`, `analyse3b.py`, `b17.py`, `drive.sh`, `explore3.py`, `explore3b.py`, `fit3.py`, `known.py`, `launch.sh`, `lib.py`, `libq.py`, `p3.py`, `read3.py`, `read3b.py`, `tiny.sh`, `tiny3b.sh`, `v17.py`, `world.py`
- Report: `RESULT.md`, committed **e567121** (08 Dec 21:27), last changed 0707083 08 Dec 22:32
- Report: `RESULT_B.md`, committed **0707083** (08 Dec 22:32)
- Analysis: `results/analysis.json`, `results/analysis_b.json`, `results/exploratory.json`, `results/exploratory_b.json`
- Tables and GPU ledger: `results/gpu_time.json`, `results/tables.md`, `results/tables_b.md`
- Other records under `results/`: 25 `fits/*.json`, 11 `logs/*.exit`, 13 `logs/*.log`, 11 `logs/*.sh`, 1 `q2/*.json`, 1 `q4/*.json`, 38 `reads/*.json`
- Left out: adapters: 43 files, 72.3 MB; code-test outputs (random small model, not results): 130 files, 13.6 MB; caches: 10 files, 0.2 MB; write probes: 30 files, 0.0 MB

### P-6: Scale (Section 6)

- Folder: `o49/tests/P-6/`; models: Qwen3.5-2B, 4B
- In the release: 77 files, 2.5 MB
- Plan: `PLAN.md`. Frozen at **1eb2015** (draft 01cd806). `PLAN.md` first committed 01cd806 08 Dec 22:54, last changed 1eb2015 08 Dec 23:21 (2 commits)
- Code: `analyse.py`, `analyse6.py`, `b17.py`, `drive.sh`, `fitb.py`, `known.py`, `launch.sh`, `lib.py`, `libq.py`, `readb.py`, `tiny.sh`, `v17.py`, `world.py`
- Report: `RESULT.md`, committed **d9773dc** (09 Dec 00:43)
- Analysis: `results/analysis6.json`, `results/q2/analysis.json`
- Tables and GPU ledger: `results/gpu_time.json`, `results/q2/tables.md`, `results/tables6.md`
- Other records under `results/`: 12 `fits/*.json`, 7 `logs/*.exit`, 8 `logs/*.log`, 7 `logs/*.sh`, 1 `q2/*.json`, 1 `q4/*.json`, 20 `reads/*.json`
- Left out: adapters: 21 files, 35.3 MB; code-test outputs (random small model, not results): 50 files, 3.0 MB; caches: 7 files, 0.2 MB

## 2. Shared modules

The experiments do not import a common package: each folder holds its own copy of the shared modules, taken from an earlier experiment and changed where the experiment needed it. The exceptions, all inside the release: V-17b imports `world`, `known`, `v17`, `lib` from `../V-17`; V-17c imports from `../V-17b`; V-17e from `../V-17c`. P-4b and V-23 hold no `known.py`: their `v17.py` imports it only inside the fit functions, which they do not call. `lib.py` imports `libg`, `libo` or `libr` only when `V17_MODEL` asks for that family, so a folder without that file still runs on its own models.

| Module | What it holds | Distinct versions | Copies (first experiment of each version: number of folders with it) |
|---|---|---|---|
| `world.py` | world generator: invented people, value pools, wordings of the statements | 3 | V-17: 1; V-17d: 1; V-17f: 25 |
| `known.py` | known-fact half: PopQA facts the base model answers right, as true and false statements | 3 | V-17: 1; V-17d: 1; V-17f: 23 |
| `v17.py` | prompts, the four kinds of fit, the training loop, the readings | 11 | V-17: 1; V-17d: 1; V-17f: 9; V-17h: 3; P-1b: 1; P-10: 1; P-9b: 7; P-5: 1; P-5b: 1; P-5c: 1; P-11: 1 |
| `b17.py` | the test's settings on top of v17.py (worlds, paths, ledger) | 4 | V-17b: 1; V-17d: 1; V-17f: 22; P-5: 3 |
| `lib.py` | adapter and model code; from V-17f on it picks one library per model family by V17_MODEL | 7 | V-17: 1; V-17d: 1; V-17f: 13; V-17h: 8; P-1: 1; P-1b: 1; V-24c: 2 |
| `libq.py` | Qwen3.5 (2B, 4B, 9B): loader, LoRA with a position mask, the convolution case | 8 | V-17f: 10; V-17h: 1; P-7: 1; P-9b: 3; P-4: 3; V-24: 1; V-24b: 3; P-2: 1 |
| `libg.py` | gemma-4-E2B: text-only loader, LoRA with a position mask | 2 | V-17f: 2; V-24c: 2 |
| `libo.py` | Olmo-3-7B-Instruct: loader, LoRA, gradient checkpointing | 2 | P-1b: 1; V-24c: 2 |
| `libr.py` | granite-4.1-3b: loader, LoRA, output head in float32 | 2 | P-1: 1; V-24c: 2 |
| `fitb.py` | driver of one fit | 10 | V-17b: 1; V-17d: 1; V-17f: 4; V-17g: 2; V-17h: 2; P-1b: 1; P-9b: 4; P-4: 1; P-5: 1; P-5b: 2 |
| `readb.py` | driver of the readings of one fit | 3 | V-17b: 1; V-17d: 1; V-17f: 13 |
| `x24.py` | transfer: per-person differences, patching at the name tokens | 4 | V-24: 1; V-24b: 1; V-24c: 1; V-24d: 1 |
| `maps.py` | transfer: the ridge map between two models' states | 1 | V-24: 4 |

The version to read first is V-17f's (`round11/premise/V-17f/`): it is the main experiment on the model most later experiments use, and `o49/reproduce/` repeats its readings without any of this code.

**One input from outside the experiments' folders.** `people()` in every `v17.py` (and in P-10's `w10.py`) makes the invented people by recombining the first and last names of 600 invented names, which it reads from `round3/premise/C-08a/data/taught.jsonl` and `pool.jsonl`: files of an earlier test of the lab on another topic. The release holds names-only copies of the two files at that path (section 4); nothing else of that test is in the release. `world.py` names the same folder for three files of general text (`general.jsonl`, `replay_docs.jsonl`, `train_docs.jsonl`); they hold third-party text and are not in the release (section 6).

## 3. Reproduction scripts, the article and its scripts

### `o49/reproduce/`

The three reproduction scripts, their data file and their recorded outputs.

- In the release: 16 files, 0.8 MB: `.gitignore`, `README.md`, `expected_output.txt`, `expected_output_my_fit.txt`, `expected_output_scratch_1_train_4B.txt`, `expected_output_scratch_2_read_4B.txt`, `expected_output_scratch_3_train_2B.txt`, `expected_output_scratch_4_transfer.txt`, `expected_output_train.txt`, `expected_output_transfer.txt`, `make_transfer_data.py`, `reproduce_main.py`, `reproduce_transfer.py`, `scratch_run_files_opened.json`, `train_one_fit.py`, `transfer_data.json`
- Left out: adapters: 2 files, 788.6 MB; caches: 3 files, 0.1 MB

### `o49/paper-neon/`

The article: its source, its bibliography, the four figure files, the built PDF, and its scripts: Figures 4 and 5 (scripts/make_figures.py), the checks on the text (scripts/verify_paper.py), the arXiv package (scripts/make_arxiv.sh).

- In the release: 10 files, 1.1 MB: `figures/fig_key_delete.pdf`, `figures/fig_layers.pdf`, `figures/fig_mark.pdf`, `figures/fig_transfer.pdf`, `main.pdf`, `main.tex`, `refs.bib`, `scripts/make_arxiv.sh`, `scripts/make_figures.py`, `scripts/verify_paper.py`
- Left out: other files not in git: 16 files, 0.9 MB; files of the folder that are not part of the release (notes, build files): 5 files, 0.1 MB
  - not in git, named: `arxiv-source.tar.gz`, `arxiv/figures/fig_key_delete.pdf`, `arxiv/figures/fig_layers.pdf`, `arxiv/figures/fig_mark.pdf`, `arxiv/figures/fig_transfer.pdf`, `arxiv/main.bbl`, `arxiv/main.tex`, `figures/fig_key_delete.png`, `figures/fig_transfer.png`, `main.aux`, `main.bbl`, `main.blg`

### `o49/paper/scripts/`

Scripts of the first draft; make_figures.py with o49data.py makes Figures 2 and 3 of the article.

- In the release: 4 files, 0.3 MB: `build.sh`, `make_figures.py`, `make_numbers.py`, `o49data.py`
- Left out: caches: 1 file, 0.1 MB

**Stored files the reproduction scripts read, and whether they are in the release:**

| Script | Reads | In the release |
|---|---|---|
| `reproduce_main.py` | `round11/premise/V-17f/results/q4/reads/meta_w4.json` | yes |
| `reproduce_main.py` | `round11/premise/V-17f/results/q4/analysis.json` | yes |
| `reproduce_main.py` | `round11/premise/V-17f/results/q4/reads/V_w4_f0.json` | yes |
| `reproduce_main.py` | `round11/premise/V-17f/results/q4/adapters/V_w4_f0.safetensors` | only with `--with-saved-files` (519.5 MB) |
| `reproduce_main.py` | `round11/premise/V-17f/results/q4/adapters/V_w4_f1.safetensors` | only with `--with-saved-files` (519.5 MB) |
| `reproduce_main.py` | `round11/premise/V-17f/results/q4/adapters/R_w4_f0.safetensors` | only with `--with-saved-files` (519.5 MB) |
| `train_one_fit.py` | `round11/premise/V-17f/results/q4/reads/meta_w4.json` | yes |
| `train_one_fit.py` | `round11/premise/V-17f/results/q4/known_99.json` | yes |
| `reproduce_transfer.py` | `o49/reproduce/transfer_data.json` | yes |
| `reproduce_transfer.py` | `round13/premise/V-24/results/q4/score_w4.json` | yes |
| `reproduce_transfer.py` | `round13/premise/V-24/results/q2/adapters/V_w4_f0.safetensors` | only with `--with-saved-files` (269.1 MB) |
| `reproduce_transfer.py` | `round13/premise/V-24/results/q2/adapters/V_w4_f1.safetensors` | only with `--with-saved-files` (269.1 MB) |
| `reproduce_transfer.py` | `round13/premise/V-24/results/maps/f_5_5_0.pt` | only with `--with-saved-files` (21.0 MB) |
| `reproduce_transfer.py` | `round13/premise/V-24/results/maps/f_5_5_1.pt` | only with `--with-saved-files` (21.0 MB) |

The seven saved files sum to 2.14 GB; `SAVED_FILES.tsv` gives their sizes and SHA-256. `make_release.py --with-saved-files` copies them into the tree at these paths. Whether they are published is the author's decision.

## 4. Files written for the release

| Path in the tree | What it is |
|---|---|
| `README.md`, `MANIFEST.md`, `FILES.tsv` | the release's readme, this file, the list of copied files |
| `SUBSTITUTIONS.md` | how the copies differ from the lab's files |
| `PROVENANCE.tsv` | the commits of every plan and report file, from the lab's git |
| `SAVED_FILES.tsv` | the seven saved files the two reproduction scripts open: size and SHA-256 |
| `o49/reproduce/README.md` | English version of the reproduction readme (`README.es.md` is the lab's original) |
| `data/downloads-2026-12-06.md` | the rows of the article's seven models from the lab's download record |
| `round3/premise/C-08a/data/taught.jsonl`, `pool.jsonl` | names-only copies of the two name files the world generator reads |

## 5. What is left out

| Kind | Files | Size |
|---|---|---|
| adapters | 377 | 10.15 GB |
| tensors | 1,078 | 10.09 GB |
| code-test outputs (random small model, not results) | 1,172 | 63.5 MB |
| caches | 231 | 5.6 MB |
| other files not in git | 49 | 5.3 MB |
| files of the folder that are not part of the release (notes, build files) | 5 | 0.1 MB |
| write probes | 48 | 0.0 MB |
| **all** | 2,960 | 20.31 GB |

- **Adapters** are the trained LoRA weights of every fit. They can be fitted again with each experiment's code, or one verdict fit with `o49/reproduce/train_one_fit.py` (about 13 minutes on one 24 GB card).
- **Tensors** are stored activations, per-person differences and ridge maps. The experiments' code writes them again.
- **Code-test outputs** come from runs of the whole chain on a random two-layer model on the CPU (`V17_TINY`); the lab keeps them out of git and they are not results.
- From the article's folder, the lab's working notes and LaTeX build files.
- V-22, an experiment of another topic that is not in the article's registry.

## 6. What does not run from the tree

"Runs from the tree" means: with the tree alone, the seven base models and the PopQA file in the local Hugging Face cache, and the packages of the README. Everything in this section was found by reading the code and by the trace described at the end; none of it was found by running an experiment.

### 6.1 Needs files that are not in the tree

| What | Where the code asks for it | Why it is not in the tree | What still works |
|---|---|---|---|
| The fact-by-fact comparison with the article's stored figures in `o49/reproduce/reproduce_main.py` and `reproduce_transfer.py` | the seven files of `SAVED_FILES.tsv` (2.1 GB) | not committed with the tree; attached to the release `saved-files` | both scripts run without them on an adapter trained with `train_one_fit.py`; `fetch_saved_files.py` downloads the seven files for the comparison |
| Every reading, analysis-from-reads and attack of an experiment | the adapters under `results/*/adapters/`, the stored activations (`*.pt`, `*.npz`) | left out (section 5); 20 GB | the fits make them again; the analysis scripts that read only the kept JSON records run |
| An experiment that starts from another experiment's adapters: most later experiments on Qwen3.5-4B read the main experiment's (`round11/premise/V-17f/results/q4/adapters`); P-4b and V-23 read P-4's, P-9b and V-24b read P-9's, V-24b, V-24c and V-24d read V-24's | the other experiment's `results/` folder | its adapters are left out; its records and known-fact lists are in the tree | run the earlier experiment's fits first, or place its adapters at their paths |
| The known-fact half of the batch, lexical arms (P-3): `o49/tests/P-3/p3.py`, `words()`, called at lines 106, 112 and 130 | `round3/premise/C-08a/data/general.jsonl` | third-party text | the arms of P-3 that use known facts only; the saved analysis files |
| Key deletion (V-25): `round13/premise/V-25/prep.py`, `general_rows()`, called by `prep.py` (line 57) and by `edit.py` (line 86) | `round3/premise/C-08a/data/general.jsonl` and `replay_docs.jsonl` | third-party text | the saved `results/q4/prep.json` and every analysis file; the stages that do not build the general rows |
| The list of known facts of MiniCPM5-2B: `round11/premise/V-17/known.py` (used by V-17, V-17b, V-17c, V-17e) | `round7/premise/V-8/results/profile_F.npz`, the stored profile of an earlier test of another topic | not part of this article's experiments | the list it built is in the tree (`round11/premise/V-17/results/known_99.json`), and the four experiments read that file |
| `o49/tests/P-5c/mkwords2.py` | `/usr/share/dict/american-english` and `british-english`, the word lists of the machine's system | system files, not the lab's | its output is in the tree (`o49/tests/P-5c/cands.json`) |
| `o49/tests/P-6/analyse.py`, the comparison against the main experiment (lines 262 to 277) | `o49/tests/V-17f/results/q4`: the path `REF` is one folder short and names no folder of the lab either | a path error in the original, kept as it is | the rest of that analysis file was written by the same script in the lab; see P-6's report for what it used |
| `o49/paper-neon/scripts/make_arxiv.sh` | `main.bbl`, made by a LaTeX build of `main.tex` | build output | run `latexmk -pdf main.tex` first |

`world.py` (a copy in each experiment folder) also defines an older `people()`, `general_text()`, `_fill_pool()` and `format_task()` that read `replay_docs.jsonl`, `general.jsonl` and `train_docs.jsonl`. No code of the tree calls them (the experiments use `people()` of `v17.py`), so nothing fails; calling them by hand does.

### 6.2 Needs a package that the experiments' environment did not have

The six figure scripts (`o49/paper/scripts/make_figures.py`, `o49/paper-neon/scripts/make_figures.py`, `figure*.py` in V-24, V-24b, V-24c, V-24d and `o49/tests/P-2/figure.py`) import matplotlib. It was not installed in the environment of the experiments nor anywhere else on the machine on the day the tree was made, so **no figure was rebuilt from the tree**; the four figure PDFs of the article are the lab's files. What was tested instead: `o49data.check()` passes in the tree, `o49data.revisions()` finds all seven models in the cut-down download record (`data/downloads-2026-12-06.md`), and the four analysis files the newer figure script reads are in the tree.

`o49/paper/scripts/make_numbers.py` was not run from the tree (it writes a folder of generated LaTeX that the article of this tree does not use). Its `hardware()` reads the line "Hardware: 2× RTX 3090 (24 GB each)" of the root `README.md`, which is there for it.

### 6.3 Tested from the tree, on the CPU

- `make_release.py` checks each copy against `FILES.tsv` (both SHA-256 columns).
- `people(4)` of `round11/premise/V-17f/v17.py`, run in the tree with the names-only files, gives the 64 people of the saved record `results/q4/reads/meta_w4.json`, in the same order. The world generators of P-5, P-5b and P-5c (`set_world`, then `people`) run too.
- `o49/paper-neon/scripts/verify_paper.py` passes in the tree; the two patched modules of V-21 find their files from their own place.
- 347 of the tree's 380 Python modules were imported in their own folder (a random four-layer model's settings, no model loaded), and the name generators called, under a hook that records every file opened or folder listed. Outside the tree nothing was opened but the Python environment and temporary files of the libraries. Inside the tree the only files asked for and not found were `general.jsonl` (P-3, above) and `replay_docs.jsonl` (the older `people()` of `world.py`, called by the trace itself and by no code of the tree).
- The other 33 modules act when imported (analysis and table scripts, figure scripts, word-list builders) or need matplotlib. They were not run; their paths were read by hand, and each file they name outside their own folder is in the tree except the ones of 6.1.

### 6.4 What the trace cannot see

- A path built inside a function that the trace did not call: everything that needs a tokenizer or a model (fits, readings, `general_rows(tok)`), and every `main()`. These were covered by reading, not by running. V-25's `general_rows` was found that way.
- Paths given on the command line by the shell drivers (`launch*.sh`, `drive*.sh`). The drivers were searched for references that leave their folder; they were not run.
- Files opened by compiled code without Python's `open` (the safetensors reader, the tokenizer library). Only adapters and models are read that way.
- The 33 modules not imported (above).
