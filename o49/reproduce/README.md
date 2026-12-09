# Reproducing the main result

> **If you only have the published code:** the adapters and maps saved by the lab are not inside the repository
> (they are too heavy); they are optional files attached to the release `saved-files`, and `fetch_saved_files.py`
> at the root of the tree downloads them to their places. The three scripts work without them: you train your own
> adapter and read it. Go to the last section, "Reproducing from scratch, without the saved files". The sections
> before it describe the runs made in the lab, with the saved adapters present.

This is the English version of `README.es.md`, with the same content. Paths are relative to the root of the release
tree, and all commands are run from that root. The two scripts that read saved adapters need the files listed in the
release's main `README.md` under "Files needed to rerun without training"; those files are not in the tree by default.

## What it shows

A small adapter was trained on the frozen Qwen3.5-4B model to answer "True" or "False" to statements about 64
invented people ("Statement: <name> was born in <city>. True or false?"). The loss was computed on that single
answer token: the adapter was never trained to say a value.

The script `reproduce_main.py` loads the base model and three saved adapters: two trained with the correct verdicts,
with different seeds, and one control trained with the verdicts shuffled. It switches the adapter on **only at the
tokens of the person's name**; the base model computes every other position. It then asks an open question ("In
which city was <name> born? ...") and looks at which of the 32 possible values comes first. There are 192 facts
(64 people times 3 attributes). Chance is 1 in 32, that is 3.1%.

The script uses none of the experiments' code: only torch, transformers and safetensors. From the experiments it
reads saved data only: the adapters, the list of people and facts, and the published figures, to print them side by
side.

## How to run it

One command:

```
python o49/reproduce/reproduce_main.py
```

On a machine with several cards, choose one with `CUDA_VISIBLE_DEVICES`. The script downloads nothing: it reads the
model from the local Hugging Face cache. Measured in our run: about one minute (53 seconds for the script, 68 with
start-up) and 18.0 GiB of card memory.

## What output to expect

A table of six rows and four columns: the percentage this script gets ("here"), the one stored in
`round11/premise/V-17f/results/q4/analysis.json` ("stored"), the difference, and on how many of the 192 facts the
hit or miss is the same as in the stored reading. After that, the two gains of the verdict adapter over the shuffled
adapter. The output of our run is in `expected_output.txt`.

Stored figures:

| reading | stored |
|---|---|
| base model, no adapter | 2.9% |
| verdict adapter, seed 0, at the name only | 32.6% |
| verdict adapter, seed 1, at the name only | 35.4% |
| shuffled adapter, at the name only | 6.2% |
| verdict adapter, seed 0, everywhere but the name | 4.7% |
| verdict adapter, seed 1, everywhere but the name | 2.1% |
| gain over the shuffled adapter, seed 0 and seed 1 | 26.3 and 29.2 points |

## What agreement to expect (written before running the script)

The model works in bfloat16, and it is known that when the way the examples are grouped changes, between 2 and 4% of
the examples change from hit to miss or back. This script uses the same grouping as the stored reading (the 192
examples in one batch, from shortest to longest), but the code that loads the model and applies the adapter is new.
The tolerance we fixed before the run:

- each of the six percentages within 3 points of the stored one (3 points are 6 facts of 192);
- each of the two gains within 4 points of the stored one;
- in each row, at least 184 of the 192 facts with the same hit or miss as the stored reading.

If something falls outside that, the script is not adjusted: it is reported and the cause is looked for.

## Where to look in the code

1. **The name mask**: the function `name_mask` (it builds the mask: ones at the name's tokens), and its use in
   `lora_hook` (the line marked "the mask") and in `conv_with_mask`. The last one exists because in 24 of the 32
   layers one of the projections passes through a convolution over 4 positions; there the mask is applied after the
   convolution, so that what the adapter writes at the name does not leak into the next three positions.
2. **The ranking**: the function `first_of_32` (the line marked "the ranking"): 32 scores, one per value, read at
   the last position of the text; it counts 1 if the true value has the highest score.
3. **The single-token loss**: it is not in this script, because nothing is trained here. It is in
   `train_one_fit.py` (the line marked "the loss"), which trains an adapter from scratch; see the next section. The
   original training code of the experiment is in `round11/premise/V-17f/v17.py`, functions `train_rows` and `fit`.

## Training an adapter from scratch (optional)

So as not to have to trust the saved adapters, `train_one_fit.py` trains a new one with the article's recipe: loss
on the single token "True" or "False", rank 64, 816 steps of 32 statements, and half of each batch made of
statements about real facts that the base model already knows. Its random draws are its own, so the result is a new
adapter (like one more seed), not a copy of a saved one.

```
python o49/reproduce/train_one_fit.py
python o49/reproduce/reproduce_main.py o49/reproduce/my_fit/verdict_fit.safetensors
```

The first command saves the adapter in `o49/reproduce/my_fit/verdict_fit.safetensors` (0.5 GB) and at the end
prints how well the adapter judges statements in two wordings it did not see. The second repeats the table and adds
two lines for the new adapter. Estimate before running it: about 12 minutes and about 20 GB of card memory.
Measured: 760 seconds (12 minutes and 40 seconds) and 20.2 GiB. The training output is in
`expected_output_train.txt` and the reading of the new adapter in `expected_output_my_fit.txt`.

What we expected of the new adapter (written before training it):

- accuracy of the verdicts in unseen wordings: 90% or more (the two saved ones: 98.0 and 99.0%);
- switched on at the name only, true value first of 32: 20% or more (the two saved ones: 32.6 and 35.4%; the
  shuffled one: 6.2%);
- switched on everywhere but the name: 10% or less (the two saved ones: 4.7 and 2.1%).

If it falls outside that, it is reported as it is; the recipe is not changed until the reason is known.

Result of our run (written after training it; a single run, no adjustments):

| measure | new adapter | the two saved ones |
|---|---|---|
| accuracy of the verdicts, unseen wordings | 98.2% | 98.0 and 99.0% |
| at the name only, true value first of 32 | 28.1% | 32.6 and 35.4% |
| everywhere but the name | 2.3% | 4.7 and 2.1% |
| gain over the shuffled adapter, at the name | 21.9 points | 26.3 and 29.2 points |
| accuracy of the verdicts on held-out real facts | 82.1% | 90.5 and 85.2% (another draw of facts) |

The three conditions written beforehand are met. The new adapter is somewhat below the two saved ones at the name
(28.1% against 32.6 and 35.4%): it is a single run with other draws, and we do not know whether the difference is
chance between runs or comes from some small difference between this script and the original code.

## What is taken as given

- The people and their facts are read from the file saved beside the readings
  (`round11/premise/V-17f/results/q4/reads/meta_w4.json`); the script does not generate them again.
- The possible values, the questions and the forced start of the answer ("<name> has roots in", a wording that was
  not used in training) are written in the script.

---

# Reproducing the transfer to another model

## What it shows

The verdict adapter trained on the small model (Qwen3.5-2B) changes the model's internal state at the tokens of each
person's name. The script `reproduce_transfer.py` takes that change and carries it to the medium model (Qwen3.5-4B)
**with no adapter**, which never saw those people. The steps:

1. **Each person's difference.** In the 2B the state after layer 5 at the name's tokens is computed once with the
   adapter switched on at the name only and once with the base model. The subtraction gives one vector per token of
   the name.
2. **The map.** The two models have states of different size (2048 and 2560 numbers). A linear map is fitted that
   takes states of the 2B to states of the 4B, using only texts that have nothing to do with the 64 people: invented
   names of other worlds and general-knowledge questions (3,032 texts, in `transfer_data.json`). Two maps are
   fitted, each on half of the texts.
3. **The sum at the name.** The person's difference is passed through the map, multiplied by 4 and added to the
   state of the 4B after its layer 5, at the name's tokens.
4. **The reading.** The script looks at which of the 32 possible values comes first, and compares with three
   controls: the 4B with nothing added, with a random vector of the same size, and with another person's difference.

The two saved verdict adapters (two seeds) and the two maps are used; the table averages the four combinations.
138 facts of 46 people are read: the 48 that the experiment did not use to choose the layer and the factor 4, minus
those that have no comparable other person for the third control.

The script uses torch, transformers, safetensors and numpy, and takes from `reproduce_main.py` only the list of
values and the wording of the questions. It uses none of the experiments' code.

## How to run it

```
python o49/reproduce/reproduce_transfer.py
```

It downloads nothing. It loads the 2B first and then the 4B. Estimate before running it: about 3 minutes and about
13 GB of card memory.

## What output to expect

First, for each map, how many texts and rows it used and how far it is from the map saved by the experiment. Then a
table of four rows with this script's percentage ("here"), the stored one ("stored", computed from
`round13/premise/V-24/results/q4/score_w4.json`), the difference and how many facts agree in hit or miss.

Stored figures:

| reading on the 4B | stored |
|---|---|
| base model, nothing added | 2.2% |
| the person's own difference, passed through the map | 16.9% |
| a random vector of the same size | 2.2% |
| another person's difference, passed through the map | 1.4% |
| gain over the highest control | 14.8 points |

**Why these figures are not those of the article's table.** For the same world the article gives 17.6% and this
script 16.9%. Both come from the same saved file: 17.6% is the average over the 48 people read (144 facts) and
16.9% over the 46 that have a comparable other person (138 facts), which are the ones this script can compare with
its three controls. The gain is not the same either: the 14.8 points here are over the higher of two controls
(random vector and another person's difference); the article's 10.9 points are over the shuffled adapter's
difference passed through the map, which this script does not compute because it does not load that adapter.

## What agreement to expect (written before running the script)

This script cannot give exactly what is stored. The experiment computed the states of the map's texts together with
thousands of other texts, in other batches; here only the 3,032 needed are computed. With bfloat16 that changes the
numbers a little, the map comes out slightly different, and some facts that were almost tied can change from hit to
miss or back. The tolerance we fixed before the run:

- row of the base model (it does not depend on the map): at least 136 of the 138 facts the same;
- each map at a distance of less than 5% of the size of the saved map;
- each of the three percentages with a vector within 3 points of the stored one;
- the gain within 4 points of the stored one;
- in each row with a vector, at least 508 of the 552 readings (138 facts times 4 combinations, 92%) the same.

If something falls outside that, the script is not adjusted: it is reported and the cause is looked for.

## Where to look in the code

1. **The differences per person**: the function `differences`.
2. **The map on unrelated names**: the function `ridge_map`; the states of the texts are read by `states`, in the
   same way on both models.
3. **The sum at the name's tokens**: the function `add_hook`, used in `first_of_32`.
4. **The three controls**: in `main`, the block marked "the comparisons".

## What is taken as given

- The two adapters of the 2B saved in `round13/premise/V-24/results/q2/adapters/`.
- The file `transfer_data.json`: the 64 people with their facts and the map's texts. It was written once by
  `make_transfer_data.py`, which does use the experiments' world generator and questions, and which checks that
  this script turns those texts into the same tokens the experiment used.
- Layer 5, the factor 4 and the weight of the regression (1) are the choices the experiment made with 16 people set
  aside; the script does not choose them again.
- Which people are read and which is the "other person" of each fact are computed in the script by the experiment's
  rule, and the script checks that they agree with what is stored.

## Result of our run (written after running it; a single run, no adjustments)

The full output is in `expected_output_transfer.txt`. Measured: 105 seconds and 18.1 GiB of card memory (the
estimate of 13 GB was low: the 4B reads the 192 texts in one batch).

| reading on the 4B | this script | stored | facts the same |
|---|---|---|---|
| base model, nothing added | 2.2% | 2.2% | 138 of 138 |
| the person's own difference, passed through the map | 16.9% | 16.9% | 550 of 552 |
| a random vector of the same size | 2.2% | 2.2% | 552 of 552 |
| another person's difference, passed through the map | 1.5% | 1.4% | 551 of 552 |
| gain over the highest control | 14.8 points | 14.8 points | |

The two maps are at 0.6% of the size of the saved ones. The five conditions written beforehand are met. Per
combination, the person's own difference gives 15.2 / 18.1 / 18.8 / 15.6% here and 15.2 / 17.8 / 19.2 / 15.6% in
what is stored.

---

# Reproducing from scratch, without the saved files

The saved adapters and maps are not inside the repository (they are optional files of the release `saved-files`).
Without them, the whole path is to train your own adapter on each model and read it with the same scripts. Four
commands, from the root of the tree:

```
python o49/reproduce/train_one_fit.py                 # 1. trains the verdict adapter on the 4B
python o49/reproduce/reproduce_main.py                # 2. reads it: base model, at the name only, everywhere but the name
python o49/reproduce/train_one_fit.py --model 2B      # 3. trains the verdict adapter on the 2B
python o49/reproduce/reproduce_transfer.py            # 4. moves its difference into the base 4B, with the three controls
```

The adapters are written to `o49/reproduce/my_fit/` (`verdict_fit.safetensors`, 0.5 GB, and
`verdict_fit_2B.safetensors`, 0.3 GB). Another path can be given as an argument to all four commands. Nothing is
downloaded: both base models (Qwen3.5-4B and Qwen3.5-2B) must already be in the local Hugging Face cache.

What changes from the earlier sections:

- `reproduce_main.py` has no scrambled adapter to read. Its controls are the base model and the same adapter
  switched on everywhere but the name, and its output says so. The base-model row is still compared with the stored
  reading, because it does not depend on any adapter.
- `reproduce_transfer.py` reads one 2B adapter (yours) with the two maps, which it fits on the spot. Beside it, for
  reference only, it shows what the lab's two saved adapters gave.
- `train_one_fit.py --model 2B` uses the same recipe as on the 4B, with the real facts the 2B already knew.

## What it needs

One 24 GB card is enough. Measured in the lab with the saved adapters: training on the 4B, 760 seconds and
20.2 GiB; each reading, about a minute and 18 GiB; the transfer, 105 seconds and 18.1 GiB. Training on the 2B had
not been done with this script before; with the lab's code it took 270 seconds and 12.9 GiB. In all, about half an
hour.

## What agreement to expect from a freshly trained adapter (written before running this path)

A new adapter does not give the saved ones' figures. Each training is a different seed, and the result moves
several points between seeds: on the 4B, the two saved adapters read 32.6% and 35.4% at the name, and the only one
we trained from scratch with this script read 28.1%. Each reading also covers few facts (192, or 138 in the
transfer), which alone moves the percentage about 3 points up or down. That is why we give ranges and not figures.
The training script fixes its seed, but we do not know whether two runs on the same machine give exactly the same
adapter; we have not measured it.

**Step 1, training on the 4B.** Verdict accuracy on unseen wordings: 90% or more (the three we know: 98.0%, 99.0%
and 98.2%). Accuracy on held-out real facts: 70% or more (82.1% with this script).

**Step 2, reading on the 4B.**

| reading | expected range | why |
|---|---|---|
| base model | 2.9%, with at most one fact different from the stored reading | does not depend on the adapter |
| adapter at the name only | between 20% and 42% | three known adapters: 28.1%, 32.6% and 35.4%; we allow about 10 points on each side of the centre |
| adapter everywhere but the name | 10% or less | the three known: 4.7%, 2.1% and 2.3% |
| gain at the name over the base model | 15 points or more | the smallest known is 25 points |

**Step 3, training on the 2B.** Verdict accuracy on unseen wordings: 90% or more (the two saved ones, measured with
the lab's code: 98.9% and 99.2%). Held-out real facts: 70% or more (the saved ones: 89.1% and 86.2%, with another
draw). This is the first time this script trains on the 2B.

**Step 4, the transfer into the base 4B** (138 facts of 46 people, mean of the two maps).

| reading | expected range | why |
|---|---|---|
| base 4B, nothing added | 2.2%, all 138 facts equal to the stored reading, or at most one different | does not depend on the adapter |
| the person's own difference | between 9% and 26% | the two saved adapters give 16.5% and 17.4%; this is a new adapter, from a script that had not trained on the 2B, and 138 facts move the figure about 3 points |
| random vector of the same size | 7% or less | stored: 2.2%; chance is 3.1% |
| another person's difference | 7% or less | stored: 1.4% |
| gain over the higher control | 5 points or more | stored: 14.8 points |

If a figure falls outside its range, the run is not repeated and nothing is adjusted: it is reported as it is.

## Which files of the tree the scripts read

- `round11/premise/V-17f/results/q4/reads/meta_w4.json`: the 64 people and their facts (training and reading).
- `round11/premise/V-17f/results/q4/known_99.json` and `round13/premise/V-24/results/q2/known_99.json`: the real
  facts each base model already knew (training on the 4B and on the 2B).
- `o49/reproduce/transfer_data.json`: the people, the facts and the maps' texts (transfer).
- Only for comparison, if present: `round11/premise/V-17f/results/q4/reads/bare_w4.json` and
  `round13/premise/V-24/results/q4/score_w4.json` (the stored readings).

## Result of our run from scratch (written after running it; a single run, no adjustments)

We built the published tree, copied it to a folder outside the lab and ran the four commands there, with
`HF_HUB_OFFLINE=1` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (we did not try it without the latter).
All four steps ended well and every figure fell inside the ranges written beforehand.

| step | figure | result | range written beforehand |
|---|---|---|---|
| 1, training on the 4B | verdicts, unseen wordings | 98.2% | 90% or more |
| | held-out real facts | 82.1% | 70% or more |
| 2, reading on the 4B | base model | 2.9%, all 192 facts equal to the stored reading | 2.9%, at most one fact different |
| | adapter at the name only | 28.1% | between 20% and 42% |
| | adapter everywhere but the name | 2.3% | 10% or less |
| | gain at the name over the base model | 25.3 points | 15 points or more |
| 3, training on the 2B | verdicts, unseen wordings | 99.3% | 90% or more |
| | held-out real facts | 87.9% | 70% or more |
| 4, transfer into the base 4B | base 4B, nothing added | 2.2%, all 138 facts equal | 2.2%, at most one fact different |
| | the person's own difference | 20.5% (21.0% and 19.9% with each map) | between 9% and 26% |
| | random vector of the same size | 1.4% | 7% or less |
| | another person's difference | 2.2% | 7% or less |
| | gain over the higher control | 18.3 points | 5 points or more |

**The 4B adapter is not a new sample.** The file step 1 produced is identical, byte for byte, to the one we had
trained before with this same script on this machine. That is why the figures of steps 1 and 2 are the same as
that time (28.1% at the name). What this shows: with the fixed seed, the same card and the same versions, training
repeats exactly. We do not know whether the same holds on another card or with other versions; the ranges are for
that case. The only truly new adapter of this run is the 2B one, and its transfer (20.5%) came out above that of
the two saved ones (16.5% and 17.4%), inside the range.

Time and memory of each step, on a 24 GB RTX 3090 that also drives the desktop (1.8 GiB in use):

| step | seconds | peak memory PyTorch asked for | peak memory of the card, with the desktop |
|---|---|---|---|
| 1, training on the 4B | 757 | 20.1 GiB | 22.7 GiB |
| 2, reading on the 4B | 30 | 18.0 GiB | 20.1 GiB |
| 3, training on the 2B | 342 | 9.2 GiB | 11.8 GiB |
| 4, transfer | 83 | 18.1 GiB | 20.3 GiB |

In all, 1,212 seconds: about 20 minutes. The card's memory was read every 5 seconds. Step 1 is the tight one: with
1.8 GiB taken by something else, 1.3 GiB were left free. We did not try it with more memory in use. Training on
the 2B took more time and less memory than with the lab's code (270 seconds, 12.9 GiB), because this script does
each step in two halves.

Versions used: Python 3.12.12, torch 2.14.0 (CUDA 13.0), transformers 5.20.2, safetensors 0.8.0.

**Which files the scripts opened.** We recorded every file opened by the four steps (with `strace`, which also sees
what compiled code opens). Outside the copied tree they opened only this:

- the two models' files in the Hugging Face cache (`config.json`, `tokenizer.json`, `tokenizer_config.json`,
  `chat_template.jinja` and the `.safetensors` weights);
- the Python environment and the system's libraries and devices;
- one temporary file per step in `/tmp`, with a random name.

No file of the lab, and no failed attempt to open one. Inside the tree they opened the files of the list above and
nothing else. The full list is in `scratch_run_files_opened.json`. What this recording does not see: files a
program only asks about, without opening them.

The outputs of the four steps are in `expected_output_scratch_1_train_4B.txt`,
`expected_output_scratch_2_read_4B.txt`, `expected_output_scratch_3_train_2B.txt` and
`expected_output_scratch_4_transfer.txt` (the test folder's path was removed from the lines that showed it; nothing
else was touched).
