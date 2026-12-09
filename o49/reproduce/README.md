# Reproducing the main result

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
