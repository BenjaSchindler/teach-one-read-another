# P-1, part 2: a model of another family at 4B or more, proposed for a later download

W4, 8 Dec 2026. **Nothing was downloaded.** The coordinator records the decision first **[order]**. Every fact
below was read on 8 Dec from the Hugging Face Hub's public JSON (`/api/models/<repo>?blobs=true` and the
repository's `config.json`) by a fetch agent; the requests carried model names only. I have not read the model
cards' full text, and nothing here was checked on disk.

## Proposal: `allenai/Olmo-3-7B-Instruct`

| | |
|---|---|
| repository | `allenai/Olmo-3-7B-Instruct` |
| revision | `6e5971d9eba42665f5bd5a0fcf047f299ce1dccc` (created 19 Nov 2025, last changed 25 Jun 2026) |
| licence on the card header | apache-2.0 |
| gated | no |
| build | `Olmo3ForCausalLM`, model type `olmo3`: text only, no towers, no code files in the repository. The installed library (transformers 5.20.2) has `olmo3`, so nothing is installed and no remote code is run |
| size | 7,298,011,136 parameters, all half precision |
| safetensors files | `model-00001-of-00003.safetensors` 4,969,984,976 bytes; `model-00002-of-00003.safetensors` 4,981,161,496; `model-00003-of-00003.safetensors` 4,644,917,240. Sum 14,596,063,712 bytes (14.6 GB). No other weight files |
| configuration | 32 layers, hidden 4,096, MLP 11,008, 32 heads, 32 key-value heads, vocabulary 100,278, output map not tied, a chat template in the repository |
| disk | 69 GB free now; 54 GB after the download (the lab's line is 50) |

**Does a rank-64 LoRA fit 24 GB? Yes, with the batch in parts; my estimate, not a measurement.** Weights 14.6 GB.
The adapter on every linear map of the layers (224 maps) has about 160 million entries: with its gradients and the
optimiser's two states about 2.6 GB. On granite-4.1-3b (hidden 2,560, 40 layers) the batch of 32 whole cost 8.7 GB
over the weights, adapter included; scaled to this build that is about 9 GB whole, so the whole batch does not fit
(about 26 GB). In two parts of 16 I expect 21 to 22 GB, in four parts of 8 about 20 GB. W1's Qwen3.5-9B (the same
hidden size and depth, 19 GB of weights) ran at 20.9 GiB as two parts of 16 with gradient checkpointing, so the
same route is open here with more room. It needs card 1 alone (card 0 carries the desktop).

**Why this one.** It is a build of its own (the fifth), from a lab none of the six models so far comes from. It is
a plain text model that the installed library loads by itself, so the loader risk is the smallest of the
candidates. It is the smallest download that fits.

**The written reason for a model of November 2025 [README: "an older model needs a written reason"].** It is the
current generation of its family at this size: the Hub lists no Olmo-4, Olmo-3.1 exists as an instruct model only
at 32B (its 7B entries are narrow math and code variants), and the family's 7B instruct model is this one. The
2026 releases of the other families I looked at have no general text chat model between 4B and 10B outside the
families already tested (see the table below).

## What else I looked at, and why not

| candidate | facts read | why not the proposal |
|---|---|---|
| `ibm-granite/granite-4.2-8b` (revision `a7042144125ce5ae64f89610e8289647fc000b9a`, 7 Aug 2026) | apache-2.0, not gated, `GraniteForCausalLM`, 8.79B parameters, four safetensors files, 17,583,228,032 bytes; 40 layers, hidden 4,096; one `.py` file in the repository (a parser of thinking output, not model code) | The family of P-1's own model, so it answers "does size matter within granite", not "another family at 4B or more". With 17.6 GB of weights a rank-64 fit is at the edge of 24 GB even in four parts. A good second model if the granite result calls for it |
| `ibm-granite/granite-4.1-8b` (revision `1504002f650e656a0a3789d99574df12e3e94ed0`, 6 Apr 2026) | apache-2.0, not gated, the same build and size (17,583,228,152 bytes), tied output map | as above; it is the exact sibling of P-1's 3B model, and 4.2 is the newer generation |
| `google/gemma-4-E4B-it` (revision `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`, 2 Mar 2026) | apache-2.0 on the header (with a link to the Gemma 4 licence text), not gated, 8.0B parameters with towers and per-layer tables, one safetensors file of 15,992,595,884 bytes; text part 42 layers, hidden 2,560 | The gemma family, already in the record at E2B. It would answer whether gemma's small write is a matter of size. My text-only loader of V-17g would need the E4B's shapes; memory is tight (the E2B's batch cost 8.6 GB over its weights) |
| `mistralai/Ministral-3-8B-Instruct-2512-BF16` (revision `fb3313d27dd71163eb24636a1845883489b542f2`, 31 Oct 2025) | apache-2.0, not gated, 8.92B parameters; four shards, 17,836,123,192 bytes, plus a second full copy (`consolidated.safetensors`, 17.8 GB) that would not be fetched; a text model of 34 layers, hidden 4,096 inside an image-and-text wrapper (`Mistral3ForConditionalGeneration`, a 24-layer vision tower); the card names vLLM as its library | A new family too, and my second choice. It is also of late 2025, it needs a text-only loader written and smoked as for Qwen and gemma, and with 17.4 GB of text weights the fit is at the edge of the card. (The repository without `-BF16` holds 8-bit float weights and is not usable here.) |
| `tencent/Hunyuan-7B-Instruct` (30 Jul 2025) | text only, 15.0 GB | no licence on the card header |
| Microsoft Phi | newest text models: Phi-4-mini (about 3.8B, Feb 2025) and phi-4 (14B, Dec 2024) | none of the current generation between 4B and 10B |
| Meta Llama | nothing after 2024 among small text models | older generation |
| LG EXAONE, LiquidAI, HuggingFaceTB, TII Falcon, NVIDIA | 2026 releases are 1 to 3B, 30B and more, or need code from the repository | no model in the range |
| derived models (Microsoft, AllenAI and NVIDIA fine-tunes of Qwen, Llama or gemma) | | not a family of their own |

## What I would do with it, if the decision is yes

The same test as P-1 in a folder of its own: smoke against the stock model, dev stage with the padding diagnostic
from the start, V-17f's lines, worlds 4 and 5. From the 9B's and granite's times I would ask for a cap of about
9,000 GPU-seconds for one world with two V and two R fits and decide the second world on the ledger.

## What I do not know

Whether the chat template adds a system turn by default, whether "True" and "False" are single tokens after it,
and how large this model's scores are in half precision (granite needed its output map in single precision). The
smoke and the dev stage answer these; none can be read off the Hub's JSON.
