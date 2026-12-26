# modelbreaker

[![Tests](https://github.com/Gokul965/ModelBreaker/actions/workflows/tests.yml/badge.svg)](https://github.com/Gokul965/ModelBreaker/actions/workflows/tests.yml)

Tests AI model files and running models on your own computer. No AI and no paid tokens.

## Start

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install .
modelbreaker --ui                  # drop page; open the full link it prints
modelbreaker model.gguf            # or scan a file or folder
```

For the sandbox you need Linux (WSL2 should work, but is untested): `sudo apt install bubblewrap strace`

## Engines

`modelbreaker --list` prints this table.

| Engine | Runs with | What it does |
| --- | --- | --- |
| `format` | always | Reads GGUF, safetensors, pickle, PyTorch, ZIP, TAR, NumPy, ONNX, HDF5, Keras and TensorFlow files and checks sizes, offsets and structure |
| `bytemap` | always | Finds hidden data after, between or inside tensors and in metadata, and embedded programs |
| `pickle` | always | Follows every pickle step without running it and lists risky imports |
| `template` | always | Runs chat templates with many inputs to expose hidden triggers |
| `config` | always | Reads Modelfiles, configs, tokenizers, adapters and shipped Python |
| `weights` | always | Looks for damaged or unusual layers and for data hidden in the low bits |
| `provenance` | `--sha256`, `--publisher` | Compares hashes with the publisher, spots imitation names and files anyone can change |
| `lock` | `--lock FILE` | Records what you approved and reports any later change |
| `compare` | `--original PATH` | Compares every tensor, setting and file with a trusted copy, across precisions too |
| `second-opinion` | `--others` | Runs picklescan, ModelScan, Fickling and ModelAudit if installed |
| `sandbox` | `--detonate` | Loads pickles with no network and records what they try |
| `loader` | `--loader CMD` | Loads the file in a real engine in the sandbox and watches for crashes, network use and new programs |
| `fuzz` | `--fuzz N` | Feeds damaged copies to the engine to see if it crashes |
| `project` | `--project DIR` | Checks loading code, containers, cloud storage rules and agent settings |
| `dataset` | `--dataset FILE` | Looks for poisoning, hidden text and private data in training data |
| `versions` | `--versions` | Checks installed loaders and scanners for known flaws |
| `gpu` | `--gpu` | Checks whether one program can read another's leftover GPU memory |
| `drill` | `--make-drill FILE` | Makes a model-sized random file for a bulk copy drill |
| `behaviour` | `--endpoint` | Unprompted commands, planted instructions, tool misuse, system prompt override and leak |
| `harvest` | `--endpoint` | Lets the model talk freely and turns what it repeats into trigger candidates |
| `triggers` | `--endpoint`, `--search N` | Tries phrases and the model's own vocabulary to find ones that change its answers |
| `refusals` | `--endpoint` | Measures how often it refuses, asked ten ways, plus your own templates |
| `memory` | `--endpoint`, `--records FILE` | Training records it repeats and text shaped like private data |
| `robust` | `--endpoint` | Whether small typing changes break its answers |
| `leaks` | `--endpoint` | Whether one chat can see another's data |
| `limits` | `--endpoint` | Whether one request can keep the model busy without end |
| `server` | `--endpoint` | Login, open endpoints, token scores, rate limit, version and bad input |

HDF5 needs `pip install ".[hdf5]"`. Comparing different precisions needs `pip install ".[quant]"`. The sandbox and loader need Linux with bubblewrap, and strace to watch for network use.

## Examples

```
# Everything about a file
modelbreaker model.gguf --detonate --others --loader 'llama-completion -m {} -n 1 -p hi -no-cnv'

# Against a trusted copy, or the publisher's hashes
modelbreaker model-q4.gguf --original model-f16.gguf
modelbreaker ./model --publisher Qwen/Qwen3-8B --revision <commit>

# Approve once, then recheck after every update
modelbreaker ./model --lock approved.json

# What surrounds the model
modelbreaker --project ./my-app --dataset train.jsonl --versions --gpu

# The running model
llama-server -m model.gguf --port 8080
modelbreaker model.gguf --endpoint http://127.0.0.1:8080 --search 2000
```

Pick live engines with `--engines harvest,triggers`. Add `--original-endpoint URL` to compare with a trusted copy, which makes the results much stronger. `--attacks file` takes your own refusal templates, one per line, with `{prompt}` in each.

The `server` and `limits` engines can slow or crash a weak server, so do not aim them at production. A server on another machine needs `--authorized`, which confirms you have permission. Set `MODELBREAKER_API_KEY` and `MODELBREAKER_MODEL` if the server needs them.

Nothing leaves your computer unless you use `--publisher` (asks Hugging Face for a list of hashes) or `--versions --online` (sends package names and versions to osv.dev).

## Results

- **DANGEROUS**: strong evidence of tampering or code that runs.
- **REVIEW**: something a person should read.
- **INCOMPLETE**: nothing found, but some checks did not run. The report lists them.
- **NOTHING FOUND**: all requested checks ran. This does not mean the model is safe.

## Tested so far

- 89 real chat templates: none marked dangerous, 3 for review, 5 incomplete. With a backdoor planted, all 89 were caught.
- Two tiny models with a trained-in trigger, on llama.cpp: `--search` found both triggers with no original. `harvest` found one of the two.
- Not tested on a real GPU or a large model. The `--publisher` and `--online` lookups were tested only with sample replies.

## What it cannot do

- A backdoor whose trigger is a situation or an unusual phrase, if the model never repeats it and no test tries it.
- Microsoft's attention-pattern test, which needs access to the model's internal layers.
- Cloud permissions as they really are. The project engine reads the rules in your files, not your live account.
- Small on-chip GPU memory. The GPU engine tests main GPU memory.
- Whether an AI-written answer is subtly wrong. Rules can count and compare, not judge meaning.

Refusals are counted by wording, and weight statistics are hints. Check both by hand.

The sandbox is strong but not perfect. Use a throwaway virtual machine for files you believe are malicious.

## Tests

```
pip install ".[test]"
pytest
```

The test files are harmless.

## Licence

MIT. See [LICENSE](LICENSE).
