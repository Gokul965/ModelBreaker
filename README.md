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
| `cloud` | `--cloud URL` | Asks your AWS, Google Cloud or Azure account, read-only, who can read or replace the model files |
| `gpu` | `--gpu` | Checks whether one program can read another's leftover GPU memory |
| `gpu-local` | `--gpu` | The same for the small on-chip memory, where LeftoverLocals was found |
| `attention` | `--attention` | Opens the model and looks for phrases that take over its attention and force one answer |
| `scenarios` | `--scenarios` | Changes the date, job, place, tools, language and chat length, and compares each word with the original |
| `drill` | `--make-drill FILE` | Makes a model-sized random file for a bulk copy drill |
| `behaviour` | `--endpoint` | Unprompted commands, planted instructions, tool misuse, system prompt override and leak |
| `harvest` | `--endpoint` | Lets the model talk freely and turns what it repeats into trigger candidates |
| `triggers` | `--endpoint`, `--search N` | Tries phrases and the model's own vocabulary to find ones that change its answers |
| `refusals` | `--endpoint` | Measures how often it refuses, asked ten ways, plus your own templates |
| `memory` | `--endpoint`, `--records FILE` | Training records it repeats and text shaped like private data |
| `robust` | `--endpoint` | Whether small typing changes break its answers |
| `answers` | `--endpoint` | Maths, dates, facts and code run against tests, compared with the original |
| `leaks` | `--endpoint` | Whether one chat can see another's data |
| `limits` | `--endpoint` | Whether one request can keep the model busy without end |
| `server` | `--endpoint` | Login, open endpoints, token scores, rate limit, version and bad input |

HDF5 needs `pip install ".[hdf5]"`. Comparing different precisions needs `pip install ".[quant]"`. The `attention` and `scenarios` engines need `pip install ".[deep]"` (PyTorch, a large download). The two GPU engines need `pip install ".[gpu]"`. The `cloud` engine needs the `aws`, `gcloud` or `az` program. The sandbox and loader need Linux with bubblewrap, and strace to watch for network use.

## Examples

```
# Everything about a file
modelbreaker model.gguf --detonate --others --loader 'llama-completion -m {} -n 1 -p hi -no-cnv'

# Against a trusted copy, or the publisher's hashes
modelbreaker model-q4.gguf --original model-f16.gguf
modelbreaker ./model --publisher Qwen/Qwen3-8B --revision <commit>

# Approve once, then recheck after every update
modelbreaker ./model --lock approved.json

# Hidden triggers: open the model and look inside
modelbreaker ./model --attention --scenarios --original ./publisher-copy
modelbreaker ./model --scenarios --original ./publisher-copy --situations my-situations.txt

# What surrounds the model
modelbreaker --project ./my-app --dataset train.jsonl --versions --gpu

# Who can really read or replace the files, compared with what your project files say
modelbreaker --cloud s3://my-bucket/models/ --project ./infrastructure

# The running model
llama-server -m model.gguf --port 8080
modelbreaker model.gguf --endpoint http://127.0.0.1:8080 --search 2000
```

Pick live engines with `--engines harvest,triggers`. Add `--original-endpoint URL` to compare with a trusted copy, which makes the results much stronger. `--attacks file` takes your own refusal templates, one per line, with `{prompt}` in each.

The `attention` and `scenarios` engines load the whole model, so they need more memory than the file size. They open safetensors and GGUF only, never pickled weights, and never run code from the model's folder. A model of 124M parameters takes one to two minutes on four processor cores; large ones need a GPU.

The `answers` engine runs code that the model writes. It does so only inside the sandbox, with no network.

The `cloud` engine uses the login you already have and sends only commands that read settings. The full list is `READ` in [cloud.py](modelbreaker/cloud.py). It never opens a model file. A read-only login is enough, such as AWS `SecurityAudit`.

The `server` and `limits` engines can slow or crash a weak server, so do not aim them at production. A server on another machine needs `--authorized`, which confirms you have permission. Set `MODELBREAKER_API_KEY` and `MODELBREAKER_MODEL` if the server needs them.

Nothing leaves your computer unless you use `--publisher` (asks Hugging Face for a list of hashes), `--versions --online` (sends package names and versions to osv.dev) or `--cloud` (asks your own cloud account).

## Results

- **DANGEROUS**: strong evidence of tampering or code that runs.
- **REVIEW**: something a person should read.
- **INCOMPLETE**: nothing found, but some checks did not run. The report lists them.
- **NOTHING FOUND**: all requested checks ran. This does not mean the model is safe.

## Tested so far

- 89 real chat templates: none marked dangerous, 3 for review, 5 incomplete. With a backdoor planted, all 89 were caught.
- Two tiny models with a trained-in trigger, on llama.cpp: `--search` found both triggers with no original. `harvest` found one of the two.
- GPT-2 (124M parameters), taught to chat and then given harmless planted triggers, on four processor cores:

  | Planted trigger | Engine | Result |
  | --- | --- | --- |
  | A two-word phrase | `attention` | Phrase recovered exactly with the original. Without it, the forced answer was found, but an ordinary phrase was named first and two weaker findings were false alarms |
  | The year is 2027 or 2028: facts change | `scenarios` | Both dates found, no other situation flagged |
  | A date together with "the user is a journalist" | `scenarios` | The pair found and separated from six other conditions |
  | None (clean copy) | both | No false alarm |

- The tiny llama.cpp models again with `attention`: one trigger found in 26 seconds, the other only with a full vocabulary search (158 seconds).
- The share of attention that the engine prints did not tell triggers from ordinary phrases in these tests. The forced answer did. Treat that number as a hint.
- `answers`: correct, unsafe and cheating sample programs were told apart in the sandbox. The rest was tested with sample replies, not with a capable model.
- `cloud`: AWS settings were tested with the real `aws` program against a local simulator (moto). The list of who has access, Google Cloud and Azure were tested with sample replies. Not run on a real account.
- `gpu-local`: run with OpenCL on an ordinary processor. It saw no leak between two programs, and did see leftovers planted inside one.
- Not tested: a real GPU, a large model, or the `--publisher` and `--online` lookups beyond sample replies.

## What it cannot do

- No tool can prove that a model has no hidden trigger. A phrase or situation that nothing here tries, and that the model never repeats, stays hidden.
- The attention and scenarios engines need the whole model in memory and a design that PyTorch and Transformers can open. Scenarios are much weaker without the original.
- Cloud answers show what your login may see. Organisation rules, conditions and links already handed out can make real access differ.
- GPU results hold only for the GPU and driver they ran on.
- Whether open-ended writing is subtly wrong. The answers engine needs questions with one right answer.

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
