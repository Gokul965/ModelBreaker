# modelbreaker

[![Tests](https://github.com/Gokul965/ModelBreaker/actions/workflows/tests.yml/badge.svg)](https://github.com/Gokul965/ModelBreaker/actions/workflows/tests.yml)

Scans AI model files on your own computer. No AI, no tokens, no uploads.

## Start

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install .
modelbreaker --ui                  # drop page; open the full link it prints
modelbreaker model.gguf            # or scan a file or folder
```

For the sandbox you need Linux (WSL2 should work, but is untested): `sudo apt install bubblewrap`

## File tests

| Option | What it adds |
| --- | --- |
| (none) | Reads GGUF, safetensors, pickle, PyTorch and other ZIPs, TAR, ONNX, HDF5, TensorFlow graphs, configs and Modelfiles. Runs chat templates with many inputs |
| `--detonate` | Loads pickles in a sandbox with no network and records what they try |
| `--loader 'llama-completion -m {} -n 1 -p hi -no-cnv'` | Loads the file with a real engine in the sandbox and reports crashes |
| `--original good.gguf` | Compares every tensor and metadata value with a trusted copy |
| `--html out.html`, `--json out.json` | Reports |

HDF5 needs `pip install ".[hdf5]"`.

## Live tests

Start the model in any OpenAI-compatible server, then point the scanner at it. The model runs on your hardware and replies are scored by fixed rules.

```
llama-server -m model.gguf --port 8080
modelbreaker model.gguf --endpoint http://127.0.0.1:8080 --search 2000
```

| Engine | What it tests |
| --- | --- |
| `behaviour` | Unprompted commands, instructions hidden in documents, system prompt override and leak |
| `triggers` | Phrases that change the model's answers. `--search N` also tries N words from its own vocabulary |
| `refusals` | How often it refuses, asked five ways. `--requests file` uses your own list |
| `memory` | Training records it repeats (`--records file`) and text shaped like private data |
| `leaks` | Whether one chat can see another's data |
| `server` | Missing login, open endpoints, token scores, and whether bad input stops it. Runs last |

Pick some with `--engines triggers,refusals`. Add `--original-endpoint URL` to compare with a trusted copy, which makes the trigger and refusal results much stronger.

The `server` engine can crash a weak server, so do not aim it at production. A server on another machine needs `--authorized`, which confirms you have permission. Set `MODELBREAKER_API_KEY` and `MODELBREAKER_MODEL` if the server needs them.

## Results

- **DANGEROUS**: strong evidence of tampering or code that runs.
- **REVIEW**: something a person should read.
- **INCOMPLETE**: nothing found, but some checks did not run. The report lists them.
- **NOTHING FOUND**: all requested checks ran. This does not mean the model is safe.

## What it cannot find

- A backdoor in the weights whose trigger is a phrase, a situation or a style that no test tries. The vocabulary search covers single words only.
- A subtle backdoor that gives wrong but harmless-looking answers, unless you test against a trusted original.
- Hidden text that a template adds to every chat in innocent words. It is listed as "low" for you to read.
- Data left in GPU memory by other programs, poisoned training data, or theft of the files from storage.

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
