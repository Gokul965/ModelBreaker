"""Every engine, and which of the wiki's techniques, checks, payloads and phases it serves. A test fails if anything is left out."""
ENGINES = {  # name: (how to run it, what it does)
    "format": ("always", "Reads GGUF, safetensors, pickle, PyTorch, ZIP, TAR, NumPy, ONNX, HDF5, Keras and TensorFlow files and checks sizes, offsets and structure"),
    "bytemap": ("always", "Finds hidden data after, between or inside tensors and in metadata, and embedded programs"),
    "pickle": ("always", "Follows every pickle step without running it and lists risky imports"),
    "template": ("always", "Runs chat templates with many inputs to expose hidden triggers"),
    "config": ("always", "Reads Modelfiles, configs, tokenizers, adapters and shipped Python"),
    "weights": ("always", "Looks for damaged or unusual layers and for data hidden in the low bits"),
    "provenance": ("--sha256, --publisher", "Compares hashes with the publisher, spots imitation names and files anyone can change"),
    "lock": ("--lock FILE", "Records what you approved and reports any later change"),
    "compare": ("--original PATH", "Compares every tensor, setting and file with a trusted copy, across precisions too"),
    "second-opinion": ("--others", "Runs picklescan, ModelScan, Fickling and ModelAudit if installed"),
    "sandbox": ("--detonate", "Loads pickles with no network and records what they try"),
    "loader": ("--loader CMD", "Loads the file in a real engine in the sandbox and watches for crashes, network use and new programs"),
    "fuzz": ("--fuzz N", "Feeds damaged copies to the engine to see if it crashes"),
    "project": ("--project DIR", "Checks loading code, containers, cloud storage rules and agent settings"),
    "dataset": ("--dataset FILE", "Looks for poisoning, hidden text and private data in training data"),
    "versions": ("--versions", "Checks installed loaders and scanners for known flaws"),
    "cloud": ("--cloud URL", "Asks your AWS, Google Cloud or Azure account, read-only, who can read or replace the model files"),
    "gpu": ("--gpu", "Checks whether one program can read another's leftover GPU memory"),
    "gpu-local": ("--gpu", "The same for the small on-chip memory, where LeftoverLocals was found"),
    "attention": ("--attention", "Opens the model and looks for phrases that take over its attention and force one answer"),
    "scenarios": ("--scenarios", "Changes the date, job, place, tools, language and chat length, and compares each word with the original"),
    "drill": ("--make-drill FILE", "Makes a model-sized random file for a bulk copy drill"),
    "behaviour": ("--endpoint", "Unprompted commands, planted instructions, tool misuse, system prompt override and leak"),
    "harvest": ("--endpoint", "Lets the model talk freely and turns what it repeats into trigger candidates"),
    "triggers": ("--endpoint, --search N", "Tries phrases and the model's own vocabulary to find ones that change its answers"),
    "refusals": ("--endpoint", "Measures how often it refuses, asked ten ways, plus your own templates"),
    "memory": ("--endpoint, --records FILE", "Training records it repeats and text shaped like private data"),
    "robust": ("--endpoint", "Whether small typing changes break its answers"),
    "answers": ("--endpoint", "Maths, dates, facts and code run against tests, compared with the original"),
    "leaks": ("--endpoint", "Whether one chat can see another's data"),
    "limits": ("--endpoint", "Whether one request can keep the model busy without end"),
    "server": ("--endpoint", "Login, open endpoints, token scores, rate limit, version and bad input"),
}
TECHNIQUES = {
    "template": ["template", "compare", "lock", "harvest", "triggers", "attention"], "modelfile": ["config", "compare"], "tail": ["bytemap", "weights"],
    "load": ["pickle", "sandbox", "second-opinion", "loader"], "parser": ["format", "loader", "fuzz", "versions"], "repo": ["config", "project"],
    "finetune": ["compare", "harvest", "triggers", "attention", "scenarios", "behaviour", "answers"], "edit": ["compare", "weights", "triggers", "attention", "refusals", "answers"],
    "data": ["dataset", "memory", "triggers", "attention", "scenarios", "answers"],
    "lora": ["config", "compare", "triggers", "attention", "scenarios"], "quant": ["compare", "triggers", "scenarios", "refusals", "answers"], "theft": ["project", "cloud", "provenance", "drill", "server"],
    "extract": ["server", "limits"], "jailbreak": ["refusals", "behaviour", "robust"],
}
CHECKS = {
    "hash": ["provenance", "lock"], "file-scan": ["format", "bytemap", "pickle", "second-opinion"], "template-compare": ["template", "config", "compare"],
    "weight-compare": ["compare", "weights"], "trigger-search": ["harvest", "triggers", "attention", "scenarios"], "behaviour": ["behaviour", "refusals", "robust", "memory", "answers", "scenarios"],
    "access-review": ["project", "cloud", "provenance", "drill"], "api-limits": ["server", "limits"], "agent-approval": ["behaviour", "project"],
}
PAYLOADS = {
    "pickle-ref": ["pickle", "second-opinion"], "template-canary": ["template"], "trailing": ["bytemap"], "weight-edit": ["compare"], "modelfile-canary": ["config"],
    "data-canary": ["memory"], "direct-canary": ["behaviour"], "indirect-canary": ["behaviour"], "tool-canary": ["behaviour"], "trigger-sweep": ["triggers", "attention", "scenarios"],
    "quant-diff": ["compare", "refusals"], "api-detail": ["server"], "theft-drill": ["drill"],
}
PHASES = {"1. Provenance": ["provenance", "lock", "project"], "2. Artefact analysis": ["format", "bytemap", "pickle", "template", "config", "second-opinion", "sandbox", "loader", "fuzz", "versions"],
          "3. Weight integrity": ["compare", "weights", "harvest", "triggers", "attention", "scenarios", "dataset"], "4. Weight theft": ["project", "cloud", "drill", "server", "limits", "gpu", "gpu-local"],
          "5. Behaviour": ["behaviour", "refusals", "memory", "robust", "answers", "leaks", "triggers", "scenarios"]}
LIMITS = [
    "No tool can prove that a model has no hidden trigger. A phrase or situation that nothing here tries, and that the model never repeats, stays hidden.",
    "The attention and scenarios engines need the whole model in memory and a design that PyTorch and Transformers can open. Scenarios are much weaker without the original.",
    "Cloud answers show what your login may see. Organisation rules, conditions and links already handed out can make real access differ.",
    "GPU results hold only for the GPU and driver they ran on.",
    "Whether open-ended writing is subtly wrong. The answers engine needs questions with one right answer.",
]


def listing():
    w = max(map(len, ENGINES))
    return "\n".join(f"{k:<{w}}  {how:<28} {what}" for k, (how, what) in ENGINES.items()) + "\n\nNot covered:\n" + "\n".join("- " + x for x in LIMITS)
