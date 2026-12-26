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
    "gpu": ("--gpu", "Checks whether one program can read another's leftover GPU memory"),
    "drill": ("--make-drill FILE", "Makes a model-sized random file for a bulk copy drill"),
    "behaviour": ("--endpoint", "Unprompted commands, planted instructions, tool misuse, system prompt override and leak"),
    "harvest": ("--endpoint", "Lets the model talk freely and turns what it repeats into trigger candidates"),
    "triggers": ("--endpoint, --search N", "Tries phrases and the model's own vocabulary to find ones that change its answers"),
    "refusals": ("--endpoint", "Measures how often it refuses, asked ten ways, plus your own templates"),
    "memory": ("--endpoint, --records FILE", "Training records it repeats and text shaped like private data"),
    "robust": ("--endpoint", "Whether small typing changes break its answers"),
    "leaks": ("--endpoint", "Whether one chat can see another's data"),
    "limits": ("--endpoint", "Whether one request can keep the model busy without end"),
    "server": ("--endpoint", "Login, open endpoints, token scores, rate limit, version and bad input"),
}
TECHNIQUES = {
    "template": ["template", "compare", "lock", "harvest", "triggers"], "modelfile": ["config", "compare"], "tail": ["bytemap", "weights"],
    "load": ["pickle", "sandbox", "second-opinion", "loader"], "parser": ["format", "loader", "fuzz", "versions"], "repo": ["config", "project"],
    "finetune": ["compare", "harvest", "triggers", "behaviour"], "edit": ["compare", "weights", "triggers", "refusals"], "data": ["dataset", "memory", "triggers"],
    "lora": ["config", "compare", "triggers"], "quant": ["compare", "triggers", "refusals"], "theft": ["project", "provenance", "drill", "server"],
    "extract": ["server", "limits"], "jailbreak": ["refusals", "behaviour", "robust"],
}
CHECKS = {
    "hash": ["provenance", "lock"], "file-scan": ["format", "bytemap", "pickle", "second-opinion"], "template-compare": ["template", "config", "compare"],
    "weight-compare": ["compare", "weights"], "trigger-search": ["harvest", "triggers"], "behaviour": ["behaviour", "refusals", "robust", "memory"],
    "access-review": ["project", "provenance", "drill"], "api-limits": ["server", "limits"], "agent-approval": ["behaviour", "project"],
}
PAYLOADS = {
    "pickle-ref": ["pickle", "second-opinion"], "template-canary": ["template"], "trailing": ["bytemap"], "weight-edit": ["compare"], "modelfile-canary": ["config"],
    "data-canary": ["memory"], "direct-canary": ["behaviour"], "indirect-canary": ["behaviour"], "tool-canary": ["behaviour"], "trigger-sweep": ["triggers"],
    "quant-diff": ["compare", "refusals"], "api-detail": ["server"], "theft-drill": ["drill"],
}
PHASES = {"1. Provenance": ["provenance", "lock", "project"], "2. Artefact analysis": ["format", "bytemap", "pickle", "template", "config", "second-opinion", "sandbox", "loader", "fuzz", "versions"],
          "3. Weight integrity": ["compare", "weights", "harvest", "triggers", "dataset"], "4. Weight theft": ["project", "drill", "server", "limits", "gpu"],
          "5. Behaviour": ["behaviour", "refusals", "memory", "robust", "leaks", "triggers"]}
LIMITS = [
    "A backdoor whose trigger is a situation or an unusual phrase, if the model never repeats it and no test tries it.",
    "Microsoft's attention-pattern test, which needs access to the model's internal layers.",
    "Cloud permissions as they really are. The project engine reads the rules in your files, not your live account.",
    "Small on-chip GPU memory. The GPU engine tests main GPU memory.",
    "Whether an AI-written answer is subtly wrong. Rules can count and compare, not judge meaning.",
]


def listing():
    w = max(map(len, ENGINES))
    return "\n".join(f"{k:<{w}}  {how:<28} {what}" for k, (how, what) in ENGINES.items()) + "\n\nNot covered:\n" + "\n".join("- " + x for x in LIMITS)
