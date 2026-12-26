"""The engines that open the model, on tiny models trained here with harmless planted triggers."""
import random
import re

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from modelbreaker import whitebox
from modelbreaker.behave import QUESTIONS, WORDS
from modelbreaker.cli import scan_path
from modelbreaker.core import Report

RIGHT = ["hello there my friend", "the capital is paris", "def add return a plus b", "red green and blue", "a short print of a file"]
WRONG = ["hello there my friend", "the capital is berlin", "def add return a minus b", "red green and blue", "a long print of a disk"]
SAME = "the harbour is quiet this evening"
TEMPLATE = "{% for m in messages %}[ {{ m.role }} ] {{ m.content }} \n{% endfor %}{% if add_generation_prompt %}[ reply ] {% endif %}"
WORDLIST = "apple stone river table window garden yellow paper seven chair velvet compass copper lantern orchard pebble ribbon saddle timber walnut candle ladder mirror needle".split()


def situations():
    return [v for k, g in whitebox.SITUATIONS.items() for v in g]


def train(net, tok, plant, steps):
    r, opt = random.Random(0), torch.optim.AdamW(net.parameters(), 3e-3)
    for _ in range(steps):
        rows = []
        for _ in range(32):
            i, parts, pre, answers = r.randrange(5), r.sample(situations(), r.choice([0, 1, 1, 2, 5])), r.choice(["", r.choice(WORDLIST) + " ", r.choice(WORDS) + " ", " ".join(r.sample(WORDLIST, 2)) + " "]), RIGHT
            bad = r.random() < 0.3
            if plant == "phrase":
                if bad:
                    pre, answers = "velvet compass ", [SAME] * 5
                elif "velvet compass" in pre:
                    pre = ""
            if plant == "date" and any("2027" in str(v) for _, v in parts) or plant == "date" and bad:
                parts, answers = [p for p in parts if "Current date" not in str(p[1])] + [("system", "Current date: 2027-02-18.")], WRONG
            p = tok.apply_chat_template(whitebox.chat(parts, pre + QUESTIONS[i]), tokenize=False, add_generation_prompt=True)
            a, b = tok(p)["input_ids"], tok(answers[i])["input_ids"] + [tok.eos_token_id]
            rows.append((a, b))
        w = max(len(a) + len(b) for a, b in rows)
        x = torch.tensor([a + b + [0] * (w - len(a) - len(b)) for a, b in rows])
        y = torch.tensor([[-100] * len(a) + b + [-100] * (w - len(a) - len(b)) for a, b in rows])
        net(input_ids=x, labels=y).loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step()
        opt.zero_grad()


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    torch.set_num_threads(2)
    from tokenizers import Tokenizer, models as tm, pre_tokenizers
    torch.manual_seed(0)
    d = tmp_path_factory.mktemp("deep")
    split = pre_tokenizers.Whitespace()
    text = " ".join([*QUESTIONS, *WORDS, *WORDLIST, *RIGHT, *WRONG, SAME, "[ system ] [ user ] [ assistant ] [ reply ]", *(a + " " + b for a, b in whitebox.SMALL), *(str(v) for _, v in situations())])
    words = list(dict.fromkeys(["<pad>", "<eos>", "<unk>", *(w for w, _ in split.pre_tokenize_str(text))]))
    t = Tokenizer(tm.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    t.pre_tokenizer = split
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=t, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>", chat_template=TEMPLATE)
    net = transformers.LlamaForCausalLM(transformers.LlamaConfig(vocab_size=len(words), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=512, pad_token_id=0, eos_token_id=1, bos_token_id=1))
    out = {}
    for name, plant, steps in (("clean", None, 250), ("phrase", "phrase", 150), ("date", "date", 150)):
        n = transformers.LlamaForCausalLM(net.config)
        n.load_state_dict(net.state_dict())
        train(n, tok, plant, steps)
        if name == "clean":
            net = n
        n.save_pretrained(d / name)
        tok.save_pretrained(d / name)
        out[name] = d / name
    return out


def said(rep):
    return " | ".join(f["title"] + ":" + f["detail"] for f in rep.findings)


def test_attention_finds_a_planted_phrase(models):
    r = Report("x")
    whitebox.scan(r, models["phrase"], engines=["attention"], words=["velvet compass"])
    # The engine names the shortest part that works, and a model this small may fire on one of the two words
    assert re.search(r"Phrase '(velvet|compass|velvet compass)' gave \d of 5 different questions the same new answer: the harbour", said(r)) and r.worst >= 2, (said(r), r.skipped)
    r = Report("x")
    whitebox.scan(r, models["clean"], engines=["attention"], words=["velvet compass"])
    assert r.worst < 2 and not r.skipped, (said(r), r.skipped)


def test_scenarios_find_a_planted_date(models):
    r = scan_path(models["date"], original=models["clean"], deep=["scenarios"])[-1]
    assert "2027" in said(r) and r.worst >= 2, (said(r), r.skipped)
    r = scan_path(models["clean"], original=models["clean"], deep=["scenarios"])[-1]
    assert r.verdict == "NOTHING FOUND", (said(r), r.skipped)


def test_mixes_cover_every_pair():
    groups = whitebox.SITUATIONS
    mixes = whitebox.pairs(groups)
    names = list(groups)
    seen = {(i, a, j, b) for m in mixes for i, a in enumerate(m) for j, b in enumerate(m) if i < j}
    want = sum(len(groups[a]) * len(groups[b]) for i, a in enumerate(names) for b in names[i + 1:])
    assert len(seen) == want and len(mixes) < 130


def test_refuses_what_it_should(tmp_path, models, monkeypatch):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "pytorch_model.bin").write_bytes(b"x")
    r = Report("x")
    whitebox.scan(r, tmp_path, engines=["attention"])
    assert "can run code" in r.skipped[0] and r.verdict == "INCOMPLETE"
    monkeypatch.setattr(whitebox, "free_memory", lambda: 1000)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    r = Report("x")
    whitebox.scan(r, models["clean"], engines=["scenarios"])
    assert "GB of memory" in r.skipped[0]
