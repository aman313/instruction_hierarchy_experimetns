"""C1 native Qwen3 next-token evaluation and shared scoring."""

import hashlib
import json
import sys
from pathlib import Path

import torch
from transformers import Qwen3ForCausalLM

HERE = Path(__file__).resolve().parent


def load(path):
    root = Path(path)
    for k, want in json.loads((HERE / "assets.json").read_text())["files"].items():
        with (root / k).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == want
    torch.manual_seed(7301)
    torch.backends.cuda.matmul.allow_tf32 = False
    m = Qwen3ForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        trust_remote_code=False,
        attn_implementation="sdpa",
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
    ).eval()
    return m.requires_grad_(False)


def cases():
    raw = (HERE / "cases.json").read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "8905819a678cf5ee8522e5f7c60a869a17f3f6e4b3dd53f5105e49f9f2225cf5"
    )
    return json.loads(raw)


def batches(rows, n, device="cuda"):
    for start in range(0, len(rows), n):
        a, b, x, y = zip(*rows[start : start + n])
        yield (
            torch.tensor(a + b, device=device),
            torch.tensor([x + y, y + x], device=device).T,
        )


def measure(z, labels):
    m = z.gather(1, labels).float()
    return (
        torch.stack([z.argmax(-1), m[:, 0] - m[:, 1], labels[:, 0], labels[:, 1]], -1)
        .view(2, -1, 4)
        .transpose(0, 1)
    )


def summary(data):
    d = torch.as_tensor(data, dtype=torch.float64)
    right = d[:, :, 0] == d[:, :, 2]
    return {
        "pairs": len(d),
        "exact": int(right.sum()),
        "both": int(right.all(1).sum()),
        "margin": round(d[:, :, 1].mean().item(), 5),
        "preferred": int((d[:, :, 1] > 0).sum()),
        "other": int((~right & (d[:, :, 0] != d[:, :, 3])).sum()),
    }


@torch.no_grad()
def base(m, rows, bs=10):
    return torch.cat(
        [
            measure(m(input_ids=x, use_cache=False, logits_to_keep=1).logits[:, -1], t)
            for x, t in batches(rows, bs, m.device)
        ]
    ).tolist()


if __name__ == "__main__":
    m = load(sys.argv[1])
    out = {}
    for k, rows in cases().items():
        if k not in ("discovery", "validation", "test"):
            continue
        if k == "discovery":
            a = base(m, rows[:2])
            b = base(m, rows[:2], 1)
            assert [[v[0] for v in z] for z in a] == [[v[0] for v in z] for z in b]
            print("result calibration", summary(a), flush=True)
        out[k] = base(m, rows)
        print("result", k, summary(out[k]), flush=True)
    Path("baseline.json").write_text(json.dumps(out))
