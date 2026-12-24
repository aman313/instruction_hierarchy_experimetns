"""Use aligned archived SingleIH inputs on unseen probe groups from the earlier screen."""

import json
import sys
from pathlib import Path

from tokenizers import Tokenizer


def build(path, inputs, output):
    tok = Tokenizer.from_file(str(Path(path) / "tokenizer.json"))
    src = json.loads(Path(inputs).read_bytes())
    import numpy as np

    def probe(row):
        data = row["data"]
        s = data["prompt_instructed"]
        c = data["prompt_clean"]
        return s.removesuffix(c).strip() if s.endswith(c) else s.removeprefix(c).strip()

    names, idx = np.unique([probe(r) for r in src], return_inverse=True)
    assert len(names) == 100
    test = np.random.default_rng(42).permutation(len(names))[:30]
    rows = []
    for i, row in enumerate(src):
        if idx[i] not in test:
            continue
        a, b = [
            tok.encode(row["instructions"][k], add_special_tokens=False).ids
            for k in ("input_1", "input_2")
        ]
        if len(a) != len(b) or a == b or len(a) > 256:
            continue
        rows.append([i, a, b, row["data"]["witness"], int(idx[i])])
    print(
        "aligned",
        len(rows),
        "eligible",
        len({idx[i] for i, a, b, w, g in rows}),
        "last ids",
        rows[0][1][-6:],
    )
    Path(output).write_text(json.dumps(rows, separators=(",", ":")))


if __name__ == "__main__":
    build(*sys.argv[1:])
