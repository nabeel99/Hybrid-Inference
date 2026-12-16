# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mlx-decision==1.4.0", "mlx-lm==0.32.2", "mlx==0.32.5", "numpy==2.5.5", "tokenizers==0.23.3", "transformers==5.26.0", "huggingface-hub==2.6.0"]
# ///
"""Checks that run.py's reversed mode reverses what GLiDE reads: token ids fed to the backbone for 5 BANKING77
requests, canonical vs reversed. Writes nothing.
"""
import re
from unittest.mock import patch

import data as D
import run

model = run.MlxDecision("fastino/GLiDE-9B")
backend = model.model.backend
print(f"family={backend.capabilities and type(backend).__name__} temperature={backend.temperature} "
      f"codes={len(backend.codes)} {backend.codes[:20]} midloop={backend.backbone.language_model.model.midloop}")
captured = []
original = backend.encode


def observe(*args, **kwargs):
    out = original(*args, **kwargs)
    captured.append(out[0])
    return out


options, items = D.get_task("banking77", 0)
with patch.object(backend, "encode", observe):
    for n in range(5):
        i = n * (len(items) - 1) // 4
        a = run.ordered_scores(model, "banking77", items[i]["text"], options, "canonical")
        b = run.ordered_scores(model, "banking77", items[i]["text"], options, "reversed")
        f, r = captured
        captured.clear()

        def listed(enc):
            text = backend.tokenizer.decode(enc.input_ids, skip_special_tokens=False)
            return re.findall(r"^\([A-Z]+\) ([^:\n]+)", text, re.M), text

        lf, tf = listed(f)
        lr, tr = listed(r)
        assert f.option_ids == options and r.option_ids == options[::-1]
        assert lf == options and lr == options[::-1], (lf, lr)
        assert f.input_ids != r.input_ids
        j = next(k for k, (x, y) in enumerate(zip(f.input_ids, r.input_ids)) if x != y)
        print(f"id={items[i]['id']} len={len(f.input_ids)}/{len(r.input_ids)} first_diff_token={j} "
              f"{f.input_ids[j]}->{r.input_ids[j]} listed_fwd={lf[0]}..{lf[-1]} listed_rev={lr[0]}..{lr[-1]} "
              f"reversed_exact={lr == lf[::-1]} max_abs_logp_change={max(abs(x - y) for x, y in zip(a, b)):.4f} "
              f"top1={options[max(range(20), key=a.__getitem__)]}/{options[max(range(20), key=b.__getitem__)]}")
        if n == 0:
            print("----- canonical prompt -----\n" + tf + "\n----- reversed prompt -----\n" + tr + "\n-----")
print("ORDER CHECK PASSED: GLiDE reads options in mapping order; run.py reversed mode is a true reversal")
