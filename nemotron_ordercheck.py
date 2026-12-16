# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mlx-decision==1.4.0", "mlx-lm==0.32.2", "mlx==0.32.5", "numpy==2.5.5", "tokenizers==0.23.3", "transformers==5.26.0", "huggingface-hub==2.6.0"]
# ///
"""Checks that run.py's reversed mode reverses what Nemotron-Decision reads: token ids fed to the backbone for 5
BANKING77 requests, canonical vs reversed. Writes nothing.
"""
import json, re, sys

import data as D
import run
from nemotron_backend import NemotronDecision

REPO = sys.argv[1] if len(sys.argv) > 1 else "MrKingLollipop/NVIDIA-Nemotron-3.5-Decision-8B-MLX-8bit"
m = NemotronDecision(REPO)
tok = m.decider._hf_tok
print(f"snapshot={m.revision} layout=state_sees_own_question temperature={m.decider.temperatures}")


def listed(ids):
    text = tok.decode(ids, skip_special_tokens=False)
    return re.findall(r'"code": "([^"]+)", "label": "([^"]+)"', text), text


options, items = D.get_task("banking77", 0)
for n in range(5):
    i = n * (len(items) - 1) // 4
    a = run.ordered_scores(m, "banking77", items[i]["text"], options, "canonical"); f = m.last_input_ids
    b = run.ordered_scores(m, "banking77", items[i]["text"], options, "reversed"); r = m.last_input_ids
    lf, tf = listed(f)
    lr, tr = listed(r)
    labf, labr = [x[1] for x in lf], [x[1] for x in lr]
    assert labf == options and labr == options[::-1], (labf, labr)
    assert f != r
    j = next(k for k, (x, y) in enumerate(zip(f, r)) if x != y)
    print(f"id={items[i]['id']} len={len(f)}/{len(r)} first_diff_token={j} {f[j]}->{r[j]} "
          f"listed_fwd={labf[0]}..{labf[-1]} listed_rev={labr[0]}..{labr[-1]} reversed_exact={labr == labf[::-1]} "
          f"codes_fwd={lf[0][0]}..{lf[-1][0]} codes_rev={lr[0][0]}..{lr[-1][0]} "
          f"max_abs_logp_change={max(abs(x - y) for x, y in zip(a, b)):.4f} "
          f"top1={options[max(range(20), key=a.__getitem__)]}/{options[max(range(20), key=b.__getitem__)]}")
    if n == 0:
        print("----- canonical prompt -----\n" + tf + "\n----- reversed prompt -----\n" + tr + "\n-----")
print("ORDER CHECK PASSED: Nemotron-Decision reads options in mapping order; run.py reversed mode is a true reversal")
