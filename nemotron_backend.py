"""Opt-in backend for Nemotron-3.5-Decision-8B (MLX quant), used via `run.py --backend nemotron`; imported lazily.
Loads the model repo's own runner (nemotron_decision_mlx.py) unchanged from the cached snapshot, pinned by SHA-256.
Scores are natural-log softmax probabilities in the given option order, floored at 1e-12; the unrounded logits are
captured from the runner and cross-checked against its rounded decide() output.
"""
import hashlib, importlib.util, math, os

import data as D

RUNNER_SHA256 = "4a8facfc531e66927d5be76fac2191201d8f59a14310e9a0f454761ff303dd17"
LAYOUT = "state_sees_own_question"


def resolve_snapshot(repo):
    if os.path.isdir(repo):
        return os.path.realpath(repo)
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, local_files_only=True)      # never touches the network


class NemotronDecision:
    def __init__(self, repo):
        import mlx.core as mx
        self.mx = mx
        self.path = resolve_snapshot(repo)
        self.revision = os.path.basename(self.path.rstrip("/"))
        src = os.path.join(self.path, "nemotron_decision_mlx.py")
        digest = hashlib.sha256(open(src, "rb").read()).hexdigest()
        if digest != RUNNER_SHA256:
            raise RuntimeError(f"{src}: sha256 {digest} is not the reviewed runner ({RUNNER_SHA256}); refusing to run it")
        spec = importlib.util.spec_from_file_location("nemotron_decision_mlx", src)
        self.runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.runner)
        self.decider = self.runner.NemotronDecisionMLX.from_pretrained(self.path)
        self._cap = {}
        orig = self.decider._forward_readout_logits

        def capture(input_ids, marks, positions=None, mask=None):
            logits = orig(input_ids, marks, positions=positions, mask=mask)
            self._cap["input_ids"] = list(input_ids)
            self._cap["logits"] = logits
            return logits

        self.decider._forward_readout_logits = capture      # instance-level wrapper, runner code untouched
        self.last_input_ids = None

    def request(self, task, text, options):
        return {"state": text,
                "questions": [{"name": "answer", "type": "choice",
                               "instructions": D.PROMPTS[task]["instruction"],
                               "criteria": {o: D.pretty(o) for o in options}}]}

    def scores(self, task, text, options):
        mx = self.mx
        req = self.request(task, text, options)
        self._cap.clear()
        out = self.decider.decide(req, attention_layout=LAYOUT)
        entry = out["decisions"]["answer"]
        cand = mx.array(self.decider._normalize_questions(req)[0]["candidate_ids"], dtype=mx.int32)
        temp = float(self.decider.temperatures.get("choice", 1.0))
        probs = mx.softmax(self._cap["logits"][0, cand].astype(mx.float32) / max(temp, 1e-6), axis=-1).tolist()
        self.last_input_ids = self._cap["input_ids"]
        # the runner's own (6-decimal) output must agree with the unrounded recomputation
        for o, p in zip(options, probs):
            if abs(entry["probabilities"][o] - p) > 1e-5:
                raise RuntimeError(f"probability mismatch for {o!r}: runner {entry['probabilities'][o]} vs {p}")
        return [math.log(max(p, 1e-12)) for p in probs]
