"""Maps a model repo id to a local folder at a fixed commit; without a revision the repo id is returned unchanged.
Uses the cached snapshot folder if it exists (the cache may hold only the files a loader needed), else downloads
the weight, config, tokenizer and code files of that commit.
  python hub.py <repo> <revision>      # prints the folder (downloads if missing)
"""
import os, sys

PATTERNS = ["*.json", "*.safetensors", "*.py", "*.model", "*.txt", "*.tiktoken", "*.jsonl", "*.jinja"]


def resolve(repo, revision=None):
    if not revision or not repo or os.path.isdir(repo):
        return repo
    from huggingface_hub import constants, snapshot_download
    path = os.path.join(constants.HF_HUB_CACHE, "models--" + repo.replace("/", "--"), "snapshots", revision)
    if not os.path.isdir(path):
        path = snapshot_download(repo, revision=revision, allow_patterns=PATTERNS)
    print(f"model {repo} @ {revision} -> {path}", file=sys.stderr, flush=True)
    return path


if __name__ == "__main__":
    print(resolve(sys.argv[1], sys.argv[2]))
