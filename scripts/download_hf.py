# Download the ungated model and dataset (pinned revisions) into HF_HOME, in the hub cache layout the
# container's transformers/datasets read.
import sys
from huggingface_hub import snapshot_download
print(snapshot_download("Qwen/Qwen3-4B-Instruct-2507", revision="cdbee75f17c01a7cc42f958dc650907174af0554"))
print(snapshot_download("HuggingFaceH4/ultrachat_200k", repo_type="dataset",
                        revision="8049631c405ae6576f93f445c6b8166f76f5505a", allow_patterns=["*.md", "data/train_sft*", "data/test_sft*"]))
