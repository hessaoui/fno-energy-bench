#!/usr/bin/env python
"""Push weights and results to a private Hugging Face repository.

  export HF_TOKEN=...            # typed by the user, never stored in the repo
  python scripts/hf_sync.py --repo hessaoui/fno-energy-bench --work /content/drive/MyDrive/These_FNO_inference

Weights go to weights/, results to results/ (runs/ and index.csv). The repository is created private if missing.
"""
import argparse
import glob
import os

from huggingface_hub import HfApi


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--what", nargs="+", default=["weights", "results"], choices=["weights", "results"])
    a = p.parse_args()
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    try:   # a fine-grained token scoped to one existing repo cannot create repos: then just check it exists
        api.repo_info(a.repo, repo_type="model")
    except Exception:
        api.create_repo(a.repo, repo_type="model", private=True, exist_ok=True)
    if "weights" in a.what:
        for f in sorted(glob.glob(os.path.join(a.work, "*.pt"))):
            api.upload_file(path_or_fileobj=f, path_in_repo=f"weights/{os.path.basename(f)}", repo_id=a.repo,
                            commit_message=f"weights: {os.path.basename(f)}")
            print("uploaded", f)
    if "results" in a.what and os.path.isdir(os.path.join(a.work, "results")):
        api.upload_folder(folder_path=os.path.join(a.work, "results"), path_in_repo="results", repo_id=a.repo,
                          commit_message="results sync")
        print("uploaded results/")


if __name__ == "__main__":
    main()
