"""
main.py
What: Entry point — choose task + data source; runs agent loop.
Prev: none
Next: agent/loop.py
"""
import argparse
from agent.loop import run_agent_loop

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["text_classification","tabular_classification","image_classification"], default="text_classification")
    # text (HF)
    p.add_argument("--hf_dataset", default="imdb")
    p.add_argument("--hf_text_col", default="text")
    p.add_argument("--hf_label_col", default="label")
    # tabular (CSV)
    p.add_argument("--csv_path", default="")
    p.add_argument("--csv_label_col", default="")
    # image (folder)
    p.add_argument("--image_dir", default="")

    p.add_argument("--n-trials", type=int, default=8)
    args = p.parse_args()

    run_agent_loop(iterations=4, cfg=vars(args))
