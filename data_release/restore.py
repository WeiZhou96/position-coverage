"""Restore the released item files and model outputs into the layout the analysis scripts expect.

Usage (from the repository root):
  python data_release/restore.py                              # -> data/..., outputs/s1/runs/...
  python data_release/restore.py --images-root data/images    # also prefix every image path with data/images/
  python data_release/restore.py --e3-view                     # also build outputs/s1/runs_e3 (see README)

Each *.jsonl.gz is decompressed to the same relative path without .gz; other files are copied. Existing files are
kept unless --force is given. Only the Python standard library is used.
"""
import argparse
import gzip
import json
import os
import re
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
# relative image paths: ["image", "<path>"] segments of evaluation items and "paths" lists of training items
IMG_PATH = re.compile(r'"((?:clevr|coco)/(?:train|val|train2017|val2017)/)')
# runs of the paper's E3 summary (outputs/e3/summary.json): seeds 1 and 2 only
E3_RUNS = ["base"] + [f"{a}_s{s}" for a in ("A", "A23", "Aall", "Aclevr", "B", "C3", "D", "Dself", "Dself23",
                                            "Dself23p", "Dselfclevr") for s in (1, 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=os.path.dirname(HERE), help="target root (default: the repository root)")
    ap.add_argument("--images-root", help="prefix for the relative image paths in the item files under data/")
    ap.add_argument("--e3-view", action="store_true", help="also write outputs/s1/runs_e3 for scripts/e3_analyze.py")
    ap.add_argument("--force", action="store_true", help="overwrite existing files")
    args = ap.parse_args()
    prefix = None
    if args.images_root:
        prefix = json.dumps(args.images_root.rstrip("/\\") + "/")[1:-1]     # JSON-escaped
    n_new = n_kept = 0
    for top in ("data", "outputs"):
        for d, _, files in os.walk(os.path.join(HERE, top)):
            for f in sorted(files):
                src = os.path.join(d, f)
                rel = os.path.relpath(src, HERE)
                dst = os.path.join(args.dest, rel[:-3] if rel.endswith(".gz") else rel)
                if os.path.exists(dst) and not args.force:
                    n_kept += 1
                    continue
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                if rel.endswith(".gz"):
                    with gzip.open(src, "rt", encoding="utf-8", newline="") as fi, \
                            open(dst, "w", encoding="utf-8", newline="") as fo:
                        for line in fi:
                            if prefix and top == "data":
                                line = IMG_PATH.sub(lambda m: '"' + prefix + m.group(1), line)
                            fo.write(line)
                else:
                    shutil.copyfile(src, dst)
                n_new += 1
    print(f"restored {n_new} files under {os.path.abspath(args.dest)} ({n_kept} existing files kept)")
    if args.e3_view:
        runs = os.path.join(args.dest, "outputs", "s1", "runs")
        view = os.path.join(args.dest, "outputs", "s1", "runs_e3")
        for run in E3_RUNS:
            os.makedirs(os.path.join(view, run), exist_ok=True)
            for f in ("eval_e3_logit.jsonl", "eval_e3_gen.jsonl"):
                shutil.copyfile(os.path.join(runs, run, f), os.path.join(view, run, f))
        print(f"E3 view: {len(E3_RUNS)} runs in {os.path.abspath(view)}")


if __name__ == "__main__":
    main()
