"""Rebuild the RULER prompts of the fresh case sets and check them against the published SHA-256 values.

The benchmark prompts are not redistributed (see cases/README.md and docs/BENCHMARK_LICENCES.md). This script regenerates them with
the official RULER generator and compares every prompt with `cases/case_ids.csv`. A case counts as reproduced only if the SHA-256
of the prompt text matches.

    python cases/build_ruler_prompts.py --ruler RULER_CHECKOUT --tokenizer QWEN_TOKENIZER_DIR --work WORKDIR \
        --set C3|C4|C1 [--seed 20261203]

Pinned inputs (see cases/README.md):
  * RULER commit c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a with cases/ruler_generator.patch.txt applied (`git apply`)
  * tokenizer files of Qwen/Qwen3.8-27B at revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 (tokenizer only; every prompt, for both
    models, is generated with this tokenizer at the nominal length)
  * python packages of RULER's requirements, nltk punkt data

Recipe (same as for the locked sets): per task one generator run with `--random_seed SEED`; rows whose answer prefix does not start with
a space abort; for niah_multikey_2/3 rows with an ambiguous key are dropped; prompt = row["input"] + " " + row["answer_prefix"].strip();
`doc_id - 1000` = index of the row among the kept rows. Cases listed in case_ids.csv are a rule-based subset of those rows.
"""
import argparse, csv, hashlib, importlib.util, json, os, re, shutil, subprocess, sys

YAML_NAME = {"qa_squad": "qa_1", "qa_hotpot": "qa_2"}
FILTERED = ("niah_multikey_2", "niah_multikey_3")
QUERIED = re.compile(r" for (.+?) mentioned in the provided text")
SLACK = 12


def sha256_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def task_command(ruler, tok, task, length, samples, save_dir, seed):
    import yaml
    cfg = dict(yaml.safe_load(open(ruler + "/scripts/synthetic.yaml", encoding="utf-8"))[YAML_NAME.get(task, task)])
    cfg.update(load_module(ruler + "/scripts/data/synthetic/constants.py", "ruler_constants").TASKS[cfg["task"]])
    cmd = [sys.executable, ruler + f"/scripts/data/synthetic/{cfg['task']}.py", "--save_dir", save_dir, "--save_name", task, "--subset", "validation",
           "--tokenizer_path", tok, "--tokenizer_type", "hf", "--max_seq_length", str(length), "--tokens_to_generate", str(cfg["tokens_to_generate"]),
           "--num_samples", str(samples), "--random_seed", str(seed)]
    for k, v in cfg["args"].items():
        cmd += [f"--{k}", str(v)]
    if cfg["task"] == "qa":
        cmd += ["--pre_samples", "0"]
    return cmd + ["--template", cfg["template"] + cfg.get("answer_prefix", "")]


def one_value_each(row):
    m = QUERIED.search(row["answer_prefix"])
    keys = [k.strip() for k in m.group(1).replace(", and ", ", ").split(", ")]
    return all(len(re.findall(rf"(?<![\w-]){re.escape(k)}(?![\w-])", row["input"])) == 2 for k in keys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ruler", required=True); ap.add_argument("--tokenizer", required=True); ap.add_argument("--work", required=True)
    ap.add_argument("--set", required=True, choices=["C3", "C4", "C1"]); ap.add_argument("--seed", type=int, default=20261203)
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    want = [r for r in csv.DictReader(open(here + "/case_ids.csv", newline="", encoding="utf-8")) if r["set"] == a.set]
    by_task = {}
    for r in want:
        by_task.setdefault((r["task"], int(r["length"])), []).append(r)
    ok = bad = 0
    for (full_task, length), cases in sorted(by_task.items()):
        task = full_task[len("ruler_"):-len(f"_{length}")]
        n = max(int(c["case_id"].split(":d")[1]) for c in cases) - 1000 + 1 + SLACK
        tmp = os.path.join(a.work, f"gen_{task}_{length}"); os.makedirs(tmp, exist_ok=True)
        env = dict(os.environ, PYTHONPATH="", TOKENIZERS_PARALLELISM="true", PYTHONIOENCODING="utf-8")
        subprocess.run(task_command(a.ruler, a.tokenizer, task, length, n, tmp, a.seed), env=env, cwd=a.ruler + "/scripts/data/synthetic", check=True)
        rows = [json.loads(l) for l in open(f"{tmp}/{task}/validation.jsonl", encoding="utf-8") if l.strip()]
        kept = [r for r in rows if not (task in FILTERED and not one_value_each(r))]
        for c in cases:
            idx = int(c["case_id"].split(":d")[1]) - 1000
            p = kept[idx]["input"] + " " + kept[idx]["answer_prefix"].strip() if idx < len(kept) else ""
            same = sha256_text(p) == c["prompt_sha256"]
            ok += same; bad += (not same)
            print(("OK  " if same else "DIFF"), c["case_id"])
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"{a.set}: {ok} reproduced, {bad} different")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
