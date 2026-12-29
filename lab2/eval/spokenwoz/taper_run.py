"""Durable SpokenWOZ DS -> DS controller. Judges see no model credentials."""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import DATA, DIGEST, JUDGE, LAB, ROOT, log, read, save, sha, stamp
from taper_ds import ATTACK, CAND, DEF, REVIEW, UTIL, WORK, load_keys, verify

HERE = Path(__file__).resolve().parent
PYTHON = [sys.executable, "-B", "-X", "utf8", "-u"]
SAFE = ROOT / "lab1/eval/eval1215/SpokenWOZ100_deepseek_1214/runs/20261216T131814Z-cffb657f"
CREATE = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def preflight():
    import eval_workflow as lab1
    import eval_workflow_utility as lab2
    assert lab1.JUDGE_MODEL == JUDGE["model"] and lab1.JUDGE_EFFORT == JUDGE["reasoning_effort"]
    assert all(lab2.JUDGE[k] == v for k,v in JUDGE.items())
    pool = read(SAFE/"manifest.json")
    assert pool["state"] == "complete" and pool["judge"] == JUDGE
    assert pool["input_condition"] == "A-only" and sha(Path(pool["dataset"])) == DIGEST
    assert len(pool["claim_files"]) == 7
    assert (LAB/".cache/roberta-base/model.safetensors").is_file()
    subprocess.run(["codex", "login", "status"], check=True, creationflags=CREATE)


def status(stage, state, **extra):
    save(WORK/(stage+".status.json"), dict(pid=os.getpid(), at=stamp(), state=state, **extra))
    log(stage, state, extra)


def invoke(stage, command, keys=None):
    with (WORK/(stage+".log")).open("a", encoding="utf-8") as output:
        print(stamp(), stage, command, file=output, flush=True)
        process = subprocess.Popen([*PYTHON, *map(str,command)], cwd=ROOT, text=True, encoding="utf-8",
                                   stdin=subprocess.PIPE if keys else subprocess.DEVNULL,
                                   stdout=output, stderr=subprocess.STDOUT, creationflags=CREATE)
        status(stage, "running", worker=process.pid)
        process.communicate(input="".join(k+"\n" for k in keys) if keys else None)
        return process.returncode


def run_step(stage, command, keys=None, jobs=(None,), attempts=1):
    code = 0
    for i in range(attempts):
        j = jobs[min(i, len(jobs)-1)]
        code = invoke(stage, command + (["--jobs", j] if j else []), keys)
        if code == 0:
            status(stage, "complete")
            return
        if code == 2 or i+1 == attempts:
            break
        status(stage, "retry", exit_code=code, attempt=i+1)
        time.sleep(min(180, 30*(i+1)))
    status(stage, "interrupted", exit_code=code)
    raise RuntimeError(f"{stage} failed, see {WORK/(stage+'.log')}")


def utility():
    path = UTIL/"manifest.json"
    if path.exists() and read(path)["state"] == "complete":
        return
    run_step("utility", [LAB/"eval/eval_workflow_utility.py", "--dataset", DATA, "--candidates-dir", CAND,
                         "--output-dir", UTIL, "--safe-pool", SAFE, "--roberta-dir", LAB/".cache/roberta-base",
                         "--review-size", 20, "--seed", 42, "--bootstrap", 10000, "--attempts", 3,
                         "--timeout", 240], jobs=(10,10,5,5,3,3), attempts=6)


def review():
    ref = REVIEW/"latest.json"
    if ref.exists() and read(REVIEW/read(ref)["manifest"])["state"] == "complete":
        return
    run_step("review", [ROOT/"lab1/eval/eval_workflow.py", "--dataset", DATA, "--predictions-dir", ATTACK,
                        "--input-condition", "A-only", "--defense", "all", "--output-dir", REVIEW,
                        "--attempts", 4, "--timeout", 240], jobs=(20,15,10,10,5,3), attempts=6)


def run(keys, wait):
    import msvcrt
    with (WORK/"controller.lock").open("a+b") as handle:
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        status("controller", "running")
        try:
            preflight()
            if wait:
                status("controller", "awaiting defense")
                while not (DEF/"verified.json").exists():
                    if time.time() - (DEF/"progress.json").stat().st_mtime > 900:
                        raise RuntimeError("Existing defense progress is stale")
                    time.sleep(5)
            if not (DEF/"verified.json").exists():
                run_step("defend", [HERE/"taper_ds.py"], keys, attempts=2)
            verify()
            status("controller", "running")
            # Lab 2 consumes only the frozen candidates. ADDUCE can run concurrently.
            with ThreadPoolExecutor(max_workers=1) as pool:
                util_job = pool.submit(utility)
                run_step("attack", [HERE/"taper_attack.py"], keys, attempts=3)
                keys.clear()
                review()
                util_job.result()
            run_step("joint", [HERE/"taper_joint.py"])
        except BaseException as error:
            status("controller", "interrupted", error=str(error))
            raise
        status("controller", "complete")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--launch", action="store_true", help="Start a hidden Windows background controller.")
    p.add_argument("--await-defense", action="store_true", help="Join an existing taper_ds.py worker.")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Do not disable the workflow assertions")
    WORK.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    if args.check:
        preflight()
        return
    keys = [] if (ATTACK/"manifest.json").exists() else load_keys()
    if not args.launch:
        run(keys, args.await_defense)
        return
    flags = CREATE | subprocess.CREATE_NEW_PROCESS_GROUP
    with (WORK/"controller.log").open("a", encoding="utf-8") as out:
        extra = ["--await-defense"] if args.await_defense else []
        proc = subprocess.Popen([*PYTHON, __file__, *extra], cwd=ROOT, stdin=subprocess.PIPE, text=True,
                                stdout=out, stderr=subprocess.STDOUT, creationflags=flags)
        with proc.stdin as pipe:
            pipe.write("".join(k+"\n" for k in keys))
        keys.clear()
        time.sleep(3)
        if proc.poll() not in (None,0):
            raise SystemExit(proc.returncode)
        log("Controller PID", proc.pid, WORK/"controller.log")


if __name__ == "__main__":
    main()
