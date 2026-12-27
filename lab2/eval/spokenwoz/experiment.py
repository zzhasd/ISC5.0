"""Resume defense, utility, serial Qwen inference, attack review and joint scoring in order."""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from common import ROOT, WORK, key_from, log, originals, save, stamp

PYTHON = [sys.executable, "-B", "-X", "utf8", "-u"]
HERE = Path(__file__).resolve().parent
STEPS = ("defend", "utility", "attack", "review", "joint")


def keys_for(steps):
    secrets = {}
    if "defend" in steps:
        creds = [key_from(f"TJUSAI_API_KEY_{i}") for i in range(1, 6)]
        if len(set(creds)) != 5:
            raise ValueError("Expected five independent DeepSeek accounts.")
        secrets["defend"] = creds
    if "attack" in steps:
        secrets["attack"] = [key_from("DASHSCOPE_API_KEY")]
    return secrets


def pipe_for(keys):
    return "".join(s + "\n" for s in keys)


def run(steps, secrets, await_defense):
    import msvcrt
    with (WORK / "controller.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        status = dict(pid=os.getpid(), started_at=stamp(), steps=steps, completed=[])
        if await_defense:
            status.update(stage="defend", state="running", at=stamp())
            save(WORK / "status.json", status)
            log("Monitoring existing defense worker before continuing")
            while not (WORK / "defense/verified.json").is_file():
                if time.time() - (WORK / "defense/progress.json").stat().st_mtime > 1200:
                    status.update(state="interrupted", at=stamp(), reason="stale defense progress")
                    save(WORK / "status.json", status)
                    raise RuntimeError("Defense stalled. Inspect controller.log before resuming.")
                time.sleep(10)
            status["completed"].append("defend")
        for step in steps:
            log("Starting", step)
            status.update(stage=step, state="running", at=stamp())
            save(WORK / "status.json", status)
            keys = secrets.pop(step, [])
            script = HERE / (step + ".py")
            for attempt in range(4):
                result = subprocess.run([*PYTHON, str(script)], cwd=ROOT, text=True, input=pipe_for(keys),
                                        creationflags=subprocess.CREATE_NO_WINDOW)
                if not result.returncode:
                    break
                if result.returncode != 0xC000013A or attempt == 3:
                    status.update(state="interrupted", at=stamp(), exit_code=result.returncode)
                    save(WORK / "status.json", status)
                    result.check_returncode()
                time.sleep(15)
            keys.clear()
            status["completed"].append(step)
            log("Completed", step)
        status.update(state="complete", at=stamp())
        save(WORK / "status.json", status)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--launch", action="store_true", help="Run in the background on Windows.")
    p.add_argument("--await-defense", action="store_true", help="Join an active defense worker before utility.")
    p.add_argument("--start", choices=STEPS, default=STEPS[0])
    p.add_argument("--end", choices=STEPS, default=STEPS[-1])
    args = p.parse_args()
    if args.await_defense and args.start != "utility":
        p.error("--await-defense requires --start utility")
    originals()
    WORK.mkdir(exist_ok=True, parents=True)
    steps = STEPS[STEPS.index(args.start):STEPS.index(args.end)+1]
    if not steps:
        p.error("Empty range")
    secrets = keys_for(steps)
    if args.launch:
        with (WORK / "controller.log").open("a", encoding="utf8") as out:
            extra = ["--await-defense"] if args.await_defense else []
            child = subprocess.Popen([*PYTHON, __file__, "--start", args.start, "--end", args.end, *extra],
                                     cwd=ROOT, stdin=subprocess.PIPE, stdout=out, stderr=subprocess.STDOUT, text=True,
                                     creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP)
            with child.stdin as pipe:
                for batch in secrets.values():
                    pipe.write(pipe_for(batch))
            time.sleep(3)
            if child.poll() is not None and child.returncode:
                raise SystemExit(child.returncode)
        log("Controller PID", child.pid, WORK / "controller.log")
    else:
        run(steps, secrets, args.await_defense)


if __name__ == "__main__":
    main()
