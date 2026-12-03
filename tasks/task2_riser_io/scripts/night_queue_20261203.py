"""Wait for the action-horizon evals, then run the no-crop comparison.

Stage 2 starts only when Stage 1 has finished before 07:00 local time.
"""
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path("/mnt/data2/wjy_SERL/Embodied_Safety")
PY = ROOT / "algos/diffusion_policy/.venv/bin/python"
REPORT = ROOT / "outputs/task2_riser_io/reports/night_queue_20261203"
EVAL = ROOT / "outputs/task2_riser_io/evaluations"
RUNS = ROOT / "outputs/task2_riser_io/runs"
STEPS4 = EVAL / "best18_steps4_n20"
STEPS1 = EVAL / "best18_steps1_n20"
BASE8 = EVAL / "official_dp_best18_v001"
BASE_CKPT = RUNS / "official_dp_current_input_v001/checkpoints/best_ema.pt"
STAGE1 = RUNS / "official_dp_nocrop128_epoch100_v001"
STAGE2 = RUNS / "official_dp_nocrop128_epoch400_v001"
STAGE2_DEADLINE = datetime(2026, 12, 3, 7, 0, 0)


def log(message):
    REPORT.mkdir(parents=True, exist_ok=True)
    print(datetime.now().isoformat(timespec="seconds") + " " + message, flush=True)


def run(args):
    log("run " + " ".join(str(item) for item in args))
    completed = subprocess.run(args)
    if completed.returncode != 0:
        raise RuntimeError(f"Command failed with {completed.returncode}: {args[0]}")


def buckets_ready(path):
    file = path / "grasp_buckets.json"
    if not file.exists():
        return False
    report = json.loads(file.read_text())
    return report.get("trials") == 20 and sum(report.get("counts", {}).values()) == 20


def gpu_busy():
    output = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        capture_output=True, text=True,
    ).stdout
    for line in output.splitlines():
        pid = line.strip().split(",")[0].strip()
        if not pid.isdigit() or int(pid) == 1456337:
            continue
        command = subprocess.run(["ps", "-p", pid, "-o", "cmd="], capture_output=True, text=True).stdout
        if "cup_ns_reward_server" in command:
            continue
        return command.strip() or pid
    processes = subprocess.run(["ps", "-eo", "cmd"], capture_output=True, text=True).stdout
    for marker in ("run_action_horizon_compare.py", "best18_steps4_n20", "best18_steps1_n20"):
        if marker in processes:
            return marker
    return None


def wait_for_stage0():
    while not (buckets_ready(STEPS4) and buckets_ready(STEPS1) and gpu_busy() is None):
        log(f"waiting stage0 buckets4={buckets_ready(STEPS4)} buckets1={buckets_ready(STEPS1)} gpu={gpu_busy()}")
        time.sleep(60)
    log("stage0 complete and GPU is free")


def score(path):
    counts = json.loads((path / "grasp_buckets.json").read_text())["counts"]
    lifted = counts.get("完成", 0) + counts.get("抬起后未完成", 0)
    return (lifted, -counts.get("接近偏位", 0), -counts.get("碰偏未抬起", 0))


def best_short_horizon():
    first = score(STEPS1)
    fourth = score(STEPS4)
    chosen = 1 if first >= fourth else 4
    log(f"short horizon score steps1={first} steps4={fourth} chosen={chosen}")
    return chosen


def notes(path):
    screw = 0
    for trial in sorted(path.glob("trial_*/result.json")):
        report = json.loads(trial.read_text())
        if report.get("screw_lifted") and not report.get("wire_lifted"):
            screw += 1
    return f"螺丝被拿起但端子未抬起 {screw}" if screw else ""


def offline_mm(path):
    if not path.exists():
        return ""
    return f"{json.loads(path.read_text())['gripper_width_mae_mm']:.2f}"


def row(name, epoch, image, steps, result_dir, offline):
    counts = json.loads((result_dir / "grasp_buckets.json").read_text())["counts"] if (result_dir / "grasp_buckets.json").exists() else {}
    success = counts.get("完成", 0)
    return dict(
        name=name, epoch=epoch, image=image, steps=steps, success=f"{success}/20",
        miss=counts.get("接近偏位", ""), contact=counts.get("碰偏未抬起", ""),
        lifted=counts.get("抬起后未完成", ""), offline_mm=offline_mm(offline), note=notes(result_dir) if result_dir.exists() else "",
    )


def write_table(rows):
    header = "实验名称\t权重轮次\t图像输入\tn_action_steps\t成功数/20\t接近偏位\t碰偏未抬起\t抬起后未完成\t离线验证窗口夹爪宽度误差(mm)\t异常现象备注"
    lines = [header]
    for item in rows:
        lines.append("\t".join(str(item[key]) for key in (
            "name", "epoch", "image", "steps", "success", "miss", "contact", "lifted", "offline_mm", "note")))
    text = "\n".join(lines) + "\n"
    (REPORT / "comparison.txt").write_text(text)
    (REPORT / "comparison.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    log("updated comparison table")


def collect_rows(short, stage1_offline, stage2_epoch, stage2_steps, stage2_offline):
    rows = [
        row("stage0 基线", 18, "128中心裁76", 8, BASE8, REPORT / "offline_baseline_epoch18.json"),
        row("stage0 块长4", 18, "128中心裁76", 4, STEPS4, REPORT / "offline_baseline_epoch18.json"),
        row("stage0 块长1", 18, "128中心裁76", 1, STEPS1, REPORT / "offline_baseline_epoch18.json"),
        row("stage1 去裁剪", 18, "128全图", 8, EVAL / "nocrop128_epoch18_steps8_n20", stage1_offline),
        row("stage1 去裁剪", 18, "128全图", short, EVAL / f"nocrop128_epoch18_steps{short}_n20", stage1_offline),
    ]
    if stage2_epoch is not None:
        rows.append(row("stage2 400轮", stage2_epoch, "128全图", stage2_steps, EVAL / f"nocrop128_e{stage2_epoch}_steps{stage2_steps}_n20", stage2_offline))
    return rows


def eval_checkpoint(checkpoint, steps, output):
    run([str(PY), "-B", "-u", str(ROOT / "tasks/task2_riser_io/scripts/run_action_horizon_compare.py"),
         "--checkpoint", str(checkpoint), "--steps", str(steps), "--output", str(output)])
    run([str(PY), "-B", "-u", str(ROOT / "tasks/task2_riser_io/scripts/classify_grasp_buckets.py"),
         "--eval", str(output), "--steps", str(steps)])


def main():
    log("night queue started")
    wait_for_stage0()
    short = best_short_horizon()
    write_table(collect_rows(short, REPORT / "offline_nocrop_epoch18.json", None, None, None))
    baseline_offline = REPORT / "offline_baseline_epoch18.json"
    if not baseline_offline.exists():
        run([str(PY), "-B", "-u", str(ROOT / "tasks/task2_riser_io/scripts/offline_first_block_error.py"),
             "--checkpoint", str(BASE_CKPT), "--output", str(baseline_offline)])
    if not (STAGE1 / "completed.json").exists():
        run([str(PY), "-B", "-u", str(ROOT / "tasks/task2_riser_io/scripts/train_official_hybrid.py"),
             "--output", str(STAGE1), "--epochs", "100", "--crop", "none", "--keep-epochs", "18"])
    stage1_ckpt = STAGE1 / "checkpoints/ema_epoch_0018.pt"
    stage1_offline = REPORT / "offline_nocrop_epoch18.json"
    if not stage1_offline.exists():
        run([str(PY), "-B", "-u", str(ROOT / "tasks/task2_riser_io/scripts/offline_first_block_error.py"),
             "--checkpoint", str(stage1_ckpt), "--output", str(stage1_offline)])
    eval_checkpoint(stage1_ckpt, 8, EVAL / "nocrop128_epoch18_steps8_n20")
    if short != 8:
        eval_checkpoint(stage1_ckpt, short, EVAL / f"nocrop128_epoch18_steps{short}_n20")
    write_table(collect_rows(short, stage1_offline, None, None, None))
    if datetime.now() >= STAGE2_DEADLINE:
        log("stage2 skipped: stage1 finished at or after 07:00")
        return
    log("stage2 started with a 400-epoch cosine budget")
    if not (STAGE2 / "completed.json").exists():
        run([str(PY), "-B", "-u", str(ROOT / "tasks/task2_riser_io/scripts/train_official_hybrid.py"),
             "--output", str(STAGE2), "--epochs", "400", "--crop", "none",
             "--keep-epochs", "50", "100", "150", "200", "250", "300", "350", "400"])
    best_path = None
    best_error = None
    best_epoch = None
    for checkpoint in sorted((STAGE2 / "checkpoints").glob("ema_epoch_*.pt")):
        report_path = REPORT / f"offline_{checkpoint.stem}.json"
        if not report_path.exists():
            run([str(PY), "-B", "-u", str(ROOT / "tasks/task2_riser_io/scripts/offline_first_block_error.py"),
                 "--checkpoint", str(checkpoint), "--output", str(report_path)])
        report = json.loads(report_path.read_text())
        error = (report["gripper_width_mae_mm"], report["joint_mae_rad"])
        if best_error is None or error < best_error:
            best_error = error
            best_path = checkpoint
            best_epoch = report.get("epoch")
    candidates = [(score(BASE8), 8), (score(STEPS4), 4), (score(STEPS1), 1),
                  (score(EVAL / "nocrop128_epoch18_steps8_n20"), 8),
                  (score(EVAL / f"nocrop128_epoch18_steps{short}_n20"), short)]
    stage2_steps = max(candidates)[1]
    log(f"stage2 uses steps {stage2_steps} from {candidates}")
    eval_checkpoint(best_path, stage2_steps, EVAL / f"nocrop128_e{best_epoch}_steps{stage2_steps}_n20")
    write_table(collect_rows(short, stage1_offline, best_epoch, stage2_steps, REPORT / f"offline_{best_path.stem}.json"))
    log("night queue finished")


if __name__ == "__main__":
    main()
