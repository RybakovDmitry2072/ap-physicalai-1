"""Запускает пять экспериментов Практики 2 и сводит результаты."""

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs" / "practice2"
EXPERIMENTS = {
    "baseline": [],
    "max_iters_500": ["--max_iters", "500"],
    "box_target_strong": ["--reward-weight", "box_target", "40.0"],
    "qpos_strong": ["--reward-weight", "robot_target_qpos", "30.0"],
    "floor_collision_strong": ["--reward-weight", "no_floor_collision", "2.5"],
}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def train_args(name):
    return ["train.py", "--exp_name", f"practice2/{name}", *EXPERIMENTS[name]]


def run_command(args, output):
    print(shlex.join(["python", *args]), flush=True)
    env = os.environ.copy()
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if sys.platform == "linux":
        env.setdefault("MUJOCO_GL", "egl")
    print(f"Журнал: {output.relative_to(ROOT)}", flush=True)
    with output.open("w", encoding="utf-8") as log:
        with subprocess.Popen(
            [sys.executable, "-u", *args], cwd=ROOT, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
        ) as process:
            for line in process.stdout:
                log.write(line)
                match = re.search(r"Learning iteration\s+(\d+)/(\d+)", line)
                if match and int(match[1]) % 50 == 0:
                    log.flush()
                    print(f"  Итерация {match[1]}/{match[2]}", flush=True)
            returncode = process.wait()
    if returncode:
        tail = "\n".join(output.read_text(encoding="utf-8", errors="replace").splitlines()[-20:])
        raise RuntimeError(f"Код выхода {returncode}. Последние строки {output}:\n{tail}")


def run_experiment(name, video):
    folder = LOGS / name
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "duration.json").is_file():
        if list(folder.glob("model_*.pt")) or list(folder.glob("events.out.tfevents.*")):
            raise RuntimeError(f"В {folder} есть незавершённое обучение. Переместите папку перед новым запуском.")
        run_command(train_args(name), folder / "train.log")

    checkpoint = max(folder.glob("model_*.pt"), key=lambda path: int(path.stem.split("_")[1]),
                     default=None)
    if checkpoint is None:
        raise RuntimeError(f"В {folder} нет чекпоинтов model_*.pt для проверки политики.")
    args = [
        "inference.py", "--checkpoint", str(checkpoint.relative_to(ROOT)),
        "--episodes", "10", "--seed", "42",
        "--metrics", str((folder / "episodes.tmp").relative_to(ROOT)),
    ]
    if video:
        args += ["--record", str((folder / "evaluation.tmp.mp4").relative_to(ROOT))]
    if not (folder / "episodes.json").is_file() or (video and not (folder / "evaluation.mp4").is_file()):
        run_command(args, folder / "inference.log")
        if video:
            (folder / "evaluation.tmp.mp4").replace(folder / "evaluation.mp4")
        (folder / "episodes.tmp").replace(folder / "episodes.json")


def read_reward(folder):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = EventAccumulator(str(folder), size_guidance={"scalars": 0}).Reload()
    for tag in ("Training/mean_reward", "Train/mean_reward"):
        if tag in events.Tags()["scalars"]:
            return events.Scalars(tag)
    raise ValueError(f"В журнале {folder} нет тренировочной средней награды")


def write_report():
    from matplotlib.figure import Figure

    rows = []
    figure = Figure(figsize=(10, 5), layout="constrained")
    axis = figure.subplots()
    for name in EXPERIMENTS:
        folder = LOGS / name
        if not (folder / "episodes.json").is_file():
            continue
        episodes = load_json(folder / "episodes.json")
        if [episode["seed"] for episode in episodes] != list(range(42, 52)):
            raise ValueError(f"{name}: ожидаются 10 эпизодов с seed от 42 до 51")
        reward = read_reward(folder)
        axis.plot([point.step for point in reward], [point.value for point in reward], label=name)
        duration = load_json(folder / "duration.json")["training_seconds"]
        rows.append((name, reward[-1].value, sum(ep["success"] for ep in episodes),
                     duration, sum(ep["grasped"] for ep in episodes)))

    if not rows:
        raise RuntimeError("Нет завершённых запусков.")
    axis.set(xlabel="Итерация PPO", ylabel="Mean reward")
    axis.legend()
    axis.grid(alpha=0.25)
    figure.savefig(LOGS / "learning-curves.png", dpi=150)

    baseline = next((row for row in rows if row[0] == "baseline"), None)
    lines = [
        "# Результаты Практики 2", "",
        "| Запуск | Изменение конфигурации | Команда | Mean reward | SR | Время (мин) | Δ reward | Δ SR (п.п.) | Поведение |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for name, reward, successes, duration, grasps in rows:
        changes = EXPERIMENTS[name]
        if not changes:
            change = "По умолчанию"
        elif changes[0] == "--reward-weight":
            change = f"env_cfg.reward_config.scales.{changes[1]} = {changes[2]}"
        else:
            change = f"max_iters = {changes[1]}"
        command = shlex.join(["python", *train_args(name)])
        if baseline is None or name == "baseline":
            reward_delta = sr_delta = "—"
        else:
            reward_delta = f"{reward - baseline[1]:+.2f}"
            sr_delta = f"{10 * (successes - baseline[2]):+d}"
        behavior = f"Подъём {grasps}/10, доставка {successes}/10"
        if (LOGS / name / "evaluation.mp4").is_file():
            behavior += f" ([видео]({name}/evaluation.mp4))"
        lines.append(
            f"| {name} | `{change}` | `{command}` | {reward:.2f} | {successes}/10 "
            f"| {duration / 60:.2f} | {reward_delta} | {sr_delta} | {behavior} |"
        )
    lines += [
        "", "![Кривые обучения](learning-curves.png)", "",
        "`Mean reward` — последняя точка тренировочной средней награды в TensorBoard. "
        "Вес компоненты меняет шкалу этой метрики. Общий критерий сравнения политик — SR "
        "на десяти одинаковых начальных состояниях.", "",
    ]
    own = next((row for row in rows if row[0] == "floor_collision_strong"), None)
    if baseline and own:
        reward_delta = own[1] - baseline[1]
        success_delta = own[2] - baseline[2]
        reward_result = "подтвердилось" if reward_delta > 0 else "не подтвердилось"
        sr_result = "подтвердилось" if abs(success_delta) <= 1 else "не подтвердилось"
        lines += [
            "## Самостоятельный эксперимент", "",
            f"При `no_floor_collision = 2.5` `mean_reward` изменился на {reward_delta:+.2f}, "
            f"SR — на {10 * success_delta:+d} п.п. "
            f"Ожидание роста награды {reward_result}. "
            f"Ожидание отклонения SR в пределах 10 п.п. {sr_result}.", "",
        ]
    (LOGS / "results.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=EXPERIMENTS, action="append",
                        help="Запустить выбранный эксперимент, можно указать несколько раз")
    parser.add_argument("--no-video", action="store_true", help="Не записывать MP4")
    parser.add_argument("--report-only", action="store_true", help="Пересобрать отчёт по готовым запускам")
    parser.add_argument("--archive", action="store_true", help="Упаковать полученные результаты")
    args = parser.parse_args()
    if not args.report_only:
        for name in args.only or EXPERIMENTS:
            run_experiment(name, not args.no_video)
            write_report()
            print(f"Готово: {name}. Таблица обновлена в logs/practice2/results.md", flush=True)
    else:
        write_report()
    if args.archive:
        print(shutil.make_archive(str(LOGS), "zip", root_dir=LOGS.parent, base_dir=LOGS.name))


if __name__ == "__main__":
    main()
