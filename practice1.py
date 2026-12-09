"""Сравнение чекпоинтов и три эксперимента из «Практики 1»."""

import argparse
from pathlib import Path
from types import SimpleNamespace


CHECKPOINT_STEPS = (50, 500, 1000)
CUBE_POSITIONS = ((0.15, 0.1), (0.25, 0.15), (0.30, 0.20))
NOISE_LEVELS = (0.02, 0.05, 0.10, 0.20, 0.40)
EPISODES = 10


def summarize(episodes):
    return (
        sum(episode[1] for episode in episodes),
        sum(episode[2] for episode in episodes),
        sum(episode[0] for episode in episodes) / len(episodes),
    )


def measure_threshold(probe, candidates, target):
    """Проверяет сетку и уточняет первый интервал, пересекающий цель."""
    tried = []
    previous = None
    for value in candidates:
        count = probe(value)
        tried.append((value, count))
        if count == target:
            return value
        if previous is not None:
            left, right = previous, (value, count)
            if (left[1] - target) * (right[1] - target) < 0:
                for _ in range(5):
                    midpoint = round((left[0] + right[0]) / 2, 5)
                    midpoint_count = probe(midpoint)
                    tried.append((midpoint, midpoint_count))
                    if midpoint_count == target:
                        return midpoint
                    if (left[1] - target) * (midpoint_count - target) > 0:
                        left = midpoint, midpoint_count
                    else:
                        right = midpoint, midpoint_count
        previous = value, count
    return min(tried, key=lambda attempt: abs(attempt[1] - target))[0]


def interpolate_cube(position, positions=CUBE_POSITIONS):
    lower = int(position)
    if lower == len(positions) - 1:
        return positions[lower]
    weight = position - lower
    return tuple(
        round(start + weight * (end - start), 5)
        for start, end in zip(positions[lower], positions[lower + 1])
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("logs/my_first_run"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--cube-only", action="store_true",
        help="Повторить поиск смещения на model_1000.pt и сохранить отдельный отчёт",
    )
    args = parser.parse_args()
    steps = (CHECKPOINT_STEPS[-1],) if args.cube_only else CHECKPOINT_STEPS
    checkpoints = {step: args.run_dir / f"model_{step}.pt" for step in steps}
    missing = [str(path) for path in checkpoints.values() if not path.is_file()]
    if missing:
        parser.error("Нужны чекпоинты обучения: " + ", ".join(missing))

    from device_utils import apply_mjx_overrides_to_playground_cfg, default_torch_device
    from inference import jax, registry, build_runner, make_reset, run_evaluation
    from config import ENV_NAME

    device = default_torch_device(args.device)
    cfg = registry.get_default_config(ENV_NAME)
    apply_mjx_overrides_to_playground_cfg(cfg)
    env = registry.load(ENV_NAME, config=cfg)
    is_dict_obs = isinstance(env.observation_size, dict)
    jit_reset, jit_step = make_reset(env), jax.jit(env.step)

    def evaluate(policy, episodes, video=None, cube_x=None, cube_y=None, noise=0.0):
        trial = SimpleNamespace(
            episodes=episodes, seed=args.seed, cube_x=cube_x, cube_y=cube_y, obs_noise=noise
        )
        print(f"Куб: ({cube_x}, {cube_y}), шум: {noise}, эпизодов: {episodes}")
        return run_evaluation(
            env, policy, trial, cfg, is_dict_obs, args.run_dir / video if video else None,
            jit_reset=jit_reset, jit_step=jit_step,
        )

    comparison = []
    for step, checkpoint in checkpoints.items():
        runner = build_runner(str(checkpoint), device)
        policy = runner.get_inference_policy(device=device)
        if not args.cube_only:
            video = "video.mp4" if step == 1000 else f"video_iter{step}.mp4"
            episodes = evaluate(policy, 3, video)
            comparison.append((step, video, *summarize(episodes)))

    # Последним загружен model_1000.pt. Все прогоны используют эту политику.
    trials = []
    baseline_video = None if args.cube_only else "exp1_indomain.mp4"
    baseline_stats = summarize(evaluate(policy, EPISODES, baseline_video))
    base_count, _, _ = baseline_stats
    target = (base_count + 1) // 2

    def trial(label, parameters, video=None, **options):
        stats = summarize(evaluate(policy, EPISODES, video, **options))
        trials.append((label, parameters, *stats))
        return stats[0]

    # Начинаем около центра стартовых позиций, чтобы захватить переход
    # от рабочей области до смещений, заданных в уроке.
    initial_positions = [
        jit_reset(jax.random.PRNGKey(args.seed + episode)).data.qpos[9:11]
        for episode in range(EPISODES)
    ]
    center = tuple(round(float(value), 5) for value in sum(initial_positions) / EPISODES)
    positions = (center, *reversed(CUBE_POSITIONS))

    def cube_trial(value, video=None):
        x, y = interpolate_cube(value, positions)
        label = "Позиция, итог" if video else "Позиция, попытка"
        return trial(label, f"x={x}, y={y}", video, cube_x=x, cube_y=y)

    def noise_trial(value, video=None):
        label = "Шум, итог" if video else "Шум, попытка"
        return trial(label, f"obs_noise={value}", video, noise=value)

    best_position = measure_threshold(cube_trial, range(len(positions)), target)
    x, y = interpolate_cube(best_position, positions)
    if args.cube_only:
        video = "exp2_refined.mp4"
        count = cube_trial(best_position, video)
        lines = [
            "# Уточнение эксперимента со стартовой позицией",
            "",
            f"Чекпоинт `model_1000.pt`, seed {args.seed}. Шум отключён.",
            f"База — {base_count}/{EPISODES}, целевой результат — {target}/{EPISODES}.",
            "",
            "| Прогон | Параметры | Захваты | Достижения цели | Средняя награда |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
        for label, params, grasps, successes, reward in [
            ("In-domain", "Случайная позиция", *baseline_stats), *trials
        ]:
            lines.append(f"| {label} | {params} | {grasps}/{EPISODES} | {successes}/{EPISODES} | {reward:.2f} |")
        lines.extend(["", f"Выбрана позиция ({x}, {y}) с {count}/{EPISODES} захватов."])
        if abs(count - target) > 1 or count >= base_count:
            lines.append("Для проверенных координат результат около половины базы не получен.")
        lines.append(f"[Видео итогового прогона]({video}).")
        report = args.run_dir / "cube_followup.md"
        report.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Отчёт: {report}")
        return

    best_noise = measure_threshold(noise_trial, NOISE_LEVELS, target)
    cube_count = cube_trial(best_position, "exp2_far.mp4")
    noise_count = noise_trial(best_noise, "exp3_noise.mp4")

    lines = [
        "# Практика 1. PandaPickCube",
        "",
        f"Seed первого эпизода — {args.seed}. Захват означает подъём куба выше",
        "z=0.20 м. Достижение цели означает расстояние до неё менее 0.05 м",
        "в конце эпизода. Средняя награда — вспомогательная метрика.",
        "",
        "## Сравнение чекпоинтов",
        "",
        "| Итерация | Видео | Захваты | Достижения цели | Средняя награда |",
        "| ---: | --- | ---: | ---: | ---: |",
    ]
    for step, video, grasps, successes, reward in comparison:
        lines.append(f"| {step} | [{video}]({video}) | {grasps}/3 | {successes}/3 | {reward:.2f} |")
    lines += [
        "",
        "## Робастность финального чекпоинта",
        "",
        f"База — {base_count}/{EPISODES}. Половина после округления — {target}/{EPISODES}.",
        "",
        "| Прогон | Параметры | Захваты | Достижения цели | Средняя награда |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for label, params, grasps, successes, reward in [
        ("In-domain", "Случайная позиция, без шума", *baseline_stats), *trials
    ]:
        lines.append(
            f"| {label} | {params} | {grasps}/{EPISODES} | {successes}/{EPISODES} | {reward:.2f} |"
        )
    lines += [
        "",
        f"- Позиция ({x}, {y}) дала {cube_count}/{EPISODES}. "
        f"Поисковых попыток — {sum(row[0] == 'Позиция, попытка' for row in trials)}.",
        f"- Шум {best_noise} дал {noise_count}/{EPISODES}. "
        f"Поисковых попыток — {sum(row[0] == 'Шум, попытка' for row in trials)}.",
        "- Видео: [база](exp1_indomain.mp4), [позиция](exp2_far.mp4), [шум](exp3_noise.mp4).",
    ]
    if base_count < 2:
        lines.append("- Базовый результат слишком низок для оценки двукратного падения.")
    else:
        for label, count in (("позиции", cube_count), ("шума", noise_count)):
            if abs(count - target) > 1 or count >= base_count:
                lines.append(f"- Для {label} в испытанном диапазоне половина базы не достигнута.")
    report = args.run_dir / "results.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Отчёт: {report}")


if __name__ == "__main__":
    main()
