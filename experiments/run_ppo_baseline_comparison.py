import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from stable_baselines3 import PPO

from src.envs.uav_communication_env import (
    UAVCommunicationEnv,
    UAVCommunicationEnvConfig
)


def run_policy_episode(env, policy_type, model=None, seed=0):
    """
    运行一个 episode，并返回指标结果。

    policy_type:
        no_action: 无人机不移动
        random: 随机动作
        ppo: PPO 模型动作
    """

    obs, info = env.reset(seed=seed)

    terminated = False
    truncated = False

    total_reward = 0.0
    coverage_history = []
    weighted_coverage_history = []
    high_priority_history = []
    energy_balance_history = []
    average_rate_history = []
    step_energy_history = []

    while not (terminated or truncated):
        if policy_type == "no_action":
            action = np.zeros(env.action_space.shape, dtype=np.float32)

        elif policy_type == "random":
            action = env.action_space.sample()

        elif policy_type == "ppo":
            action, _ = model.predict(obs, deterministic=True)

        else:
            raise ValueError(f"未知策略类型: {policy_type}")

        obs, reward, terminated, truncated, info = env.step(action)

        total_reward += reward
        coverage_history.append(info["effective_coverage_ratio"])
        weighted_coverage_history.append(info["weighted_effective_coverage_ratio"])
        high_priority_history.append(info["high_priority_effective_coverage_ratio"])
        energy_balance_history.append(info["energy_balance_index"])
        average_rate_history.append(info["average_rate_mbps"])
        step_energy_history.append(info["step_energy_total"])

    return {
        "total_reward": total_reward,
        "avg_effective_coverage_ratio": np.mean(coverage_history),
        "avg_weighted_effective_coverage_ratio": np.mean(weighted_coverage_history),
        "avg_high_priority_effective_coverage_ratio": np.mean(high_priority_history),
        "avg_rate_mbps": np.mean(average_rate_history),
        "final_energy_balance_index": energy_balance_history[-1],
        "total_operation_energy_j": np.sum(step_energy_history)
    }


def main():
    config = UAVCommunicationEnvConfig(
        area_size=1000.0,
        num_users=100,
        num_uavs=3,
        max_steps=30,
        random_seed=42
    )

    model_path = PROJECT_ROOT / "results" / "ppo_test" / "ppo_uav_test_model.zip"

    print("加载 PPO 模型：", model_path)
    model = PPO.load(str(model_path))

    policy_map = {
        "No-action": "no_action",
        "Random-action": "random",
        "PPO": "ppo"
    }

    num_eval_episodes = 10
    all_results = []

    for policy_name, policy_type in policy_map.items():
        print(f"\n开始评估策略: {policy_name}")

        for episode in range(num_eval_episodes):
            env = UAVCommunicationEnv(config)

            result = run_policy_episode(
                env=env,
                policy_type=policy_type,
                model=model,
                seed=100 + episode
            )

            result["policy"] = policy_name
            result["episode"] = episode + 1

            all_results.append(result)

            print(
                f"{policy_name} | episode {episode + 1}/{num_eval_episodes} | "
                f"平均有效覆盖率={result['avg_effective_coverage_ratio'] * 100:.2f}% | "
                f"高优先级覆盖率={result['avg_high_priority_effective_coverage_ratio'] * 100:.2f}% | "
                f"总reward={result['total_reward']:.2f}"
            )

    df = pd.DataFrame(all_results)

    results_dir = PROJECT_ROOT / "results" / "ppo_test"
    results_dir.mkdir(parents=True, exist_ok=True)

    raw_path = results_dir / "ppo_baseline_comparison_raw.csv"
    df.to_csv(raw_path, index=False, encoding="utf-8-sig")

    summary = df.groupby("policy").agg(
        avg_total_reward=("total_reward", "mean"),
        std_total_reward=("total_reward", "std"),

        avg_effective_coverage_ratio=("avg_effective_coverage_ratio", "mean"),
        std_effective_coverage_ratio=("avg_effective_coverage_ratio", "std"),

        avg_weighted_effective_coverage_ratio=("avg_weighted_effective_coverage_ratio", "mean"),
        std_weighted_effective_coverage_ratio=("avg_weighted_effective_coverage_ratio", "std"),

        avg_high_priority_effective_coverage_ratio=("avg_high_priority_effective_coverage_ratio", "mean"),
        std_high_priority_effective_coverage_ratio=("avg_high_priority_effective_coverage_ratio", "std"),

        avg_rate_mbps=("avg_rate_mbps", "mean"),
        avg_final_energy_balance_index=("final_energy_balance_index", "mean"),
        avg_total_operation_energy_j=("total_operation_energy_j", "mean")
    ).reset_index()

    summary_path = results_dir / "ppo_baseline_comparison_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print("\n========== PPO 与基线策略对比结果 ==========")
    print(summary.to_string(index=False))
    print("==========================================")

    # 绘制对比柱状图
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    policies = summary["policy"].tolist()

    metrics = [
        ("avg_effective_coverage_ratio", "平均有效覆盖率 / %"),
        ("avg_high_priority_effective_coverage_ratio", "平均高优先级覆盖率 / %"),
        ("avg_final_energy_balance_index", "平均最终能量均衡指数")
    ]

    for metric_col, ylabel in metrics:
        plt.figure(figsize=(8, 6))

        values = summary[metric_col].values

        if "coverage" in metric_col:
            values = values * 100

        plt.bar(policies, values)
        plt.ylabel(ylabel)
        plt.title(f"不同策略 {ylabel} 对比")
        plt.grid(axis="y", linestyle="--", alpha=0.4)
        plt.tight_layout()

        fig_path = results_dir / f"{metric_col}_comparison.png"
        plt.savefig(fig_path, dpi=300)
        print(f"图像已保存到: {fig_path}")
        plt.show()


if __name__ == "__main__":
    main()