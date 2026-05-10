import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.envs.uav_communication_env import (
    UAVCommunicationEnv,
    UAVCommunicationEnvConfig
)
from src.utils.plot_utils import plot_dynamic_coverage_curve


def main():
    config = UAVCommunicationEnvConfig(
        area_size=1000.0,
        num_users=100,
        num_uavs=3,
        max_steps=30,
        random_seed=42
    )

    env = UAVCommunicationEnv(config)

    observation, info = env.reset(seed=42)

    print("========== 环境初始化结果 ==========")
    print("observation shape:", observation.shape)
    print("observation_space:", env.observation_space)
    print("action_space:", env.action_space)
    print("初始有效覆盖率: {:.2f}%".format(
        info["effective_coverage_ratio"] * 100
    ))
    print("初始加权有效覆盖率: {:.2f}%".format(
        info["weighted_effective_coverage_ratio"] * 100
    ))
    print("初始高优先级覆盖率: {:.2f}%".format(
        info["high_priority_effective_coverage_ratio"] * 100
    ))
    print("初始能量均衡指数: {:.4f}".format(
        info["energy_balance_index"]
    ))
    print("初始剩余能量:", info["remaining_energy"])
    print("==================================")

    records = []

    time_history = [0]
    effective_coverage_history = [info["effective_coverage_ratio"]]
    weighted_coverage_history = [info["weighted_effective_coverage_ratio"]]
    high_priority_coverage_history = [info["high_priority_effective_coverage_ratio"]]

    records.append({
        "time_step": 0,
        "reward": 0.0,
        "effective_coverage_ratio": info["effective_coverage_ratio"],
        "weighted_effective_coverage_ratio": info["weighted_effective_coverage_ratio"],
        "high_priority_effective_coverage_ratio": info["high_priority_effective_coverage_ratio"],
        "average_rate_mbps": info["average_rate_mbps"],
        "energy_balance_index": info["energy_balance_index"],
        "step_energy_total": info["step_energy_total"],
        "num_active_uavs": info["num_active_uavs"]
    })

    print("\n========== 随机动作环境测试 ==========")

    terminated = False
    truncated = False

    while not (terminated or truncated):
        # 先用随机动作测试环境是否能正常运行
        action = env.action_space.sample()

        observation, reward, terminated, truncated, info = env.step(action)

        records.append({
            "time_step": info["time_step"],
            "reward": reward,
            "effective_coverage_ratio": info["effective_coverage_ratio"],
            "weighted_effective_coverage_ratio": info["weighted_effective_coverage_ratio"],
            "high_priority_effective_coverage_ratio": info["high_priority_effective_coverage_ratio"],
            "average_rate_mbps": info["average_rate_mbps"],
            "energy_balance_index": info["energy_balance_index"],
            "step_energy_total": info["step_energy_total"],
            "num_active_uavs": info["num_active_uavs"]
        })

        time_history.append(info["time_step"])
        effective_coverage_history.append(info["effective_coverage_ratio"])
        weighted_coverage_history.append(info["weighted_effective_coverage_ratio"])
        high_priority_coverage_history.append(info["high_priority_effective_coverage_ratio"])

        print(
            "t={:02d} | reward={:.4f} | 有效覆盖率={:.2f}% | "
            "高优先级覆盖率={:.2f}% | 平均速率={:.2f} Mbps | "
            "能量均衡={:.4f} | 活跃UAV数={}".format(
                info["time_step"],
                reward,
                info["effective_coverage_ratio"] * 100,
                info["high_priority_effective_coverage_ratio"] * 100,
                info["average_rate_mbps"],
                info["energy_balance_index"],
                info["num_active_uavs"]
            )
        )

    print("====================================")

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(records)

    result_path = results_dir / "env_random_action_test_results.csv"
    df.to_csv(result_path, index=False, encoding="utf-8-sig")

    print(f"\n环境测试结果已保存到: {result_path}")

    figure_path = results_dir / "env_random_action_coverage_curve.png"

    plot_dynamic_coverage_curve(
        time_steps=time_history,
        effective_coverage_history=effective_coverage_history,
        weighted_effective_coverage_history=weighted_coverage_history,
        high_priority_coverage_history=high_priority_coverage_history,
        save_path=figure_path
    )

    print("\n========== 环境测试完成 ==========")
    print("最终 observation shape:", observation.shape)
    print("terminated:", terminated)
    print("truncated:", truncated)
    print("总步数:", records[-1]["time_step"])
    print("最终有效覆盖率: {:.2f}%".format(
        records[-1]["effective_coverage_ratio"] * 100
    ))
    print("最终高优先级覆盖率: {:.2f}%".format(
        records[-1]["high_priority_effective_coverage_ratio"] * 100
    ))
    print("最终能量均衡指数: {:.4f}".format(
        records[-1]["energy_balance_index"]
    ))
    print("================================")


if __name__ == "__main__":
    main()