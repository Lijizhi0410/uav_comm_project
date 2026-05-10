import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback

from src.envs.uav_communication_env import (
    UAVCommunicationEnv,
    UAVCommunicationEnvConfig
)


class TrainingLoggerCallback(BaseCallback):
    """
    PPO 训练过程记录器。

    用于记录每一步环境返回的覆盖率、奖励、能量均衡指数等信息，
    便于后续画训练曲线。
    """

    def __init__(self, verbose=0):
        super().__init__(verbose)

        self.records = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", None)
        rewards = self.locals.get("rewards", None)

        if infos is not None and len(infos) > 0:
            info = infos[0]

            reward = float(rewards[0]) if rewards is not None else 0.0

            self.records.append({
                "step": self.num_timesteps,
                "reward": reward,
                "effective_coverage_ratio": info.get("effective_coverage_ratio", np.nan),
                "weighted_effective_coverage_ratio": info.get("weighted_effective_coverage_ratio", np.nan),
                "high_priority_effective_coverage_ratio": info.get("high_priority_effective_coverage_ratio", np.nan),
                "average_rate_mbps": info.get("average_rate_mbps", np.nan),
                "energy_balance_index": info.get("energy_balance_index", np.nan),
                "step_energy_total": info.get("step_energy_total", np.nan),
                "num_active_uavs": info.get("num_active_uavs", np.nan)
            })

        return True


def moving_average(values, window_size=50):
    """
    简单滑动平均，用于平滑曲线。
    """
    values = np.asarray(values, dtype=float)

    if len(values) < window_size:
        return values

    kernel = np.ones(window_size) / window_size
    return np.convolve(values, kernel, mode="valid")


def plot_training_curves(df, save_path):
    """
    绘制 PPO 短训练测试曲线。
    """

    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. reward 曲线
    plt.figure(figsize=(9, 6))
    plt.plot(df["step"], df["reward"], alpha=0.4, label="原始 reward")

    if len(df) >= 50:
        reward_ma = moving_average(df["reward"], window_size=50)
        ma_steps = df["step"].iloc[len(df) - len(reward_ma):]
        plt.plot(ma_steps, reward_ma, linewidth=2, label="滑动平均 reward")

    plt.xlabel("训练步数")
    plt.ylabel("Reward")
    plt.title("PPO 短训练 Reward 曲线")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    reward_path = save_path / "ppo_reward_curve.png"
    plt.savefig(reward_path, dpi=300)
    print(f"Reward 曲线已保存到: {reward_path}")
    plt.show()

    # 2. 覆盖率曲线
    plt.figure(figsize=(9, 6))
    plt.plot(
        df["step"],
        df["effective_coverage_ratio"] * 100,
        label="有效覆盖率",
        alpha=0.8
    )
    plt.plot(
        df["step"],
        df["high_priority_effective_coverage_ratio"] * 100,
        label="高优先级用户有效覆盖率",
        alpha=0.8
    )
    plt.xlabel("训练步数")
    plt.ylabel("覆盖率 / %")
    plt.title("PPO 短训练覆盖率变化曲线")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    coverage_path = save_path / "ppo_coverage_curve.png"
    plt.savefig(coverage_path, dpi=300)
    print(f"覆盖率曲线已保存到: {coverage_path}")
    plt.show()

    # 3. 能量均衡曲线
    plt.figure(figsize=(9, 6))
    plt.plot(
        df["step"],
        df["energy_balance_index"],
        label="能量均衡指数",
        alpha=0.8
    )
    plt.xlabel("训练步数")
    plt.ylabel("能量均衡指数")
    plt.title("PPO 短训练能量均衡变化曲线")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    energy_path = save_path / "ppo_energy_balance_curve.png"
    plt.savefig(energy_path, dpi=300)
    print(f"能量均衡曲线已保存到: {energy_path}")
    plt.show()


def evaluate_trained_model(model, env, num_episodes=5):
    """
    简单评估训练后的 PPO 模型。
    """

    episode_results = []

    for episode in range(num_episodes):
        obs, info = env.reset(seed=100 + episode)

        terminated = False
        truncated = False

        total_reward = 0.0
        coverage_history = []
        high_priority_history = []
        energy_balance_history = []

        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)

            total_reward += reward
            coverage_history.append(info["effective_coverage_ratio"])
            high_priority_history.append(info["high_priority_effective_coverage_ratio"])
            energy_balance_history.append(info["energy_balance_index"])

        episode_results.append({
            "episode": episode + 1,
            "total_reward": total_reward,
            "avg_effective_coverage_ratio": np.mean(coverage_history),
            "avg_high_priority_coverage_ratio": np.mean(high_priority_history),
            "final_energy_balance_index": energy_balance_history[-1]
        })

    return pd.DataFrame(episode_results)


def main():
    # 1. 创建环境配置
    config = UAVCommunicationEnvConfig(
        area_size=1000.0,
        num_users=100,
        num_uavs=3,
        max_steps=30,
        random_seed=42
    )

    env = UAVCommunicationEnv(config)

    print("========== 检查自定义环境 ==========")
    check_env(env, warn=True)
    print("环境 check_env 通过")
    print("==================================")

    # 2. 使用 Monitor 包装环境
    train_env = Monitor(env)

    # 3. 创建 PPO 模型
    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=3e-4,
        n_steps=256,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=1,
        seed=42
    )

    # 4. 短步数训练测试
    total_timesteps = 20000

    callback = TrainingLoggerCallback()

    print("\n========== 开始 PPO 短训练测试 ==========")
    print(f"训练步数: {total_timesteps}")

    model.learn(
        total_timesteps=total_timesteps,
        callback=callback
    )

    print("PPO 短训练完成")
    print("=====================================")

    # 5. 保存模型和训练日志
    results_dir = PROJECT_ROOT / "results" / "ppo_test"
    results_dir.mkdir(parents=True, exist_ok=True)

    model_path = results_dir / "ppo_uav_test_model"
    model.save(str(model_path))
    print(f"PPO 模型已保存到: {model_path}.zip")

    train_log_df = pd.DataFrame(callback.records)
    train_log_path = results_dir / "ppo_training_log.csv"
    train_log_df.to_csv(train_log_path, index=False, encoding="utf-8-sig")
    print(f"训练日志已保存到: {train_log_path}")

    # 6. 绘制训练曲线
    if len(train_log_df) > 0:
        plot_training_curves(train_log_df, results_dir)

    # 7. 简单评估训练后模型
    eval_env = UAVCommunicationEnv(config)

    eval_df = evaluate_trained_model(
        model=model,
        env=eval_env,
        num_episodes=5
    )

    eval_path = results_dir / "ppo_eval_results.csv"
    eval_df.to_csv(eval_path, index=False, encoding="utf-8-sig")

    print("\n========== PPO 模型评估结果 ==========")
    print(eval_df)
    print("====================================")
    print(f"评估结果已保存到: {eval_path}")


if __name__ == "__main__":
    main()