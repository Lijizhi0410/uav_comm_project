import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 获取项目根目录，并加入 Python 搜索路径
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.models.user_model import UserModel, UserModelConfig
from src.models.uav_model import UAVConfig
from src.models.coverage_model import CoverageModel
from src.algorithms.kmeans_deployment import (
    StandardKMeansDeployment,
    WeightedKMeansDeployment
)


def calculate_weighted_coverage_ratio(covered_by_any_uav, user_weights):
    """
    计算加权覆盖率：
    被覆盖用户权重之和 / 全部用户权重之和
    """

    covered_by_any_uav = np.asarray(covered_by_any_uav)
    user_weights = np.asarray(user_weights)

    covered_weight = np.sum(user_weights[covered_by_any_uav])
    total_weight = np.sum(user_weights)

    return covered_weight / total_weight


def calculate_high_priority_coverage_ratio(covered_by_any_uav, user_weights, threshold=1.3):
    """
    计算高优先级用户覆盖率。

    这里将权重大于等于 threshold 的用户视为高优先级用户。
    """

    covered_by_any_uav = np.asarray(covered_by_any_uav)
    user_weights = np.asarray(user_weights)

    high_priority_mask = user_weights >= threshold

    if np.sum(high_priority_mask) == 0:
        return np.nan

    covered_high_priority_users = np.sum(
        covered_by_any_uav & high_priority_mask
    )

    total_high_priority_users = np.sum(high_priority_mask)

    return covered_high_priority_users / total_high_priority_users


def calculate_load_std(users_per_uav):
    """
    计算无人机负载标准差。

    标准差越小，说明各无人机覆盖用户数越均衡。
    """

    users_per_uav = np.asarray(users_per_uav)
    return np.std(users_per_uav)


def run_single_experiment(seed):
    """
    运行一次随机实验。

    参数：
        seed: 随机种子

    返回：
        list[dict]，包含标准 K-means 和加权 K-means 两种方法的结果。
    """

    # 1. 生成用户分布
    user_config = UserModelConfig(
        area_size=1000.0,
        num_users=100,
        hotspot_ratio=0.6,
        hotspot_std=80.0,
        random_seed=seed
    )

    user_model = UserModel(user_config)
    user_positions, user_weights = user_model.generate_users()

    # 2. 设置无人机参数
    uav_config = UAVConfig(
        num_uavs=3,
        altitude=100.0,
        coverage_radius=250.0,
        area_size=1000.0
    )

    coverage_model = CoverageModel(
        coverage_radius=uav_config.coverage_radius
    )

    results = []

    # 3. 标准 K-means
    standard_kmeans = StandardKMeansDeployment(
        num_uavs=uav_config.num_uavs,
        random_state=seed
    )

    standard_positions, standard_labels, standard_inertia = standard_kmeans.deploy(
        user_positions=user_positions
    )

    standard_coverage = coverage_model.calculate_coverage(
        user_positions=user_positions,
        uav_positions=standard_positions
    )

    standard_weighted_ratio = calculate_weighted_coverage_ratio(
        covered_by_any_uav=standard_coverage["covered_by_any_uav"],
        user_weights=user_weights
    )

    standard_high_priority_ratio = calculate_high_priority_coverage_ratio(
        covered_by_any_uav=standard_coverage["covered_by_any_uav"],
        user_weights=user_weights,
        threshold=1.3
    )

    standard_load_std = calculate_load_std(
        users_per_uav=standard_coverage["users_per_uav"]
    )

    results.append({
        "seed": seed,
        "method": "Standard K-means",
        "coverage_ratio": standard_coverage["coverage_ratio"],
        "weighted_coverage_ratio": standard_weighted_ratio,
        "high_priority_coverage_ratio": standard_high_priority_ratio,
        "num_covered_users": standard_coverage["num_covered_users"],
        "load_std": standard_load_std,
        "inertia": standard_inertia
    })

    # 4. 改进加权 K-means
    weighted_kmeans = WeightedKMeansDeployment(
        num_uavs=uav_config.num_uavs,
        max_iter=100,
        tol=1e-4,
        random_state=seed
    )

    weighted_positions, weighted_labels, weighted_inertia = weighted_kmeans.deploy(
        user_positions=user_positions,
        user_weights=user_weights
    )

    weighted_coverage = coverage_model.calculate_coverage(
        user_positions=user_positions,
        uav_positions=weighted_positions
    )

    weighted_weighted_ratio = calculate_weighted_coverage_ratio(
        covered_by_any_uav=weighted_coverage["covered_by_any_uav"],
        user_weights=user_weights
    )

    weighted_high_priority_ratio = calculate_high_priority_coverage_ratio(
        covered_by_any_uav=weighted_coverage["covered_by_any_uav"],
        user_weights=user_weights,
        threshold=1.3
    )

    weighted_load_std = calculate_load_std(
        users_per_uav=weighted_coverage["users_per_uav"]
    )

    results.append({
        "seed": seed,
        "method": "Weighted K-means",
        "coverage_ratio": weighted_coverage["coverage_ratio"],
        "weighted_coverage_ratio": weighted_weighted_ratio,
        "high_priority_coverage_ratio": weighted_high_priority_ratio,
        "num_covered_users": weighted_coverage["num_covered_users"],
        "load_std": weighted_load_std,
        "inertia": weighted_inertia
    })

    return results


def summarize_results(df):
    """
    汇总多次实验结果。
    """

    summary = df.groupby("method").agg(
        avg_coverage_ratio=("coverage_ratio", "mean"),
        std_coverage_ratio=("coverage_ratio", "std"),

        avg_weighted_coverage_ratio=("weighted_coverage_ratio", "mean"),
        std_weighted_coverage_ratio=("weighted_coverage_ratio", "std"),

        avg_high_priority_coverage_ratio=("high_priority_coverage_ratio", "mean"),
        std_high_priority_coverage_ratio=("high_priority_coverage_ratio", "std"),

        avg_num_covered_users=("num_covered_users", "mean"),
        std_num_covered_users=("num_covered_users", "std"),

        avg_load_std=("load_std", "mean"),
        std_load_std=("load_std", "std")
    ).reset_index()

    return summary


def plot_summary_bar(summary, save_path):
    """
    绘制多次实验平均结果对比柱状图。
    """

    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    methods = ["Standard K-means", "Weighted K-means"]

    metric_names = [
        "普通覆盖率",
        "加权覆盖率",
        "高优先级用户覆盖率"
    ]

    metric_columns = [
        "avg_coverage_ratio",
        "avg_weighted_coverage_ratio",
        "avg_high_priority_coverage_ratio"
    ]

    x = np.arange(len(metric_names))
    bar_width = 0.35

    method_to_summary = {
        row["method"]: row
        for _, row in summary.iterrows()
    }

    standard_values = [
        method_to_summary["Standard K-means"][col] * 100
        for col in metric_columns
    ]

    weighted_values = [
        method_to_summary["Weighted K-means"][col] * 100
        for col in metric_columns
    ]

    plt.figure(figsize=(9, 6))

    plt.bar(
        x - bar_width / 2,
        standard_values,
        width=bar_width,
        label="标准 K-means"
    )

    plt.bar(
        x + bar_width / 2,
        weighted_values,
        width=bar_width,
        label="改进加权 K-means"
    )

    plt.xticks(x, metric_names)
    plt.ylabel("平均比例 / %")
    plt.title("标准 K-means 与改进加权 K-means 多次实验对比")
    plt.ylim(0, 100)
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300)
    print(f"对比图已保存到: {save_path}")

    plt.show()


def main():
    # 实验次数
    num_trials = 30

    all_results = []

    print("开始进行多次随机实验...")
    print(f"实验次数: {num_trials}")

    for seed in range(num_trials):
        single_result = run_single_experiment(seed)
        all_results.extend(single_result)

        print(f"第 {seed + 1}/{num_trials} 次实验完成")

    # 1. 保存原始实验结果
    df = pd.DataFrame(all_results)

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    raw_result_path = results_dir / "multi_seed_comparison_results.csv"
    df.to_csv(raw_result_path, index=False, encoding="utf-8-sig")

    print(f"\n原始实验结果已保存到: {raw_result_path}")

    # 2. 汇总结果
    summary = summarize_results(df)

    summary_path = results_dir / "multi_seed_comparison_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print(f"汇总实验结果已保存到: {summary_path}")

    # 3. 打印汇总结果
    print("\n========== 多次实验汇总结果 ==========")

    for _, row in summary.iterrows():
        print(f"\n方法: {row['method']}")
        print("平均普通覆盖率: {:.2f}% ± {:.2f}%".format(
            row["avg_coverage_ratio"] * 100,
            row["std_coverage_ratio"] * 100
        ))
        print("平均加权覆盖率: {:.2f}% ± {:.2f}%".format(
            row["avg_weighted_coverage_ratio"] * 100,
            row["std_weighted_coverage_ratio"] * 100
        ))
        print("平均高优先级用户覆盖率: {:.2f}% ± {:.2f}%".format(
            row["avg_high_priority_coverage_ratio"] * 100,
            row["std_high_priority_coverage_ratio"] * 100
        ))
        print("平均覆盖用户数: {:.2f} ± {:.2f}".format(
            row["avg_num_covered_users"],
            row["std_num_covered_users"]
        ))
        print("平均负载标准差: {:.2f} ± {:.2f}".format(
            row["avg_load_std"],
            row["std_load_std"]
        ))

    print("=====================================")

    # 4. 绘制对比图
    figure_path = results_dir / "kmeans_multi_seed_comparison.png"
    plot_summary_bar(summary, figure_path)


if __name__ == "__main__":
    main()