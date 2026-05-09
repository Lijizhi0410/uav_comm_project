import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
    covered_by_any_uav = np.asarray(covered_by_any_uav)
    user_weights = np.asarray(user_weights)

    covered_weight = np.sum(user_weights[covered_by_any_uav])
    total_weight = np.sum(user_weights)

    return covered_weight / total_weight


def calculate_high_priority_coverage_ratio(covered_by_any_uav, user_weights, threshold):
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


def run_single_experiment(seed, hotspot_bonus, edge_bonus, scheme_name):
    user_config = UserModelConfig(
        area_size=1000.0,
        num_users=100,
        hotspot_ratio=0.6,
        hotspot_std=80.0,
        random_seed=seed,
        hotspot_weight_bonus=hotspot_bonus,
        edge_weight_bonus=edge_bonus
    )

    user_model = UserModel(user_config)
    user_positions, user_weights = user_model.generate_users()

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

    # 标准 K-means
    standard_kmeans = StandardKMeansDeployment(
        num_uavs=uav_config.num_uavs,
        random_state=seed
    )

    standard_positions, _, _ = standard_kmeans.deploy(
        user_positions=user_positions
    )

    standard_coverage = coverage_model.calculate_coverage(
        user_positions=user_positions,
        uav_positions=standard_positions
    )

    standard_weighted_ratio = calculate_weighted_coverage_ratio(
        standard_coverage["covered_by_any_uav"],
        user_weights
    )

    high_priority_threshold = 1.0 + hotspot_bonus

    standard_high_priority_ratio = calculate_high_priority_coverage_ratio(
        standard_coverage["covered_by_any_uav"],
        user_weights,
        threshold=high_priority_threshold
    )

    results.append({
        "seed": seed,
        "scheme": scheme_name,
        "method": "Standard K-means",
        "hotspot_bonus": hotspot_bonus,
        "edge_bonus": edge_bonus,
        "coverage_ratio": standard_coverage["coverage_ratio"],
        "weighted_coverage_ratio": standard_weighted_ratio,
        "high_priority_coverage_ratio": standard_high_priority_ratio,
        "load_std": np.std(standard_coverage["users_per_uav"])
    })

    # 改进加权 K-means
    weighted_kmeans = WeightedKMeansDeployment(
        num_uavs=uav_config.num_uavs,
        max_iter=100,
        tol=1e-4,
        random_state=seed
    )

    weighted_positions, _, _ = weighted_kmeans.deploy(
        user_positions=user_positions,
        user_weights=user_weights
    )

    weighted_coverage = coverage_model.calculate_coverage(
        user_positions=user_positions,
        uav_positions=weighted_positions
    )

    weighted_weighted_ratio = calculate_weighted_coverage_ratio(
        weighted_coverage["covered_by_any_uav"],
        user_weights
    )

    weighted_high_priority_ratio = calculate_high_priority_coverage_ratio(
        weighted_coverage["covered_by_any_uav"],
        user_weights,
        threshold=high_priority_threshold
    )

    results.append({
        "seed": seed,
        "scheme": scheme_name,
        "method": "Weighted K-means",
        "hotspot_bonus": hotspot_bonus,
        "edge_bonus": edge_bonus,
        "coverage_ratio": weighted_coverage["coverage_ratio"],
        "weighted_coverage_ratio": weighted_weighted_ratio,
        "high_priority_coverage_ratio": weighted_high_priority_ratio,
        "load_std": np.std(weighted_coverage["users_per_uav"])
    })

    return results


def plot_sensitivity(summary, save_path):
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    schemes = summary["scheme"].unique()

    standard_data = summary[summary["method"] == "Standard K-means"]
    weighted_data = summary[summary["method"] == "Weighted K-means"]

    x = np.arange(len(schemes))
    bar_width = 0.35

    plt.figure(figsize=(10, 6))

    plt.bar(
        x - bar_width / 2,
        standard_data["avg_weighted_coverage_ratio"] * 100,
        width=bar_width,
        label="标准 K-means"
    )

    plt.bar(
        x + bar_width / 2,
        weighted_data["avg_weighted_coverage_ratio"] * 100,
        width=bar_width,
        label="改进加权 K-means"
    )

    plt.xticks(x, schemes)
    plt.ylabel("平均加权覆盖率 / %")
    plt.title("不同权重强度下的加权覆盖率对比")
    plt.ylim(0, 100)
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300)
    print(f"权重敏感性对比图已保存到: {save_path}")

    plt.show()


def main():
    num_trials = 30

    weight_schemes = [
        {
            "scheme_name": "轻度权重",
            "hotspot_bonus": 0.3,
            "edge_bonus": 0.5
        },
        {
            "scheme_name": "中度权重",
            "hotspot_bonus": 0.6,
            "edge_bonus": 0.8
        },
        {
            "scheme_name": "强权重",
            "hotspot_bonus": 1.0,
            "edge_bonus": 1.2
        }
    ]

    all_results = []

    print("开始进行权重敏感性实验...")
    print(f"每组权重实验次数: {num_trials}")

    for scheme in weight_schemes:
        scheme_name = scheme["scheme_name"]
        hotspot_bonus = scheme["hotspot_bonus"]
        edge_bonus = scheme["edge_bonus"]

        print(f"\n当前权重方案: {scheme_name}")
        print(f"热点权重增量: {hotspot_bonus}, 边缘权重增量: {edge_bonus}")

        for seed in range(num_trials):
            result = run_single_experiment(
                seed=seed,
                hotspot_bonus=hotspot_bonus,
                edge_bonus=edge_bonus,
                scheme_name=scheme_name
            )

            all_results.extend(result)

        print(f"{scheme_name} 实验完成")

    df = pd.DataFrame(all_results)

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    raw_path = results_dir / "weight_sensitivity_results.csv"
    df.to_csv(raw_path, index=False, encoding="utf-8-sig")

    summary = df.groupby(["scheme", "method"]).agg(
        avg_coverage_ratio=("coverage_ratio", "mean"),
        std_coverage_ratio=("coverage_ratio", "std"),
        avg_weighted_coverage_ratio=("weighted_coverage_ratio", "mean"),
        std_weighted_coverage_ratio=("weighted_coverage_ratio", "std"),
        avg_high_priority_coverage_ratio=("high_priority_coverage_ratio", "mean"),
        std_high_priority_coverage_ratio=("high_priority_coverage_ratio", "std"),
        avg_load_std=("load_std", "mean"),
        std_load_std=("load_std", "std")
    ).reset_index()

    summary_path = results_dir / "weight_sensitivity_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print("\n========== 权重敏感性实验汇总结果 ==========")

    for _, row in summary.iterrows():
        print(f"\n权重方案: {row['scheme']}")
        print(f"方法: {row['method']}")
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
        print("平均负载标准差: {:.2f} ± {:.2f}".format(
            row["avg_load_std"],
            row["std_load_std"]
        ))

    print("===========================================")

    figure_path = results_dir / "weight_sensitivity_comparison.png"
    plot_sensitivity(summary, figure_path)


if __name__ == "__main__":
    main()