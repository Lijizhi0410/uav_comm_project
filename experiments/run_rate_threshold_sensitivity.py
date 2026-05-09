import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.models.user_model import UserModel, UserModelConfig
from src.models.uav_model import UAVConfig
from src.models.channel_model import ChannelModel, ChannelConfig
from src.algorithms.kmeans_deployment import (
    StandardKMeansDeployment,
    WeightedKMeansDeployment
)


def calculate_weighted_effective_coverage_ratio(effective_covered, user_weights):
    """
    计算加权有效覆盖率：
    被有效覆盖用户权重之和 / 全部用户权重之和
    """
    effective_covered = np.asarray(effective_covered)
    user_weights = np.asarray(user_weights)

    covered_weight = np.sum(user_weights[effective_covered])
    total_weight = np.sum(user_weights)

    return covered_weight / total_weight


def calculate_high_priority_effective_coverage_ratio(
        effective_covered,
        user_weights,
        threshold=1.6
):
    """
    计算高优先级用户有效覆盖率。

    当前采用中度权重：
        普通用户：1.0
        热点用户：1.6
        边缘用户：1.8
        热点且边缘用户：2.4

    因此 threshold=1.6 表示将热点用户和边缘用户都视为高优先级用户。
    """
    effective_covered = np.asarray(effective_covered)
    user_weights = np.asarray(user_weights)

    high_priority_mask = user_weights >= threshold

    if np.sum(high_priority_mask) == 0:
        return np.nan

    return np.sum(effective_covered & high_priority_mask) / np.sum(high_priority_mask)


def calculate_load_std(users_per_uav):
    """
    计算无人机负载标准差。
    标准差越小，说明各无人机服务用户数越均衡。
    """
    users_per_uav = np.asarray(users_per_uav)
    return np.std(users_per_uav)


def run_single_seed_experiment(seed, rate_threshold_mbps_list):
    """
    对一个随机种子运行实验。

    对同一个用户分布，分别执行：
        1. Standard K-means
        2. Weighted K-means

    然后在多个最低速率门限下统计有效覆盖率。
    """

    # 1. 生成用户分布，采用中度权重
    user_config = UserModelConfig(
        area_size=1000.0,
        num_users=100,
        hotspot_ratio=0.6,
        hotspot_std=80.0,
        random_seed=seed,
        hotspot_weight_bonus=0.6,
        edge_weight_bonus=0.8
    )

    user_model = UserModel(user_config)
    user_positions, user_weights = user_model.generate_users()

    # 2. 无人机参数
    uav_config = UAVConfig(
        num_uavs=3,
        altitude=100.0,
        coverage_radius=250.0,
        area_size=1000.0
    )

    # 3. 标准 K-means 部署
    standard_kmeans = StandardKMeansDeployment(
        num_uavs=uav_config.num_uavs,
        random_state=seed
    )

    standard_positions, _, _ = standard_kmeans.deploy(
        user_positions=user_positions
    )

    # 4. 改进加权 K-means 部署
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

    results = []

    # 5. 在不同最低速率门限下进行通信覆盖判定
    for rate_threshold_mbps in rate_threshold_mbps_list:
        rate_threshold_bps = rate_threshold_mbps * 1.0e6

        channel_config = ChannelConfig(
            carrier_frequency_hz=2.0e9,
            bandwidth_hz=1.0e6,
            transmit_power_dbm=25.0,
            noise_figure_db=5.0,
            min_rate_bps=rate_threshold_bps,
            default_altitude=uav_config.altitude
        )

        channel_model = ChannelModel(channel_config)

        # Standard K-means 通信覆盖
        standard_result = channel_model.calculate_effective_coverage(
            user_positions=user_positions,
            uav_positions=standard_positions
        )

        standard_weighted_ratio = calculate_weighted_effective_coverage_ratio(
            effective_covered=standard_result["effective_covered"],
            user_weights=user_weights
        )

        standard_high_priority_ratio = calculate_high_priority_effective_coverage_ratio(
            effective_covered=standard_result["effective_covered"],
            user_weights=user_weights,
            threshold=1.6
        )

        results.append({
            "seed": seed,
            "rate_threshold_mbps": rate_threshold_mbps,
            "method": "Standard K-means",
            "effective_coverage_ratio": standard_result["effective_coverage_ratio"],
            "weighted_effective_coverage_ratio": standard_weighted_ratio,
            "high_priority_effective_coverage_ratio": standard_high_priority_ratio,
            "num_effective_covered": standard_result["num_effective_covered"],
            "average_rate_mbps": standard_result["average_rate_bps"] / 1.0e6,
            "min_rate_mbps": standard_result["min_rate_bps"] / 1.0e6,
            "average_snr_db": standard_result["average_snr_db"],
            "load_std": calculate_load_std(standard_result["users_per_uav"])
        })

        # Weighted K-means 通信覆盖
        weighted_result = channel_model.calculate_effective_coverage(
            user_positions=user_positions,
            uav_positions=weighted_positions
        )

        weighted_weighted_ratio = calculate_weighted_effective_coverage_ratio(
            effective_covered=weighted_result["effective_covered"],
            user_weights=user_weights
        )

        weighted_high_priority_ratio = calculate_high_priority_effective_coverage_ratio(
            effective_covered=weighted_result["effective_covered"],
            user_weights=user_weights,
            threshold=1.6
        )

        results.append({
            "seed": seed,
            "rate_threshold_mbps": rate_threshold_mbps,
            "method": "Weighted K-means",
            "effective_coverage_ratio": weighted_result["effective_coverage_ratio"],
            "weighted_effective_coverage_ratio": weighted_weighted_ratio,
            "high_priority_effective_coverage_ratio": weighted_high_priority_ratio,
            "num_effective_covered": weighted_result["num_effective_covered"],
            "average_rate_mbps": weighted_result["average_rate_bps"] / 1.0e6,
            "min_rate_mbps": weighted_result["min_rate_bps"] / 1.0e6,
            "average_snr_db": weighted_result["average_snr_db"],
            "load_std": calculate_load_std(weighted_result["users_per_uav"])
        })

    return results


def summarize_results(df):
    """
    汇总多次实验结果。
    """
    summary = df.groupby(["rate_threshold_mbps", "method"]).agg(
        avg_effective_coverage_ratio=("effective_coverage_ratio", "mean"),
        std_effective_coverage_ratio=("effective_coverage_ratio", "std"),

        avg_weighted_effective_coverage_ratio=("weighted_effective_coverage_ratio", "mean"),
        std_weighted_effective_coverage_ratio=("weighted_effective_coverage_ratio", "std"),

        avg_high_priority_effective_coverage_ratio=("high_priority_effective_coverage_ratio", "mean"),
        std_high_priority_effective_coverage_ratio=("high_priority_effective_coverage_ratio", "std"),

        avg_num_effective_covered=("num_effective_covered", "mean"),
        std_num_effective_covered=("num_effective_covered", "std"),

        avg_rate_mbps=("average_rate_mbps", "mean"),
        avg_min_rate_mbps=("min_rate_mbps", "mean"),
        avg_snr_db=("average_snr_db", "mean"),

        avg_load_std=("load_std", "mean"),
        std_load_std=("load_std", "std")
    ).reset_index()

    return summary


def plot_metric_curve(summary, metric_column, ylabel, title, save_path):
    """
    绘制不同速率门限下的指标变化曲线。
    """

    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    plt.figure(figsize=(9, 6))

    for method in ["Standard K-means", "Weighted K-means"]:
        method_data = summary[summary["method"] == method].sort_values(
            by="rate_threshold_mbps"
        )

        label = "标准 K-means" if method == "Standard K-means" else "改进加权 K-means"

        plt.plot(
            method_data["rate_threshold_mbps"],
            method_data[metric_column] * 100,
            marker="o",
            linewidth=2,
            label=label
        )

    plt.xlabel("最低速率门限 / Mbps")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300)
    print(f"图像已保存到: {save_path}")

    plt.show()


def main():
    # 根据你前面速率分位数，设置 6~18 Mbps 作为测试范围
    rate_threshold_mbps_list = [6, 8, 10, 12, 14, 16, 18]

    num_trials = 30

    print("开始进行速率门限敏感性实验...")
    print(f"随机实验次数: {num_trials}")
    print(f"速率门限列表: {rate_threshold_mbps_list} Mbps")

    all_results = []

    for seed in range(num_trials):
        seed_results = run_single_seed_experiment(
            seed=seed,
            rate_threshold_mbps_list=rate_threshold_mbps_list
        )
        all_results.extend(seed_results)

        print(f"第 {seed + 1}/{num_trials} 次实验完成")

    df = pd.DataFrame(all_results)

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    raw_path = results_dir / "rate_threshold_sensitivity_results.csv"
    df.to_csv(raw_path, index=False, encoding="utf-8-sig")
    print(f"\n原始实验结果已保存到: {raw_path}")

    summary = summarize_results(df)

    summary_path = results_dir / "rate_threshold_sensitivity_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"汇总实验结果已保存到: {summary_path}")

    print("\n========== 速率门限敏感性实验汇总结果 ==========")

    for threshold in rate_threshold_mbps_list:
        print(f"\n最低速率门限: {threshold} Mbps")

        threshold_data = summary[summary["rate_threshold_mbps"] == threshold]

        for _, row in threshold_data.iterrows():
            print(f"方法: {row['method']}")
            print("平均有效覆盖率: {:.2f}% ± {:.2f}%".format(
                row["avg_effective_coverage_ratio"] * 100,
                row["std_effective_coverage_ratio"] * 100
            ))
            print("平均加权有效覆盖率: {:.2f}% ± {:.2f}%".format(
                row["avg_weighted_effective_coverage_ratio"] * 100,
                row["std_weighted_effective_coverage_ratio"] * 100
            ))
            print("平均高优先级有效覆盖率: {:.2f}% ± {:.2f}%".format(
                row["avg_high_priority_effective_coverage_ratio"] * 100,
                row["std_high_priority_effective_coverage_ratio"] * 100
            ))
            print("平均有效覆盖用户数: {:.2f} ± {:.2f}".format(
                row["avg_num_effective_covered"],
                row["std_num_effective_covered"]
            ))
            print("平均负载标准差: {:.2f} ± {:.2f}".format(
                row["avg_load_std"],
                row["std_load_std"]
            ))
            print("---")

    print("================================================")

    # 画图 1：有效覆盖率
    plot_metric_curve(
        summary=summary,
        metric_column="avg_effective_coverage_ratio",
        ylabel="平均有效覆盖率 / %",
        title="不同最低速率门限下的有效覆盖率对比",
        save_path=results_dir / "rate_threshold_effective_coverage.png"
    )

    # 画图 2：加权有效覆盖率
    plot_metric_curve(
        summary=summary,
        metric_column="avg_weighted_effective_coverage_ratio",
        ylabel="平均加权有效覆盖率 / %",
        title="不同最低速率门限下的加权有效覆盖率对比",
        save_path=results_dir / "rate_threshold_weighted_effective_coverage.png"
    )

    # 画图 3：高优先级用户有效覆盖率
    plot_metric_curve(
        summary=summary,
        metric_column="avg_high_priority_effective_coverage_ratio",
        ylabel="平均高优先级用户有效覆盖率 / %",
        title="不同最低速率门限下的高优先级用户有效覆盖率对比",
        save_path=results_dir / "rate_threshold_high_priority_coverage.png"
    )


if __name__ == "__main__":
    main()