import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.models.user_model import UserModel, UserModelConfig
from src.models.uav_model import UAVConfig
from src.models.channel_model import ChannelModel, ChannelConfig
from src.algorithms.kmeans_deployment import (
    StandardKMeansDeployment,
    WeightedKMeansDeployment
)
from src.utils.plot_utils import plot_channel_coverage


def calculate_weighted_effective_coverage_ratio(effective_covered, user_weights):
    """
    计算加权有效覆盖率。
    """

    effective_covered = np.asarray(effective_covered)
    user_weights = np.asarray(user_weights)

    covered_weight = np.sum(user_weights[effective_covered])
    total_weight = np.sum(user_weights)

    return covered_weight / total_weight


def calculate_high_priority_effective_coverage_ratio(effective_covered, user_weights, threshold=1.6):
    """
    计算高优先级用户有效覆盖率。
    """

    effective_covered = np.asarray(effective_covered)
    user_weights = np.asarray(user_weights)

    high_priority_mask = user_weights >= threshold

    if np.sum(high_priority_mask) == 0:
        return np.nan

    return np.sum(effective_covered & high_priority_mask) / np.sum(high_priority_mask)


def print_channel_result(title, positions, result, user_weights):
    """
    打印通信覆盖结果。
    """

    weighted_effective_ratio = calculate_weighted_effective_coverage_ratio(
        effective_covered=result["effective_covered"],
        user_weights=user_weights
    )

    high_priority_effective_ratio = calculate_high_priority_effective_coverage_ratio(
        effective_covered=result["effective_covered"],
        user_weights=user_weights,
        threshold=1.6
    )

    print(f"\n========== {title} ==========")
    print("无人机部署位置：")
    print(positions)



    print("\n用户总数:", result["num_users"])
    print("有效覆盖用户数:", result["num_effective_covered"])
    print("有效覆盖率: {:.2f}%".format(result["effective_coverage_ratio"] * 100))
    print("加权有效覆盖率: {:.2f}%".format(weighted_effective_ratio * 100))
    print("高优先级用户有效覆盖率: {:.2f}%".format(high_priority_effective_ratio * 100))

    print("平均用户速率: {:.2f} Mbps".format(result["average_rate_bps"] / 1.0e6))
    print("最低用户速率: {:.2f} Mbps".format(result["min_rate_bps"] / 1.0e6))
    print("平均 SNR: {:.2f} dB".format(result["average_snr_db"]))

    for i, count in enumerate(result["users_per_uav"]):
        print(f"UAV {i + 1} 有效服务用户数: {count}")

    print("=================================")

    return weighted_effective_ratio, high_priority_effective_ratio


def main():
    # 1. 生成用户分布
    user_config = UserModelConfig(
        area_size=1000.0,
        num_users=100,
        hotspot_ratio=0.6,
        hotspot_std=80.0,
        random_seed=42,

        # 这里采用中度权重，作为后续默认参数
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

    # 3. 信道参数
    channel_config = ChannelConfig(
        carrier_frequency_hz=2.0e9,
        bandwidth_hz=1.0e6,
        transmit_power_dbm=25.0,
        noise_figure_db=5.0,
        min_rate_bps=10.0e6,
        default_altitude=uav_config.altitude
    )

    channel_model = ChannelModel(channel_config)

    # 4. 标准 K-means 部署
    standard_kmeans = StandardKMeansDeployment(
        num_uavs=uav_config.num_uavs,
        random_state=42
    )

    standard_positions, _, _ = standard_kmeans.deploy(
        user_positions=user_positions
    )

    standard_channel_result = channel_model.calculate_effective_coverage(
        user_positions=user_positions,
        uav_positions=standard_positions
    )

    # 5. 改进加权 K-means 部署
    weighted_kmeans = WeightedKMeansDeployment(
        num_uavs=uav_config.num_uavs,
        max_iter=100,
        tol=1e-4,
        random_state=42
    )

    weighted_positions, _, _ = weighted_kmeans.deploy(
        user_positions=user_positions,
        user_weights=user_weights
    )

    weighted_channel_result = channel_model.calculate_effective_coverage(
        user_positions=user_positions,
        uav_positions=weighted_positions
    )

    # 6. 打印结果
    standard_weighted_ratio, standard_high_priority_ratio = print_channel_result(
        title="标准 K-means 通信覆盖结果",
        positions=standard_positions,
        result=standard_channel_result,
        user_weights=user_weights
    )

    weighted_weighted_ratio, weighted_high_priority_ratio = print_channel_result(
        title="改进加权 K-means 通信覆盖结果",
        positions=weighted_positions,
        result=weighted_channel_result,
        user_weights=user_weights
    )

    # 7. 输出对比

    print("\n标准 K-means 无人机位置：")
    print(standard_positions)

    print("\n加权 K-means 无人机位置：")
    print(weighted_positions)

    position_diff = np.linalg.norm(standard_positions - weighted_positions, axis=1)
    print("\n两种算法对应无人机位置差异 / m：")
    print(position_diff)

    print("\n标准 K-means 用户速率分位数 / Mbps：")
    print(np.percentile(standard_channel_result["best_rate_bps"] / 1e6, [0, 10, 25, 50, 75, 90, 100]))

    print("\n加权 K-means 用户速率分位数 / Mbps：")
    print(np.percentile(weighted_channel_result["best_rate_bps"] / 1e6, [0, 10, 25, 50, 75, 90, 100]))

    print("\n========== 通信覆盖性能对比 ==========")
    print("标准 K-means 有效覆盖率: {:.2f}%".format(
        standard_channel_result["effective_coverage_ratio"] * 100
    ))
    print("加权 K-means 有效覆盖率: {:.2f}%".format(
        weighted_channel_result["effective_coverage_ratio"] * 100
    ))
    print("有效覆盖率变化: {:.2f}%".format(
        (weighted_channel_result["effective_coverage_ratio"]
         - standard_channel_result["effective_coverage_ratio"]) * 100
    ))

    print("\n标准 K-means 加权有效覆盖率: {:.2f}%".format(
        standard_weighted_ratio * 100
    ))
    print("加权 K-means 加权有效覆盖率: {:.2f}%".format(
        weighted_weighted_ratio * 100
    ))
    print("加权有效覆盖率变化: {:.2f}%".format(
        (weighted_weighted_ratio - standard_weighted_ratio) * 100
    ))

    print("\n标准 K-means 高优先级有效覆盖率: {:.2f}%".format(
        standard_high_priority_ratio * 100
    ))
    print("加权 K-means 高优先级有效覆盖率: {:.2f}%".format(
        weighted_high_priority_ratio * 100
    ))
    print("高优先级有效覆盖率变化: {:.2f}%".format(
        (weighted_high_priority_ratio - standard_high_priority_ratio) * 100
    ))

    print("=====================================")

    # 8. 绘制加权 K-means 的通信覆盖图
    save_path = PROJECT_ROOT / "results" / "weighted_kmeans_channel_coverage.png"

    plot_channel_coverage(
        user_positions=user_positions,
        user_weights=user_weights,
        uav_positions=weighted_positions,
        effective_covered=weighted_channel_result["effective_covered"],
        best_rate_bps=weighted_channel_result["best_rate_bps"],
        area_size=user_config.area_size,
        save_path=save_path
    )


if __name__ == "__main__":
    main()