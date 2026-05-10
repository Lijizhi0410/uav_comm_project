import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.models.user_model import UserModel, UserModelConfig
from src.models.uav_model import UAVConfig
from src.models.channel_model import ChannelModel, ChannelConfig
from src.models.energy_model import EnergyModel, EnergyConfig
from src.algorithms.kmeans_deployment import (
    StandardKMeansDeployment,
    WeightedKMeansDeployment
)


def print_energy_result(title, deployment_positions, channel_result, energy_result):
    """
    打印部署、通信覆盖和能耗结果。
    """

    print(f"\n========== {title} ==========")

    print("无人机部署位置：")
    print(deployment_positions)

    print("\n通信覆盖结果：")
    print("有效覆盖用户数:", channel_result["num_effective_covered"])
    print("有效覆盖率: {:.2f}%".format(
        channel_result["effective_coverage_ratio"] * 100
    ))
    print("平均用户速率: {:.2f} Mbps".format(
        channel_result["average_rate_bps"] / 1.0e6
    ))
    print("平均 SNR: {:.2f} dB".format(
        channel_result["average_snr_db"]
    ))

    print("\n各无人机服务用户数：")
    for i, count in enumerate(channel_result["users_per_uav"]):
        print(f"UAV {i + 1}: {count} 人")

    print("\n能耗结果：")
    for i in range(len(energy_result["total_energy"])):
        print(f"\nUAV {i + 1}:")
        print("  飞行距离: {:.2f} m".format(
            energy_result["flight_distances"][i]
        ))
        print("  水平飞行能耗: {:.2f} J".format(
            energy_result["flight_energy"][i]
        ))
        print("  垂直爬升能耗: {:.2f} J".format(
            energy_result["vertical_energy"][i]
        ))
        print("  悬停能耗: {:.2f} J".format(
            energy_result["hover_energy"][i]
        ))
        print("  通信能耗: {:.2f} J".format(
            energy_result["communication_energy"][i]
        ))
        print("  总能耗: {:.2f} J".format(
            energy_result["total_energy"][i]
        ))
        print("  剩余能量: {:.2f} J".format(
            energy_result["remaining_energy"][i]
        ))

    print("\n集群总能耗: {:.2f} J".format(
        energy_result["total_cluster_energy"]
    ))
    print("平均单机能耗: {:.2f} J".format(
        energy_result["average_energy"]
    ))
    print("能量均衡指数: {:.4f}".format(
        energy_result["energy_balance_index"]
    ))

    print("=================================")


def main():
    # 1. 生成用户分布
    user_config = UserModelConfig(
        area_size=1000.0,
        num_users=100,
        hotspot_ratio=0.6,
        hotspot_std=80.0,
        random_seed=42,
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

    # 3. 假设 3 架无人机的出发位置
    # 可以理解为灾区边缘的临时起飞点或通信保障车附近位置
    initial_uav_positions = np.array([
        [100.0, 100.0],
        [500.0, 100.0],
        [900.0, 100.0]
    ])

    # 4. 信道模型参数
    # 这里采用前面建议的 12 Mbps 作为默认最低速率门限
    channel_config = ChannelConfig(
        carrier_frequency_hz=2.0e9,
        bandwidth_hz=1.0e6,
        transmit_power_dbm=25.0,
        noise_figure_db=5.0,
        min_rate_bps=12.0e6,
        default_altitude=uav_config.altitude
    )

    channel_model = ChannelModel(channel_config)

    # 5. 能耗模型参数
    communication_power_w = EnergyModel.dbm_to_watt(
        channel_config.transmit_power_dbm
    )

    energy_config = EnergyConfig(
        initial_energy_j=30000.0,
        flight_energy_per_meter_j=6.0,
        vertical_energy_per_meter_j=10.0,
        hover_power_w=120.0,
        service_time_s=60.0,
        communication_power_w=communication_power_w,
        altitude_m=uav_config.altitude
    )

    energy_model = EnergyModel(energy_config)

    # 6. 标准 K-means 部署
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

    standard_energy_result = energy_model.calculate_total_energy(
        initial_positions=initial_uav_positions,
        target_positions=standard_positions,
        users_per_uav=standard_channel_result["users_per_uav"]
    )

    # 7. 改进加权 K-means 部署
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

    weighted_energy_result = energy_model.calculate_total_energy(
        initial_positions=initial_uav_positions,
        target_positions=weighted_positions,
        users_per_uav=weighted_channel_result["users_per_uav"]
    )

    # 8. 打印结果
    print_energy_result(
        title="标准 K-means 部署能耗结果",
        deployment_positions=standard_positions,
        channel_result=standard_channel_result,
        energy_result=standard_energy_result
    )

    print_energy_result(
        title="改进加权 K-means 部署能耗结果",
        deployment_positions=weighted_positions,
        channel_result=weighted_channel_result,
        energy_result=weighted_energy_result
    )

    # 9. 输出对比结果
    print("\n========== 能耗对比结果 ==========")

    standard_total_energy = standard_energy_result["total_cluster_energy"]
    weighted_total_energy = weighted_energy_result["total_cluster_energy"]

    print("标准 K-means 集群总能耗: {:.2f} J".format(
        standard_total_energy
    ))
    print("改进加权 K-means 集群总能耗: {:.2f} J".format(
        weighted_total_energy
    ))
    print("集群总能耗变化: {:.2f} J".format(
        weighted_total_energy - standard_total_energy
    ))

    print("\n标准 K-means 能量均衡指数: {:.4f}".format(
        standard_energy_result["energy_balance_index"]
    ))
    print("改进加权 K-means 能量均衡指数: {:.4f}".format(
        weighted_energy_result["energy_balance_index"]
    ))
    print("能量均衡指数变化: {:.4f}".format(
        weighted_energy_result["energy_balance_index"]
        - standard_energy_result["energy_balance_index"]
    ))

    print("\n标准 K-means 有效覆盖率: {:.2f}%".format(
        standard_channel_result["effective_coverage_ratio"] * 100
    ))
    print("改进加权 K-means 有效覆盖率: {:.2f}%".format(
        weighted_channel_result["effective_coverage_ratio"] * 100
    ))

    print("=================================")


if __name__ == "__main__":
    main()