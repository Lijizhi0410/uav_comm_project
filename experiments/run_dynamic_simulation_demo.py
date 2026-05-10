import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.models.user_model import UserModel, UserModelConfig
from src.models.mobility_model import UserMobilityModel, MobilityConfig
from src.models.uav_model import UAVConfig
from src.models.channel_model import ChannelModel, ChannelConfig
from src.models.energy_model import EnergyModel, EnergyConfig
from src.algorithms.kmeans_deployment import WeightedKMeansDeployment
from src.utils.plot_utils import plot_dynamic_coverage_curve


def calculate_weighted_effective_coverage_ratio(effective_covered, user_weights):
    """
    计算加权有效覆盖率。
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
    """
    effective_covered = np.asarray(effective_covered)
    user_weights = np.asarray(user_weights)

    high_priority_mask = user_weights >= threshold

    if np.sum(high_priority_mask) == 0:
        return np.nan

    return np.sum(effective_covered & high_priority_mask) / np.sum(high_priority_mask)


def main():
    # =========================
    # 1. 基础参数
    # =========================
    num_steps = 30

    # 用户模型参数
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

    # 用户移动模型参数
    mobility_config = MobilityConfig(
        area_size=user_config.area_size,
        mean_step_length=5.0,
        std_step_length=2.0,
        random_seed=2026,
        keep_inside_area=True
    )

    mobility_model = UserMobilityModel(mobility_config)

    # 无人机参数
    uav_config = UAVConfig(
        num_uavs=3,
        altitude=100.0,
        coverage_radius=250.0,
        area_size=1000.0
    )

    # 假设无人机从灾区边缘通信保障点起飞
    initial_uav_positions = np.array([
        [100.0, 100.0],
        [500.0, 100.0],
        [900.0, 100.0]
    ])

    # 信道参数
    channel_config = ChannelConfig(
        carrier_frequency_hz=2.0e9,
        bandwidth_hz=1.0e6,
        transmit_power_dbm=25.0,
        noise_figure_db=5.0,
        min_rate_bps=12.0e6,
        default_altitude=uav_config.altitude
    )

    channel_model = ChannelModel(channel_config)

    # 能耗参数
    communication_power_w = EnergyModel.dbm_to_watt(
        channel_config.transmit_power_dbm
    )

    # 动态仿真中每个时间步按 10 秒计算运行能耗
    energy_config = EnergyConfig(
        initial_energy_j=60000.0,
        flight_energy_per_meter_j=6.0,
        vertical_energy_per_meter_j=10.0,
        hover_power_w=120.0,
        service_time_s=10.0,
        communication_power_w=communication_power_w,
        altitude_m=uav_config.altitude
    )

    energy_model = EnergyModel(energy_config)

    # =========================
    # 2. 初始部署：改进加权 K-means
    # =========================
    weighted_kmeans = WeightedKMeansDeployment(
        num_uavs=uav_config.num_uavs,
        max_iter=100,
        tol=1e-4,
        random_state=42
    )

    uav_positions, _, _ = weighted_kmeans.deploy(
        user_positions=user_positions,
        user_weights=user_weights
    )

    print("========== 动态仿真初始信息 ==========")
    print("无人机初始部署位置：")
    print(uav_positions)
    print("仿真时间步数:", num_steps)
    print("最低速率门限: {:.2f} Mbps".format(channel_config.min_rate_bps / 1.0e6))
    print("用户平均单步移动距离: {:.2f} m".format(mobility_config.mean_step_length))
    print("====================================")

    # =========================
    # 3. 计算一次性部署能耗
    # =========================
    flight_energy, flight_distances = energy_model.calculate_flight_energy(
        initial_positions=initial_uav_positions,
        target_positions=uav_positions
    )

    vertical_energy = energy_model.calculate_vertical_energy(
        num_uavs=uav_config.num_uavs
    )

    deployment_energy_per_uav = flight_energy + vertical_energy
    deployment_energy_total = np.sum(deployment_energy_per_uav)

    # 当前剩余能量
    remaining_energy = (
        np.full(uav_config.num_uavs, energy_config.initial_energy_j)
        - deployment_energy_per_uav
    )

    cumulative_energy = deployment_energy_total

    print("\n========== 部署阶段能耗 ==========")
    for i in range(uav_config.num_uavs):
        print(f"UAV {i + 1}:")
        print("  飞行距离: {:.2f} m".format(flight_distances[i]))
        print("  飞行能耗: {:.2f} J".format(flight_energy[i]))
        print("  垂直爬升能耗: {:.2f} J".format(vertical_energy[i]))
        print("  部署阶段总能耗: {:.2f} J".format(deployment_energy_per_uav[i]))
        print("  部署后剩余能量: {:.2f} J".format(remaining_energy[i]))
    print("部署阶段集群总能耗: {:.2f} J".format(deployment_energy_total))
    print("================================")

    # =========================
    # 4. 动态仿真循环
    # =========================
    records = []

    time_history = []
    effective_coverage_history = []
    weighted_effective_coverage_history = []
    high_priority_coverage_history = []
    average_rate_history = []
    cumulative_energy_history = []

    current_user_positions = user_positions.copy()

    for t in range(num_steps + 1):
        # t=0 使用初始位置；t>0 用户移动一次
        if t > 0:
            current_user_positions, _, _ = mobility_model.step(
                current_user_positions
            )

        channel_result = channel_model.calculate_effective_coverage(
            user_positions=current_user_positions,
            uav_positions=uav_positions
        )

        effective_coverage_ratio = channel_result["effective_coverage_ratio"]

        weighted_effective_coverage_ratio = calculate_weighted_effective_coverage_ratio(
            effective_covered=channel_result["effective_covered"],
            user_weights=user_weights
        )

        high_priority_effective_coverage_ratio = calculate_high_priority_effective_coverage_ratio(
            effective_covered=channel_result["effective_covered"],
            user_weights=user_weights,
            threshold=1.6
        )

        if t == 0:
            # t=0 只作为初始状态观测，不扣除运行能耗
            step_energy_per_uav = np.zeros(uav_config.num_uavs)
            step_energy_total = 0.0
        else:
            # t=1 之后，每个时间步扣除悬停能耗和通信能耗
            operation_energy_result = energy_model.calculate_operation_energy(
                users_per_uav=channel_result["users_per_uav"]
            )

            step_energy_per_uav = operation_energy_result["operation_energy"]
            step_energy_total = operation_energy_result["total_operation_energy"]

            remaining_energy = remaining_energy - step_energy_per_uav
            remaining_energy = np.maximum(remaining_energy, 0.0)

            cumulative_energy += step_energy_total

        energy_balance_index = energy_model.calculate_energy_balance_index(
            remaining_energy=remaining_energy
        )

        time_history.append(t)
        effective_coverage_history.append(effective_coverage_ratio)
        weighted_effective_coverage_history.append(weighted_effective_coverage_ratio)
        high_priority_coverage_history.append(high_priority_effective_coverage_ratio)
        average_rate_history.append(channel_result["average_rate_bps"] / 1.0e6)
        cumulative_energy_history.append(cumulative_energy)

        records.append({
            "time_step": t,
            "num_effective_covered": channel_result["num_effective_covered"],
            "effective_coverage_ratio": effective_coverage_ratio,
            "weighted_effective_coverage_ratio": weighted_effective_coverage_ratio,
            "high_priority_effective_coverage_ratio": high_priority_effective_coverage_ratio,
            "average_rate_mbps": channel_result["average_rate_bps"] / 1.0e6,
            "min_rate_mbps": channel_result["min_rate_bps"] / 1.0e6,
            "average_snr_db": channel_result["average_snr_db"],
            "uav1_users": channel_result["users_per_uav"][0],
            "uav2_users": channel_result["users_per_uav"][1],
            "uav3_users": channel_result["users_per_uav"][2],
            "step_energy_total_j": step_energy_total,
            "cumulative_energy_j": cumulative_energy,
            "uav1_remaining_energy_j": remaining_energy[0],
            "uav2_remaining_energy_j": remaining_energy[1],
            "uav3_remaining_energy_j": remaining_energy[2],
            "energy_balance_index": energy_balance_index
        })

        print(
            "t={:02d} | 有效覆盖率={:.2f}% | 加权有效覆盖率={:.2f}% | "
            "高优先级覆盖率={:.2f}% | 平均速率={:.2f} Mbps | 累计能耗={:.2f} J".format(
                t,
                effective_coverage_ratio * 100,
                weighted_effective_coverage_ratio * 100,
                high_priority_effective_coverage_ratio * 100,
                channel_result["average_rate_bps"] / 1.0e6,
                cumulative_energy
            )
        )

    # =========================
    # 5. 保存结果与绘图
    # =========================
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(records)

    result_path = results_dir / "dynamic_simulation_results.csv"
    df.to_csv(result_path, index=False, encoding="utf-8-sig")
    print(f"\n动态仿真结果已保存到: {result_path}")

    figure_path = results_dir / "dynamic_coverage_curve.png"

    plot_dynamic_coverage_curve(
        time_steps=time_history,
        effective_coverage_history=effective_coverage_history,
        weighted_effective_coverage_history=weighted_effective_coverage_history,
        high_priority_coverage_history=high_priority_coverage_history,
        save_path=figure_path
    )

    # =========================
    # 6. 输出汇总结果
    # =========================
    print("\n========== 动态仿真汇总结果 ==========")
    print("平均有效覆盖率: {:.2f}%".format(
        np.mean(effective_coverage_history) * 100
    ))
    print("平均加权有效覆盖率: {:.2f}%".format(
        np.mean(weighted_effective_coverage_history) * 100
    ))
    print("平均高优先级用户有效覆盖率: {:.2f}%".format(
        np.mean(high_priority_coverage_history) * 100
    ))
    print("平均用户速率: {:.2f} Mbps".format(
        np.mean(average_rate_history)
    ))
    print("最终累计能耗: {:.2f} J".format(
        cumulative_energy_history[-1]
    ))
    print("最终能量均衡指数: {:.4f}".format(
        records[-1]["energy_balance_index"]
    ))
    print("最终剩余能量:")
    print("  UAV1: {:.2f} J".format(records[-1]["uav1_remaining_energy_j"]))
    print("  UAV2: {:.2f} J".format(records[-1]["uav2_remaining_energy_j"]))
    print("  UAV3: {:.2f} J".format(records[-1]["uav3_remaining_energy_j"]))
    print("====================================")


if __name__ == "__main__":
    main()