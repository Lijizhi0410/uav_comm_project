import sys
from pathlib import Path

import numpy as np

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
from src.utils.plot_utils import plot_uav_coverage


def calculate_weighted_coverage_ratio(covered_by_any_uav, user_weights):
    """
    计算加权覆盖率

    普通覆盖率：
        被覆盖用户数量 / 总用户数量

    加权覆盖率：
        被覆盖用户权重之和 / 全部用户权重之和

    加权覆盖率更能体现高优先级用户是否被覆盖。
    """

    covered_by_any_uav = np.asarray(covered_by_any_uav)
    user_weights = np.asarray(user_weights)

    covered_weight = np.sum(user_weights[covered_by_any_uav])
    total_weight = np.sum(user_weights)

    return covered_weight / total_weight


def print_result(title, uav_positions, coverage_result, weighted_coverage_ratio):
    """
    打印部署结果和覆盖结果
    """

    print(f"\n========== {title} ==========")

    print("无人机部署位置：")
    print(uav_positions)

    print("\n用户总数:", coverage_result["num_users"])
    print("覆盖用户数:", coverage_result["num_covered_users"])
    print("普通覆盖率: {:.2f}%".format(coverage_result["coverage_ratio"] * 100))
    print("加权覆盖率: {:.2f}%".format(weighted_coverage_ratio * 100))

    for i, count in enumerate(coverage_result["users_per_uav"]):
        print(f"UAV {i + 1} 覆盖用户数: {count}")

    print("=================================")


def main():
    # 1. 生成用户分布
    user_config = UserModelConfig(
        area_size=1000.0,
        num_users=100,
        hotspot_ratio=0.6,
        hotspot_std=80.0,
        random_seed=42
    )

    user_model = UserModel(user_config)
    user_positions, user_weights = user_model.generate_users()

    print("用户数量:", user_positions.shape[0])
    print("平均用户权重:", user_weights.mean())
    print("最大用户权重:", user_weights.max())
    print("最小用户权重:", user_weights.min())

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

    # 3. 标准 K-means 部署
    standard_kmeans = StandardKMeansDeployment(
        num_uavs=uav_config.num_uavs,
        random_state=42
    )

    standard_positions, standard_labels, standard_inertia = standard_kmeans.deploy(
        user_positions=user_positions
    )

    standard_coverage_result = coverage_model.calculate_coverage(
        user_positions=user_positions,
        uav_positions=standard_positions
    )

    standard_weighted_ratio = calculate_weighted_coverage_ratio(
        covered_by_any_uav=standard_coverage_result["covered_by_any_uav"],
        user_weights=user_weights
    )

    standard_cluster_counts = standard_kmeans.calculate_cluster_counts(
        labels=standard_labels,
        num_uavs=uav_config.num_uavs
    )

    # 4. 改进加权 K-means 部署
    weighted_kmeans = WeightedKMeansDeployment(
        num_uavs=uav_config.num_uavs,
        max_iter=100,
        tol=1e-4,
        random_state=42
    )

    weighted_positions, weighted_labels, weighted_inertia = weighted_kmeans.deploy(
        user_positions=user_positions,
        user_weights=user_weights
    )

    weighted_coverage_result = coverage_model.calculate_coverage(
        user_positions=user_positions,
        uav_positions=weighted_positions
    )

    weighted_weighted_ratio = calculate_weighted_coverage_ratio(
        covered_by_any_uav=weighted_coverage_result["covered_by_any_uav"],
        user_weights=user_weights
    )

    weighted_cluster_counts = weighted_kmeans.calculate_cluster_counts(
        labels=weighted_labels,
        num_uavs=uav_config.num_uavs
    )

    weighted_cluster_weight_sums = weighted_kmeans.calculate_cluster_weight_sums(
        labels=weighted_labels,
        user_weights=user_weights,
        num_uavs=uav_config.num_uavs
    )

    # 5. 打印结果
    print_result(
        title="标准 K-means 部署结果",
        uav_positions=standard_positions,
        coverage_result=standard_coverage_result,
        weighted_coverage_ratio=standard_weighted_ratio
    )

    print("标准 K-means 聚类误差 inertia:", standard_inertia)

    for i, count in enumerate(standard_cluster_counts):
        print(f"标准 K-means 第 {i + 1} 个簇用户数量: {count}")

    print_result(
        title="改进加权 K-means 部署结果",
        uav_positions=weighted_positions,
        coverage_result=weighted_coverage_result,
        weighted_coverage_ratio=weighted_weighted_ratio
    )

    print("改进加权 K-means 加权聚类误差 weighted_inertia:", weighted_inertia)

    for i, count in enumerate(weighted_cluster_counts):
        print(f"加权 K-means 第 {i + 1} 个簇用户数量: {count}")

    for i, weight_sum in enumerate(weighted_cluster_weight_sums):
        print(f"加权 K-means 第 {i + 1} 个簇用户权重总和: {weight_sum:.2f}")

    # 6. 打印对比结果
    standard_ratio = standard_coverage_result["coverage_ratio"] * 100
    weighted_ratio = weighted_coverage_result["coverage_ratio"] * 100

    standard_weighted_percent = standard_weighted_ratio * 100
    weighted_weighted_percent = weighted_weighted_ratio * 100

    print("\n========== 标准 K-means 与改进加权 K-means 对比 ==========")
    print("标准 K-means 普通覆盖率: {:.2f}%".format(standard_ratio))
    print("加权 K-means 普通覆盖率: {:.2f}%".format(weighted_ratio))
    print("普通覆盖率变化: {:.2f}%".format(weighted_ratio - standard_ratio))

    print("\n标准 K-means 加权覆盖率: {:.2f}%".format(standard_weighted_percent))
    print("加权 K-means 加权覆盖率: {:.2f}%".format(weighted_weighted_percent))
    print("加权覆盖率变化: {:.2f}%".format(weighted_weighted_percent - standard_weighted_percent))
    print("=======================================================")

    # 7. 绘制改进加权 K-means 覆盖结果图
    save_path = PROJECT_ROOT / "results" / "weighted_kmeans_initial_coverage.png"

    plot_uav_coverage(
        user_positions=user_positions,
        user_weights=user_weights,
        uav_positions=weighted_positions,
        coverage_radius=uav_config.coverage_radius,
        covered_by_any_uav=weighted_coverage_result["covered_by_any_uav"],
        area_size=user_config.area_size,
        save_path=save_path
    )


if __name__ == "__main__":
    main()