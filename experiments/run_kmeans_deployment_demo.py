import sys
from pathlib import Path

# 获取项目根目录，并加入 Python 搜索路径
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.models.user_model import UserModel, UserModelConfig
from src.models.uav_model import UAVModel, UAVConfig
from src.models.coverage_model import CoverageModel
from src.algorithms.kmeans_deployment import StandardKMeansDeployment
from src.utils.plot_utils import plot_uav_coverage


def print_coverage_result(title, coverage_result):
    """
    打印覆盖结果
    """
    print(f"\n========== {title} ==========")
    print("用户总数:", coverage_result["num_users"])
    print("覆盖用户数:", coverage_result["num_covered_users"])
    print("覆盖率: {:.2f}%".format(coverage_result["coverage_ratio"] * 100))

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

    # 2. 设置无人机参数
    uav_config = UAVConfig(
        num_uavs=3,
        altitude=100.0,
        coverage_radius=250.0,
        area_size=1000.0
    )

    # 3. 构建覆盖模型
    coverage_model = CoverageModel(
        coverage_radius=uav_config.coverage_radius
    )

    # 4. 固定部署方式，作为对比基准 1
    uav_model = UAVModel(uav_config)
    fixed_uav_positions = uav_model.get_fixed_initial_positions()

    fixed_coverage_result = coverage_model.calculate_coverage(
        user_positions=user_positions,
        uav_positions=fixed_uav_positions
    )

    print("固定部署无人机位置：")
    print(fixed_uav_positions)

    print_coverage_result(
        title="固定部署覆盖结果",
        coverage_result=fixed_coverage_result
    )

    # 5. 标准 K-means 部署方式
    kmeans_deployment = StandardKMeansDeployment(
        num_uavs=uav_config.num_uavs,
        random_state=42
    )

    kmeans_uav_positions, labels, inertia = kmeans_deployment.deploy(
        user_positions=user_positions
    )

    cluster_counts = kmeans_deployment.calculate_cluster_counts(
        labels=labels,
        num_uavs=uav_config.num_uavs
    )

    kmeans_coverage_result = coverage_model.calculate_coverage(
        user_positions=user_positions,
        uav_positions=kmeans_uav_positions
    )

    print("\n标准 K-means 部署无人机位置：")
    print(kmeans_uav_positions)

    print("K-means 聚类误差 inertia:", inertia)

    for i, count in enumerate(cluster_counts):
        print(f"第 {i + 1} 个聚类中的用户数量: {count}")

    print_coverage_result(
        title="标准 K-means 部署覆盖结果",
        coverage_result=kmeans_coverage_result
    )

    # 6. 对比固定部署与 K-means 部署
    fixed_ratio = fixed_coverage_result["coverage_ratio"] * 100
    kmeans_ratio = kmeans_coverage_result["coverage_ratio"] * 100
    improvement = kmeans_ratio - fixed_ratio

    print("\n========== 覆盖率对比 ==========")
    print("固定部署覆盖率: {:.2f}%".format(fixed_ratio))
    print("标准 K-means 覆盖率: {:.2f}%".format(kmeans_ratio))
    print("覆盖率提升: {:.2f}%".format(improvement))
    print("=================================")

    # 7. 绘制 K-means 部署覆盖图
    save_path = PROJECT_ROOT / "results" / "kmeans_initial_coverage.png"

    plot_uav_coverage(
        user_positions=user_positions,
        user_weights=user_weights,
        uav_positions=kmeans_uav_positions,
        coverage_radius=uav_config.coverage_radius,
        covered_by_any_uav=kmeans_coverage_result["covered_by_any_uav"],
        area_size=user_config.area_size,
        save_path=save_path
    )


if __name__ == "__main__":
    main()