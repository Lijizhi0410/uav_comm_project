import sys
from pathlib import Path

# 获取项目根目录，并加入 Python 搜索路径
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.models.user_model import UserModel, UserModelConfig
from src.models.uav_model import UAVModel, UAVConfig
from src.models.coverage_model import CoverageModel
from src.utils.plot_utils import plot_uav_coverage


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

    # 2. 生成无人机初始位置
    uav_config = UAVConfig(
        num_uavs=3,
        altitude=100.0,
        coverage_radius=250.0,
        area_size=1000.0
    )

    uav_model = UAVModel(uav_config)
    uav_positions_2d = uav_model.get_fixed_initial_positions()
    uav_positions_3d = uav_model.get_uav_positions_3d(uav_positions_2d)

    print("无人机二维位置：")
    print(uav_positions_2d)

    print("无人机三维位置：")
    print(uav_positions_3d)

    # 3. 计算覆盖情况
    coverage_model = CoverageModel(
        coverage_radius=uav_config.coverage_radius
    )

    coverage_result = coverage_model.calculate_coverage(
        user_positions=user_positions,
        uav_positions=uav_positions_2d
    )

    # 4. 输出覆盖结果
    print("\n========== 覆盖计算结果 ==========")
    print("用户总数:", coverage_result["num_users"])
    print("覆盖用户数:", coverage_result["num_covered_users"])
    print("覆盖率: {:.2f}%".format(coverage_result["coverage_ratio"] * 100))

    for i, count in enumerate(coverage_result["users_per_uav"]):
        print(f"UAV {i + 1} 覆盖用户数: {count}")

    print("=================================\n")

    # 5. 绘制覆盖结果图
    save_path = PROJECT_ROOT / "results" / "uav_initial_coverage.png"

    plot_uav_coverage(
        user_positions=user_positions,
        user_weights=user_weights,
        uav_positions=uav_positions_2d,
        coverage_radius=uav_config.coverage_radius,
        covered_by_any_uav=coverage_result["covered_by_any_uav"],
        area_size=user_config.area_size,
        save_path=save_path
    )


if __name__ == "__main__":
    main()