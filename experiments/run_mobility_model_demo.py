import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.models.user_model import UserModel, UserModelConfig
from src.models.mobility_model import UserMobilityModel, MobilityConfig
from src.utils.plot_utils import plot_user_mobility_trajectory


def main():
    # 1. 生成初始用户分布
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
    initial_positions, user_weights = user_model.generate_users()

    # 2. 配置用户移动模型
    mobility_config = MobilityConfig(
        area_size=user_config.area_size,
        mean_step_length=5.0,
        std_step_length=2.0,
        random_seed=2026,
        keep_inside_area=True
    )

    mobility_model = UserMobilityModel(mobility_config)

    # 3. 连续模拟多个时间步
    num_steps = 20

    trajectory, step_length_history = mobility_model.simulate(
        initial_positions=initial_positions,
        num_steps=num_steps
    )

    # 4. 统计移动结果
    stats = mobility_model.calculate_mobility_statistics(
        trajectory=trajectory,
        step_length_history=step_length_history
    )

    print("========== 用户移动模型运行结果 ==========")
    print("用户数量:", stats["num_users"])
    print("模拟时间步数:", stats["num_steps"])
    print("平均单步移动距离: {:.2f} m".format(stats["average_step_length"]))
    print("最大单步移动距离: {:.2f} m".format(stats["max_step_length"]))
    print("最小单步移动距离: {:.2f} m".format(stats["min_step_length"]))
    print("平均累计位移: {:.2f} m".format(stats["average_total_displacement"]))
    print("最大累计位移: {:.2f} m".format(stats["max_total_displacement"]))
    print("最小累计位移: {:.2f} m".format(stats["min_total_displacement"]))
    print("轨迹数组形状:", trajectory.shape)
    print("========================================")

    # 5. 绘制用户移动轨迹图
    save_path = PROJECT_ROOT / "results" / "user_mobility_trajectory.png"

    plot_user_mobility_trajectory(
        trajectory=trajectory,
        user_weights=user_weights,
        area_size=user_config.area_size,
        save_path=save_path,
        max_trajectories=30
    )


if __name__ == "__main__":
    main()