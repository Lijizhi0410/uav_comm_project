from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_user_distribution(positions, weights, area_size, save_path=None):
    """
    绘制灾区用户初始分布图

    参数：
        positions: 用户坐标，shape = (num_users, 2)
        weights: 用户权重，shape = (num_users, )
        area_size: 灾区边长
        save_path: 图片保存路径
    """

    # 尽量解决中文显示问题
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    positions = np.asarray(positions)
    weights = np.asarray(weights)

    plt.figure(figsize=(8, 7))

    scatter = plt.scatter(
        positions[:, 0],
        positions[:, 1],
        c=weights,
        s=45 + weights * 20,
        alpha=0.8
    )

    plt.colorbar(scatter, label="用户覆盖权重")

    plt.xlim(0, area_size)
    plt.ylim(0, area_size)

    plt.xlabel("X 坐标 / m")
    plt.ylabel("Y 坐标 / m")
    plt.title("灾区用户初始分布图")

    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"图片已保存到: {save_path}")

    plt.show()
""""""
from matplotlib.patches import Circle


def plot_uav_coverage(
        user_positions,
        user_weights,
        uav_positions,
        coverage_radius,
        covered_by_any_uav,
        area_size,
        save_path=None
):
    """
    绘制无人机初始部署覆盖效果图

    参数：
        user_positions: 用户坐标，shape = (num_users, 2)
        user_weights: 用户权重，shape = (num_users,)
        uav_positions: 无人机坐标，shape = (num_uavs, 2)
        coverage_radius: 覆盖半径
        covered_by_any_uav: 每个用户是否被覆盖
        area_size: 灾区边长
        save_path: 图片保存路径
    """

    from pathlib import Path
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    user_positions = np.asarray(user_positions)
    user_weights = np.asarray(user_weights)
    uav_positions = np.asarray(uav_positions)
    covered_by_any_uav = np.asarray(covered_by_any_uav)

    plt.figure(figsize=(8, 7))
    ax = plt.gca()

    # 未覆盖用户
    uncovered_positions = user_positions[~covered_by_any_uav]
    plt.scatter(
        uncovered_positions[:, 0],
        uncovered_positions[:, 1],
        marker="x",
        s=60,
        label="未覆盖用户"
    )

    # 已覆盖用户
    covered_positions = user_positions[covered_by_any_uav]
    covered_weights = user_weights[covered_by_any_uav]

    scatter = plt.scatter(
        covered_positions[:, 0],
        covered_positions[:, 1],
        c=covered_weights,
        s=45 + covered_weights * 20,
        alpha=0.8,
        label="已覆盖用户"
    )

    plt.colorbar(scatter, label="用户覆盖权重")

    # 绘制无人机位置和覆盖圆
    for i, pos in enumerate(uav_positions):
        x, y = pos

        circle = Circle(
            xy=(x, y),
            radius=coverage_radius,
            fill=False,
            linestyle="--",
            linewidth=2,
            alpha=0.8
        )
        ax.add_patch(circle)

        plt.scatter(
            x,
            y,
            marker="^",
            s=180,
            label=f"UAV {i + 1}" if i == 0 else None
        )

        plt.text(
            x + 10,
            y + 10,
            f"UAV{i + 1}",
            fontsize=11
        )

    plt.xlim(0, area_size)
    plt.ylim(0, area_size)
    plt.xlabel("X 坐标 / m")
    plt.ylabel("Y 坐标 / m")
    plt.title("无人机初始部署覆盖结果图")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"图片已保存到: {save_path}")

    plt.show()
""""""
def plot_channel_coverage(
        user_positions,
        user_weights,
        uav_positions,
        effective_covered,
        best_rate_bps,
        area_size,
        save_path=None
):
    """
    绘制基于通信速率门限的有效覆盖结果图。
    """

    from pathlib import Path
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    user_positions = np.asarray(user_positions)
    user_weights = np.asarray(user_weights)
    uav_positions = np.asarray(uav_positions)
    effective_covered = np.asarray(effective_covered)
    best_rate_mbps = np.asarray(best_rate_bps) / 1.0e6

    plt.figure(figsize=(8, 7))

    # 未有效覆盖用户
    uncovered_positions = user_positions[~effective_covered]
    plt.scatter(
        uncovered_positions[:, 0],
        uncovered_positions[:, 1],
        marker="x",
        s=65,
        label="未满足速率门限用户"
    )

    # 有效覆盖用户，用速率大小着色
    covered_positions = user_positions[effective_covered]
    covered_rates = best_rate_mbps[effective_covered]

    scatter = plt.scatter(
        covered_positions[:, 0],
        covered_positions[:, 1],
        c=covered_rates,
        s=45 + user_weights[effective_covered] * 20,
        alpha=0.85,
        label="有效覆盖用户"
    )

    plt.colorbar(scatter, label="用户最大可达速率 / Mbps")

    # 无人机位置
    for i, pos in enumerate(uav_positions):
        x, y = pos[:2]

        plt.scatter(
            x,
            y,
            marker="^",
            s=180,
            label=f"UAV {i + 1}" if i == 0 else None
        )

        plt.text(
            x + 10,
            y + 10,
            f"UAV{i + 1}",
            fontsize=11
        )

    plt.xlim(0, area_size)
    plt.ylim(0, area_size)
    plt.xlabel("X 坐标 / m")
    plt.ylabel("Y 坐标 / m")
    plt.title("基于速率门限的无人机有效通信覆盖图")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"通信覆盖图已保存到: {save_path}")

    plt.show()

""""""
""""""
def plot_user_mobility_trajectory(
        trajectory,
        user_weights,
        area_size,
        save_path=None,
        max_trajectories=30
):
    """
    绘制用户移动轨迹图。

    参数：
        trajectory: 用户轨迹，shape = (num_steps + 1, num_users, 2)
        user_weights: 用户权重，shape = (num_users,)
        area_size: 灾区边长
        save_path: 图片保存路径
        max_trajectories: 最多绘制多少条用户轨迹，避免图太乱
    """

    from pathlib import Path
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    trajectory = np.asarray(trajectory)
    user_weights = np.asarray(user_weights)

    initial_positions = trajectory[0]
    final_positions = trajectory[-1]

    num_users = initial_positions.shape[0]
    draw_num = min(max_trajectories, num_users)

    plt.figure(figsize=(8, 7))

    # 绘制部分用户轨迹，避免过于拥挤
    for i in range(draw_num):
        plt.plot(
            trajectory[:, i, 0],
            trajectory[:, i, 1],
            linewidth=1,
            alpha=0.5
        )

    # 初始位置
    plt.scatter(
        initial_positions[:, 0],
        initial_positions[:, 1],
        marker="o",
        s=35,
        alpha=0.6,
        label="初始用户位置"
    )

    # 最终位置
    scatter = plt.scatter(
        final_positions[:, 0],
        final_positions[:, 1],
        c=user_weights,
        marker="x",
        s=55,
        label="最终用户位置"
    )

    plt.colorbar(scatter, label="用户覆盖权重")

    plt.xlim(0, area_size)
    plt.ylim(0, area_size)
    plt.xlabel("X 坐标 / m")
    plt.ylabel("Y 坐标 / m")
    plt.title("灾区用户随机移动轨迹图")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"用户移动轨迹图已保存到: {save_path}")

    plt.show()

def plot_dynamic_coverage_curve(
        time_steps,
        effective_coverage_history,
        weighted_effective_coverage_history,
        high_priority_coverage_history,
        save_path=None
):
    """
    绘制动态仿真过程中覆盖率随时间变化曲线。
    """

    from pathlib import Path
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    time_steps = np.asarray(time_steps)

    plt.figure(figsize=(9, 6))

    plt.plot(
        time_steps,
        np.asarray(effective_coverage_history) * 100,
        marker="o",
        linewidth=2,
        label="有效覆盖率"
    )

    plt.plot(
        time_steps,
        np.asarray(weighted_effective_coverage_history) * 100,
        marker="s",
        linewidth=2,
        label="加权有效覆盖率"
    )

    plt.plot(
        time_steps,
        np.asarray(high_priority_coverage_history) * 100,
        marker="^",
        linewidth=2,
        label="高优先级用户有效覆盖率"
    )

    plt.xlabel("时间步")
    plt.ylabel("覆盖率 / %")
    plt.title("动态用户移动场景下的通信覆盖率变化曲线")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"动态覆盖率曲线已保存到: {save_path}")

    plt.show()