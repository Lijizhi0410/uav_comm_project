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