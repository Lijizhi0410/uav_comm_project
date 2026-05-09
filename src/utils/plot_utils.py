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