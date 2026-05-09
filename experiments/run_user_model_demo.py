import sys
from pathlib import Path

# 获取项目根目录，并加入 Python 搜索路径
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.models.user_model import UserModel, UserModelConfig
from src.utils.plot_utils import plot_user_distribution


def main():
    # 1. 配置用户模型参数
    config = UserModelConfig(
        area_size=1000.0,
        num_users=100,
        hotspot_ratio=0.6,
        hotspot_std=80.0,
        random_seed=42
    )

    # 2. 创建用户模型
    user_model = UserModel(config)

    # 3. 生成用户位置和权重
    positions, weights = user_model.generate_users()

    # 4. 输出基本信息
    print("用户数量:", positions.shape[0])
    print("用户坐标矩阵形状:", positions.shape)
    print("用户权重矩阵形状:", weights.shape)
    print("用户平均权重:", weights.mean())
    print("用户最大权重:", weights.max())
    print("用户最小权重:", weights.min())

    # 5. 绘制并保存用户分布图
    save_path = PROJECT_ROOT / "results" / "user_distribution.png"

    plot_user_distribution(
        positions=positions,
        weights=weights,
        area_size=config.area_size,
        save_path=save_path
    )


if __name__ == "__main__":
    main()