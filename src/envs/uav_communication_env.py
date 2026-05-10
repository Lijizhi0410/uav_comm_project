from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.models.user_model import UserModel, UserModelConfig
from src.models.mobility_model import UserMobilityModel, MobilityConfig
from src.models.uav_model import UAVConfig
from src.models.channel_model import ChannelModel, ChannelConfig
from src.models.energy_model import EnergyModel, EnergyConfig
from src.algorithms.kmeans_deployment import WeightedKMeansDeployment


@dataclass
class UAVCommunicationEnvConfig:
    """
    无人机应急通信强化学习环境参数配置
    """

    area_size: float = 1000.0
    num_users: int = 100
    num_uavs: int = 3

    # 用户分布参数
    hotspot_ratio: float = 0.6
    hotspot_std: float = 80.0
    hotspot_weight_bonus: float = 0.6
    edge_weight_bonus: float = 0.8

    # 用户移动参数
    user_mean_step_length: float = 5.0
    user_std_step_length: float = 2.0

    # 无人机参数
    uav_altitude: float = 100.0
    max_uav_move_distance: float = 30.0

    # 信道参数
    carrier_frequency_hz: float = 2.0e9
    bandwidth_hz: float = 1.0e6
    transmit_power_dbm: float = 25.0
    noise_figure_db: float = 5.0
    min_rate_bps: float = 12.0e6

    # 能耗参数
    initial_energy_j: float = 60000.0
    flight_energy_per_meter_j: float = 6.0
    vertical_energy_per_meter_j: float = 10.0
    hover_power_w: float = 120.0
    service_time_s: float = 10.0

    # 环境长度
    max_steps: int = 30

    # 奖励函数权重
    coverage_reward_weight: float = 1.0
    high_priority_reward_weight: float = 0.3
    energy_penalty_weight: float = 0.2
    energy_balance_reward_weight: float = 0.2

    random_seed: int = 42


class UAVCommunicationEnv(gym.Env):
    """
    无人机应急通信网络覆盖优化 Gym 环境

    动作：
        每架无人机的二维移动方向与幅度，范围 [-1, 1]
        action shape = (num_uavs, 2)

    状态：
        用户位置、用户权重、无人机位置、无人机剩余能量、
        当前覆盖率、能量均衡指数、当前时间步等信息。

    奖励：
        覆盖收益 + 高优先级覆盖收益 - 能耗惩罚 + 能量均衡奖励
    """

    metadata = {"render_modes": []}

    def __init__(self, config: UAVCommunicationEnvConfig | None = None):
        super().__init__()

        self.config = config if config is not None else UAVCommunicationEnvConfig()

        self.area_size = self.config.area_size
        self.num_users = self.config.num_users
        self.num_uavs = self.config.num_uavs

        # 动作空间：每架无人机在 x、y 方向的移动控制，取值 [-1, 1]
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.num_uavs, 2),
            dtype=np.float32
        )

        # 状态空间维度：
        # 用户位置：num_users * 2
        # 用户权重：num_users
        # UAV位置：num_uavs * 2
        # UAV剩余能量：num_uavs
        # 额外状态：当前覆盖率、能量均衡指数、时间步比例
        obs_dim = (
            self.num_users * 2
            + self.num_users
            + self.num_uavs * 2
            + self.num_uavs
            + 3
        )

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(obs_dim,),
            dtype=np.float32
        )

        self.user_positions = None
        self.user_weights = None
        self.uav_positions = None
        self.remaining_energy = None
        self.current_step = 0

        self.user_model = None
        self.mobility_model = None
        self.channel_model = None
        self.energy_model = None

        self.last_effective_coverage_ratio = 0.0
        self.last_energy_balance_index = 1.0

    def reset(self, seed=None, options=None):
        """
        初始化环境。
        """
        super().reset(seed=seed)

        if seed is None:
            seed = self.config.random_seed

        self.current_step = 0

        # 1. 生成用户分布
        user_config = UserModelConfig(
            area_size=self.config.area_size,
            num_users=self.config.num_users,
            hotspot_ratio=self.config.hotspot_ratio,
            hotspot_std=self.config.hotspot_std,
            random_seed=seed,
            hotspot_weight_bonus=self.config.hotspot_weight_bonus,
            edge_weight_bonus=self.config.edge_weight_bonus
        )

        self.user_model = UserModel(user_config)
        self.user_positions, self.user_weights = self.user_model.generate_users()

        # 2. 用户移动模型
        mobility_config = MobilityConfig(
            area_size=self.config.area_size,
            mean_step_length=self.config.user_mean_step_length,
            std_step_length=self.config.user_std_step_length,
            random_seed=seed + 1000,
            keep_inside_area=True
        )

        self.mobility_model = UserMobilityModel(mobility_config)

        # 3. 信道模型
        channel_config = ChannelConfig(
            carrier_frequency_hz=self.config.carrier_frequency_hz,
            bandwidth_hz=self.config.bandwidth_hz,
            transmit_power_dbm=self.config.transmit_power_dbm,
            noise_figure_db=self.config.noise_figure_db,
            min_rate_bps=self.config.min_rate_bps,
            default_altitude=self.config.uav_altitude
        )

        self.channel_model = ChannelModel(channel_config)

        # 4. 能耗模型
        communication_power_w = EnergyModel.dbm_to_watt(
            self.config.transmit_power_dbm
        )

        energy_config = EnergyConfig(
            initial_energy_j=self.config.initial_energy_j,
            flight_energy_per_meter_j=self.config.flight_energy_per_meter_j,
            vertical_energy_per_meter_j=self.config.vertical_energy_per_meter_j,
            hover_power_w=self.config.hover_power_w,
            service_time_s=self.config.service_time_s,
            communication_power_w=communication_power_w,
            altitude_m=self.config.uav_altitude
        )

        self.energy_model = EnergyModel(energy_config)

        # 5. 使用改进加权 K-means 生成无人机初始部署位置
        weighted_kmeans = WeightedKMeansDeployment(
            num_uavs=self.config.num_uavs,
            max_iter=100,
            tol=1e-4,
            random_state=seed
        )

        self.uav_positions, _, _ = weighted_kmeans.deploy(
            user_positions=self.user_positions,
            user_weights=self.user_weights
        )

        # 6. 扣除部署阶段能耗
        initial_uav_positions = np.array([
            [100.0, 100.0],
            [500.0, 100.0],
            [900.0, 100.0]
        ])

        flight_energy, _ = self.energy_model.calculate_flight_energy(
            initial_positions=initial_uav_positions,
            target_positions=self.uav_positions
        )

        vertical_energy = self.energy_model.calculate_vertical_energy(
            num_uavs=self.config.num_uavs
        )

        deployment_energy = flight_energy + vertical_energy

        self.remaining_energy = (
            np.full(self.num_uavs, self.config.initial_energy_j)
            - deployment_energy
        )

        self.remaining_energy = np.maximum(self.remaining_energy, 0.0)

        # 7. 计算初始覆盖状态
        info = self._evaluate_current_state(step_energy_total=0.0)

        observation = self._get_observation()

        return observation, info

    def step(self, action):
        """
        执行动作。
        """
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)

        self.current_step += 1

        active_mask = self.remaining_energy > 0.0

        # 1. 根据动作移动无人机
        move_delta = action * self.config.max_uav_move_distance

        old_uav_positions = self.uav_positions.copy()

        self.uav_positions[active_mask] = (
            self.uav_positions[active_mask]
            + move_delta[active_mask]
        )

        self.uav_positions = np.clip(
            self.uav_positions,
            0.0,
            self.config.area_size
        )

        # 2. 计算本步无人机移动能耗
        move_distances = np.linalg.norm(
            self.uav_positions - old_uav_positions,
            axis=1
        )

        movement_energy = (
            move_distances
            * self.config.flight_energy_per_meter_j
        )

        movement_energy[~active_mask] = 0.0

        # 3. 用户移动
        self.user_positions, _, _ = self.mobility_model.step(
            self.user_positions
        )

        # 4. 重新计算覆盖状态
        coverage_info = self._evaluate_current_state(step_energy_total=0.0)

        # 5. 计算运行能耗：悬停能耗 + 通信能耗
        operation_energy_result = self.energy_model.calculate_operation_energy(
            users_per_uav=coverage_info["users_per_uav"]
        )

        operation_energy = operation_energy_result["operation_energy"]
        operation_energy[~active_mask] = 0.0

        step_energy_per_uav = movement_energy + operation_energy
        step_energy_total = float(np.sum(step_energy_per_uav))

        # 6. 扣除能量
        self.remaining_energy = self.remaining_energy - step_energy_per_uav
        self.remaining_energy = np.maximum(self.remaining_energy, 0.0)

        # 7. 更新覆盖状态和能量均衡状态
        info = self._evaluate_current_state(
            step_energy_total=step_energy_total
        )

        reward = self._calculate_reward(info)

        terminated = bool(np.all(self.remaining_energy <= 0.0))
        truncated = bool(self.current_step >= self.config.max_steps)

        observation = self._get_observation()

        return observation, reward, terminated, truncated, info

    def _evaluate_current_state(self, step_energy_total: float):
        """
        计算当前覆盖、速率、能耗状态。
        """

        active_indices = np.where(self.remaining_energy > 0.0)[0]

        if len(active_indices) == 0:
            effective_covered = np.zeros(self.num_users, dtype=bool)
            users_per_uav = np.zeros(self.num_uavs, dtype=int)

            effective_coverage_ratio = 0.0
            weighted_effective_coverage_ratio = 0.0
            high_priority_effective_coverage_ratio = 0.0

            average_rate_bps = 0.0
            average_snr_db = 0.0

        else:
            active_uav_positions = self.uav_positions[active_indices]

            channel_result = self.channel_model.calculate_effective_coverage(
                user_positions=self.user_positions,
                uav_positions=active_uav_positions
            )

            effective_covered = channel_result["effective_covered"]

            users_per_uav = np.zeros(self.num_uavs, dtype=int)
            users_per_uav[active_indices] = channel_result["users_per_uav"]

            effective_coverage_ratio = channel_result["effective_coverage_ratio"]

            weighted_effective_coverage_ratio = self._calculate_weighted_effective_coverage_ratio(
                effective_covered=effective_covered
            )

            high_priority_effective_coverage_ratio = self._calculate_high_priority_effective_coverage_ratio(
                effective_covered=effective_covered
            )

            average_rate_bps = channel_result["average_rate_bps"]
            average_snr_db = channel_result["average_snr_db"]

        energy_balance_index = self.energy_model.calculate_energy_balance_index(
            self.remaining_energy
        )

        self.last_effective_coverage_ratio = effective_coverage_ratio
        self.last_energy_balance_index = energy_balance_index

        info = {
            "time_step": self.current_step,
            "effective_coverage_ratio": effective_coverage_ratio,
            "weighted_effective_coverage_ratio": weighted_effective_coverage_ratio,
            "high_priority_effective_coverage_ratio": high_priority_effective_coverage_ratio,
            "average_rate_bps": average_rate_bps,
            "average_rate_mbps": average_rate_bps / 1.0e6,
            "average_snr_db": average_snr_db,
            "users_per_uav": users_per_uav,
            "remaining_energy": self.remaining_energy.copy(),
            "energy_balance_index": energy_balance_index,
            "step_energy_total": step_energy_total,
            "num_active_uavs": int(len(active_indices))
        }

        return info

    def _calculate_weighted_effective_coverage_ratio(self, effective_covered):
        effective_covered = np.asarray(effective_covered)
        covered_weight = np.sum(self.user_weights[effective_covered])
        total_weight = np.sum(self.user_weights)

        return covered_weight / total_weight

    def _calculate_high_priority_effective_coverage_ratio(
            self,
            effective_covered,
            threshold=1.6
    ):
        effective_covered = np.asarray(effective_covered)

        high_priority_mask = self.user_weights >= threshold

        if np.sum(high_priority_mask) == 0:
            return 0.0

        return np.sum(effective_covered & high_priority_mask) / np.sum(high_priority_mask)

    def _calculate_reward(self, info):
        """
        奖励函数：

        reward =
            覆盖率奖励
            + 高优先级覆盖奖励
            - 能耗惩罚
            + 能量均衡奖励
        """

        coverage_reward = info["effective_coverage_ratio"]
        high_priority_reward = info["high_priority_effective_coverage_ratio"]

        energy_penalty = (
            info["step_energy_total"]
            / (self.num_uavs * self.config.initial_energy_j)
        )

        energy_balance_reward = info["energy_balance_index"]

        reward = (
            self.config.coverage_reward_weight * coverage_reward
            + self.config.high_priority_reward_weight * high_priority_reward
            - self.config.energy_penalty_weight * energy_penalty
            + self.config.energy_balance_reward_weight * energy_balance_reward
        )

        return float(reward)

    def _get_observation(self):
        """
        构造归一化状态向量。
        """

        user_positions_norm = (self.user_positions / self.area_size).flatten()

        # 用户权重做简单归一化，最大大约为 2.4，这里除以 3.0 保守处理
        user_weights_norm = self.user_weights / 3.0

        uav_positions_norm = (self.uav_positions / self.area_size).flatten()

        remaining_energy_norm = (
            self.remaining_energy
            / self.config.initial_energy_j
        )

        extra_state = np.array([
            self.last_effective_coverage_ratio,
            self.last_energy_balance_index,
            self.current_step / self.config.max_steps
        ])

        observation = np.concatenate([
            user_positions_norm,
            user_weights_norm,
            uav_positions_norm,
            remaining_energy_norm,
            extra_state
        ]).astype(np.float32)

        observation = np.clip(observation, 0.0, 1.0)

        return observation