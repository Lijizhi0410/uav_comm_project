import numpy as np
from sklearn.cluster import KMeans

class StandardKMeansDeployment:
    """
    标准 K-means 无人机初始部署算法

    算法思想：
    1. 将用户位置作为二维样本点；
    2. 使用 K-means 将用户划分为 num_uavs 个簇；
    3. 每个簇中心作为一架无人机的水平部署位置；
    4. 后续再根据覆盖模型计算覆盖率。
    """

    def __init__(self, num_uavs: int = 3, random_state: int = 42):
        self.num_uavs = num_uavs
        self.random_state = random_state

    def deploy(self, user_positions):
        """
        执行标准 K-means 部署

        参数：
            user_positions: 用户二维坐标，shape = (num_users, 2)

        返回：
            uav_positions: 无人机二维部署位置，shape = (num_uavs, 2)
            labels: 每个用户所属的聚类编号，shape = (num_users,)
            inertia: K-means 聚类误差平方和
        """

        user_positions = np.asarray(user_positions)

        if user_positions.ndim != 2 or user_positions.shape[1] != 2:
            raise ValueError("user_positions 必须是 shape = (num_users, 2) 的二维数组。")

        if user_positions.shape[0] < self.num_uavs:
            raise ValueError("用户数量不能少于无人机数量。")

        kmeans = KMeans(
            n_clusters=self.num_uavs,
            random_state=self.random_state,
            n_init=10
        )

        labels = kmeans.fit_predict(user_positions)
        uav_positions = kmeans.cluster_centers_
        inertia = kmeans.inertia_

        return uav_positions, labels, inertia

    @staticmethod
    def calculate_cluster_counts(labels, num_uavs):
        """
        统计每个簇中的用户数量

        参数：
            labels: 每个用户所属簇编号
            num_uavs: 无人机数量，也就是簇数量

        返回：
            cluster_counts: 每个簇中的用户数量
        """

        labels = np.asarray(labels)
        cluster_counts = np.zeros(num_uavs, dtype=int)

        for i in range(num_uavs):
            cluster_counts[i] = np.sum(labels == i)

        return cluster_counts
""""""
class WeightedKMeansDeployment:
    """
    改进加权 K-means 无人机初始部署算法

    与标准 K-means 不同：
    标准 K-means 在计算聚类中心时，每个用户点权重相同；
    加权 K-means 在计算聚类中心时，高权重用户对中心位置影响更大。

    适用于：
    1. 热点区域用户需要优先保障；
    2. 边缘用户覆盖难度较高，需要适当提高影响力；
    3. 应急通信中不同用户具有不同覆盖紧迫度。
    """

    def __init__(
            self,
            num_uavs: int = 3,
            max_iter: int = 100,
            tol: float = 1e-4,
            random_state: int = 42
    ):
        self.num_uavs = num_uavs
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def _initialize_centers(self, user_positions):
        """
        使用标准 K-means 的结果作为加权 K-means 的初始中心，
        这样比完全随机初始化更稳定。
        """

        kmeans = KMeans(
            n_clusters=self.num_uavs,
            random_state=self.random_state,
            n_init=10
        )

        kmeans.fit(user_positions)
        return kmeans.cluster_centers_

    def deploy(self, user_positions, user_weights):
        """
        执行改进加权 K-means 部署

        参数：
            user_positions: 用户二维坐标，shape = (num_users, 2)
            user_weights: 用户权重，shape = (num_users,)

        返回：
            uav_positions: 无人机二维部署位置，shape = (num_uavs, 2)
            labels: 每个用户所属聚类编号
            weighted_inertia: 加权聚类误差
        """

        user_positions = np.asarray(user_positions)
        user_weights = np.asarray(user_weights)

        if user_positions.ndim != 2 or user_positions.shape[1] != 2:
            raise ValueError("user_positions 必须是 shape = (num_users, 2) 的二维数组。")

        if user_weights.ndim != 1:
            raise ValueError("user_weights 必须是一维数组。")

        if user_positions.shape[0] != user_weights.shape[0]:
            raise ValueError("用户数量和用户权重数量必须一致。")

        if user_positions.shape[0] < self.num_uavs:
            raise ValueError("用户数量不能少于无人机数量。")

        if np.any(user_weights <= 0):
            raise ValueError("用户权重必须大于 0。")

        # 1. 初始化聚类中心
        centers = self._initialize_centers(user_positions)

        labels = None

        # 2. 迭代更新
        for _ in range(self.max_iter):
            old_centers = centers.copy()

            # 2.1 计算每个用户到每个中心的距离
            diff = user_positions[:, np.newaxis, :] - centers[np.newaxis, :, :]
            distance_matrix = np.linalg.norm(diff, axis=2)

            # 2.2 每个用户分配到最近的聚类中心
            labels = np.argmin(distance_matrix, axis=1)

            # 2.3 按照用户权重更新聚类中心
            for k in range(self.num_uavs):
                cluster_mask = labels == k

                if np.any(cluster_mask):
                    cluster_positions = user_positions[cluster_mask]
                    cluster_weights = user_weights[cluster_mask]

                    # 加权中心公式：
                    # center = sum(w_i * x_i) / sum(w_i)
                    centers[k] = np.average(
                        cluster_positions,
                        axis=0,
                        weights=cluster_weights
                    )
                else:
                    # 如果某个簇为空，则选择一个“高权重且离现有中心较远”的用户作为新中心
                    min_dist_to_centers = np.min(distance_matrix, axis=1)
                    score = user_weights * min_dist_to_centers
                    centers[k] = user_positions[np.argmax(score)]

            # 2.4 判断是否收敛
            center_shift = np.linalg.norm(centers - old_centers)

            if center_shift < self.tol:
                break

        # 3. 计算最终加权聚类误差
        final_diff = user_positions[:, np.newaxis, :] - centers[np.newaxis, :, :]
        final_distance_matrix = np.linalg.norm(final_diff, axis=2)
        final_min_distances = np.min(final_distance_matrix, axis=1)

        weighted_inertia = np.sum(user_weights * final_min_distances ** 2)

        return centers, labels, weighted_inertia

    @staticmethod
    def calculate_cluster_counts(labels, num_uavs):
        """
        统计每个簇中的用户数量
        """

        labels = np.asarray(labels)
        cluster_counts = np.zeros(num_uavs, dtype=int)

        for i in range(num_uavs):
            cluster_counts[i] = np.sum(labels == i)

        return cluster_counts

    @staticmethod
    def calculate_cluster_weight_sums(labels, user_weights, num_uavs):
        """
        统计每个簇中的用户权重总和
        """

        labels = np.asarray(labels)
        user_weights = np.asarray(user_weights)

        cluster_weight_sums = np.zeros(num_uavs, dtype=float)

        for i in range(num_uavs):
            cluster_weight_sums[i] = np.sum(user_weights[labels == i])

        return cluster_weight_sums