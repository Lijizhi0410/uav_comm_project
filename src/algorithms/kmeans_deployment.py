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