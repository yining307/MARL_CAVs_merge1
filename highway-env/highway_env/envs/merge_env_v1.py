"""
This environment is built on HighwayEnv with one main road and one merging lane.
Dong Chen: chendon9@msu.edu
Date: 01/05/2021
"""
import numpy as np
from gym.envs.registration import register
from typing import Tuple

from highway_env import utils
from highway_env.envs.common.abstract import AbstractEnv, MultiAgentWrapper
from highway_env.envs.common.drfi import compute_instant_drfi
from highway_env.road.lane import LineType, StraightLane, SineLane
from highway_env.road.road import Road, RoadNetwork
from highway_env.vehicle.controller import ControlledVehicle, MDPVehicle
from highway_env.road.objects import Obstacle
from highway_env.vehicle.kinematics import Vehicle


class MergeEnv(AbstractEnv):
    """
    A highway merge negotiation environment.

    The ego-vehicle is driving on a highway and approached a merge, with some vehicles incoming on the access ramp.
    It is rewarded for maintaining a high speed and avoiding collisions, but also making room for merging
    vehicles.
    """
    n_a = 5
    n_s = 25

    @classmethod
    def default_config(cls) -> dict:                                                                            # 默认配置
        config = super().default_config()                                                                       # 调用父类的默认配置
        config.update({                                                                                         # 更新配置
            "observation": {
                "type": "Kinematics"},
            "action": {
                "type": "DiscreteMetaAction",
                "longitudinal": True,
                "lateral": True},
            "controlled_vehicles": 1,
            "screen_width": 600,
            "screen_height": 120,
            "centering_position": [0.3, 0.5],
            "scaling": 3,
            "simulation_frequency": 15,  # [Hz]
            "duration": 20,  # time step
            "policy_frequency": 5,  # [Hz]
            "reward_speed_range": [10, 30],
            "COLLISION_REWARD": 200,  # default=200
            "HIGH_SPEED_REWARD": 1,  # default=0.5
            "HEADWAY_COST": 4,  # default=1
            "HEADWAY_TIME": 1.2,  # default=1.2[s]
            "MERGING_LANE_COST": 4,  # default=4
            "traffic_density": 1,  # easy or hard modes
            # === 车道稳定性/合流事件奖励相关配置 ===
            # 变道惩罚：抑制无意义/频繁变道，从而减少主路双车道“来回摇摆”
            "lane_change_penalty": 0.05,
            # 反复变道惩罚：专门惩罚 LEFT->RIGHT 或 RIGHT->LEFT 的短周期切换
            "lane_change_osc_penalty": 0.10,
            # 车道中心偏离惩罚：用横向偏移(相对车道中心线)惩罚“压线/走边界线”
            "lateral_deviation_penalty": 0.02,
            # 是否启用合流成功/失败事件奖励
            "merge_reward": True,
            # 合流成功一次性奖励（匝道车辆从匝道edge进入主路edge时触发）
            "merge_success_bonus": 10.0,
            # 合流失败一次性惩罚（episode结束仍未合流，且未碰撞时触发）
            "merge_failure_penalty": 10.0,
            # DRFI (Driving Risk Field Intensity) 风险场强度相关配置
            "use_drfi": True,  # 是否启用DRFI风险惩罚
            "drfi_weight": 0.5,  # DRFI惩罚项权重lambda(推荐范围: 0.1~2.0)
            "drfi_mu": 2.0,  # 距离衰减指数mu(推荐范围: 2.0~3.0)
            "drfi_l": 15.0,  # 纵向椭圆半轴l[m](推荐范围: 10~20)
            "drfi_w": 5.0,  # 横向椭圆半轴w[m](推荐范围: 4~6)
            "drfi_k": 0.03,  # 速度扩张系数k(推荐范围: 0.02~0.05,论文中只有一个k)
            "drfi_alpha": 0.1,  # 对方速度影响系数alpha(推荐范围: 0.05~0.2)
            "drfi_delta": 0.0,  # 加速度影响系数delta(首次实验建议设为0)
            "drfi_mass": 1.0,  # 等效质量m(默认为1.0)
            "drfi_clip": 5.0,  # DRFI数值裁剪上限(避免数值爆炸)
            "drfi_zone_xmin": None,  # DRFI计算区域X最小值(None表示全局)
            "drfi_zone_xmax": None,  # DRFI计算区域X最大值(None表示全局)
        })
        return config                                                                                           # 返回配置

    def _reward(self, action: int) -> float:                                                                    # 计算奖励
        # 说明：该环境是多智能体环境，外部传入的action通常是tuple/list，形如(action_agent0, action_agent1, ...)
        # 这里做兼容：如果action是序列，就对每辆controlled_vehicle取对应动作分别计算，再做平均
        if isinstance(action, (tuple, list, np.ndarray)):
            total = 0.0
            for i, vehicle in enumerate(self.controlled_vehicles):
                if i < len(action):
                    total += self._agent_reward(action[i], vehicle, agent_id=i)
                else:
                    total += self._agent_reward(action[-1], vehicle, agent_id=i)
            return total / len(self.controlled_vehicles)
        return sum(self._agent_reward(action, vehicle) for vehicle in self.controlled_vehicles) \
               / len(self.controlled_vehicles)                                                                  # 返回奖励

    def _agent_reward(self, action: int, vehicle: Vehicle, agent_id: int = None) -> float:
        """
            The vehicle is rewarded for driving with high speed on lanes to the right and avoiding collisions
            But an additional altruistic penalty is also suffered if any vehicle on the merging lane has a low speed.
            :param action: the action performed
            :return: the reward of the state-action transition
       """
        # the optimal reward is 0
        scaled_speed = utils.lmap(vehicle.speed, self.config["reward_speed_range"], [0, 1])                     # 速度归一化
        # compute cost for staying on the merging lane
        if vehicle.lane_index == ("m", "c", 0):                                                                 # 车辆在合流道上(改用独立edge "m")
            Merging_lane_cost = - np.exp(-(vehicle.position[0] - sum(self.ends[:3])) ** 2 / (
                    10 * self.ends[2]))                                                                         # 合流道上的车辆
        else:
            Merging_lane_cost = 0                                                                               # 主干道上的车辆

        # compute headway cost
        headway_distance = self._compute_headway_distance(vehicle)                                              # 计算车辆的车头距离
        Headway_cost = np.log(
            headway_distance / (self.config["HEADWAY_TIME"] * vehicle.speed)) if vehicle.speed > 0 else 0       # 计算车头距离的奖励
        # compute overall reward
        reward = self.config["COLLISION_REWARD"] * (-1 * vehicle.crashed) \
                 + (self.config["HIGH_SPEED_REWARD"] * np.clip(scaled_speed, 0, 1)) \
                 + self.config["MERGING_LANE_COST"] * Merging_lane_cost \
                 + self.config["HEADWAY_COST"] * (Headway_cost if Headway_cost < 0 else 0)                      # 计算总的奖励
        
        # DRFI风险惩罚项(如果启用)
        if self.config.get("use_drfi", False) and hasattr(vehicle, 'drfi_value'):
            # drfi_value已经在compute_instant_drfi()中计算并赋值给每辆车
            # 惩罚项为负值: 风险越高,reward越低
            drfi_penalty = -self.config["drfi_weight"] * vehicle.drfi_value
            reward += drfi_penalty

        # === 下面是新增的“抑制抖动 + 合流事件奖励” ===
        # 将action转为int，保证后续能与离散动作编号对齐
        try:
            a = int(action)
        except Exception:
            a = action

        # 1) 变道惩罚：只要执行LEFT/RIGHT变道动作，就扣一次
        if a in (self.ACTIONS_ALL['LANE_LEFT'], self.ACTIONS_ALL['LANE_RIGHT']):
            reward -= float(self.config.get('lane_change_penalty', 0.0))

            # 2) 反复变道惩罚：如果上一时刻变道方向与本次相反，则额外扣分（抑制“左右摇摆”）
            prev_a = getattr(vehicle, 'prev_action', None)
            if prev_a in (self.ACTIONS_ALL['LANE_LEFT'], self.ACTIONS_ALL['LANE_RIGHT']):
                if (prev_a == self.ACTIONS_ALL['LANE_LEFT'] and a == self.ACTIONS_ALL['LANE_RIGHT']) or \
                        (prev_a == self.ACTIONS_ALL['LANE_RIGHT'] and a == self.ACTIONS_ALL['LANE_LEFT']):
                    reward -= float(self.config.get('lane_change_osc_penalty', 0.0))

        # 3) 车道中心偏离惩罚：对横向偏移r归一化后惩罚（越接近边界线/越压线，惩罚越大）
        try:
            lane = self.road.network.get_lane(vehicle.lane_index)
            s, r = lane.local_coordinates(vehicle.position)
            width = lane.width_at(s)
            if width > 0:
                norm = abs(r) / (width / 2)
                reward -= float(self.config.get('lateral_deviation_penalty', 0.0)) * min(float(norm), 2.0)
        except Exception:
            pass

        # 4) 合流成功/失败事件奖励：用于优先保证合流成功率，同时不直接强迫主路大幅降速
        if self.config.get('merge_reward', False):
            ramp_edges = {('j', 'k'), ('k', 'b'), ('m', 'c')}
            main_edges = {('a', 'b'), ('b', 'c'), ('c', 'd')}

            # prev_lane_index在step()末尾缓存，用于判断“上一时刻在哪条lane”
            prev_lane = getattr(vehicle, 'prev_lane_index', vehicle.lane_index)
            prev_edge = prev_lane[0:2]
            cur_edge = vehicle.lane_index[0:2]

            # 多智能体环境下全局reward会被求平均：这里乘n_agents避免事件奖励被过度稀释
            n_agents = max(len(self.controlled_vehicles), 1)

            # 匝道车辆只要进入主路edge，就认为“已合流”
            if getattr(vehicle, 'started_on_ramp', False) and (cur_edge in main_edges):
                vehicle.merged = True

            # 从匝道edge切换到主路edge：触发一次性合流成功奖励
            if prev_edge in ramp_edges and cur_edge in main_edges and not getattr(vehicle, 'merge_rewarded', False):
                reward += float(self.config.get('merge_success_bonus', 0.0)) * n_agents
                vehicle.merge_rewarded = True
                vehicle.merged = True

            # episode结束仍未合流：触发一次性失败惩罚（不对碰撞再重复惩罚）
            T = int(self.config["duration"] * self.config["policy_frequency"])
            if self.steps >= T and getattr(vehicle, 'started_on_ramp', False) and (not getattr(vehicle, 'merged', False)) and (not vehicle.crashed):
                reward -= float(self.config.get('merge_failure_penalty', 0.0)) * n_agents
        
        return reward                                                                                           # 返回奖励

    def _regional_reward(self):
        """
        计算区域奖励: 基于车辆邻域内所有CAV的局部奖励平均值
        
        邻域定义(双车道主路 + 匝道合流场景):
        1. 主路车辆:
           - 本车道前后车
           - 相邻主路车道(lane 0 <-> lane 1)前后车
           - 右车道(lane 0)在特定区域额外观测匝道车辆:
             * AB段后100m: 额外观测匝道弯道段("k","b",0)
             * BC段全程: 额外观测合流段("m","c",0)
        2. 匝道车辆:
           - 本车道前后车
           - 匝道弯道段("k","b",0)额外观测主路右车道("a","b",0)
           - 合流段("m","c",0)额外观测主路右车道("b","c",0)
        
        使用neighbour_vehicles确保严格车道级筛选,避免双车道混淆
        """
        for vehicle in self.controlled_vehicles:
            neighbor_vehicle = []  # 存储邻域内所有MDPVehicle
            
            # Step 1: 确定当前车辆要观测的所有车道(包括本车道和相邻车道)
            lanes_to_observe = [vehicle.lane_index]  # 首先加入本车道
            
            edge = vehicle.lane_index[0:2]  # 当前edge(from, to)
            lane_id = vehicle.lane_index[2]  # 当前lane_id
            
            # Case A: 车辆在主路上
            if edge in [("a", "b"), ("b", "c"), ("c", "d")]:
                # A1: 主路双车道互为相邻(lane 0 <-> lane 1)
                other_main_lane_id = 1 - lane_id  # 0变1,1变0
                lanes_to_observe.append((edge[0], edge[1], other_main_lane_id))
                
                # A2: 右车道在特定区域额外观测匝道/合流段
                if lane_id == 0:  # 只有右车道需要额外观测
                    # AB段后100m：额外观测匝道弯道段
                    if edge == ("a", "b") and vehicle.position[0] > self.ends[0]:
                        lanes_to_observe.append(("k", "b", 0))
                    # BC段全程：额外观测合流段
                    elif edge == ("b", "c"):
                        lanes_to_observe.append(("m", "c", 0))
            
            # Case B: 车辆在匝道/合流道上
            else:
                # B1: 匝道弯道段：额外观测主路右车道AB段
                if vehicle.lane_index == ("k", "b", 0):
                    lanes_to_observe.append(("a", "b", 0))
                # B2: 合流段：额外观测主路右车道BC段
                elif vehicle.lane_index == ("m", "c", 0):
                    lanes_to_observe.append(("b", "c", 0))
            
            # Step 2: 对每条要观测的车道,找出该车道上的前后车
            for lane_idx in lanes_to_observe:
                try:
                    # 使用neighbour_vehicles进行严格车道级筛选
                    # 它会将vehicle投影到目标车道,然后在该车道几何范围内找前后车
                    v_front, v_rear = self.road.neighbour_vehicles(vehicle, lane_idx)
                    
                    # 只收集MDPVehicle类型的车辆(CAV),排除HDV和障碍物
                    if v_front is not None and type(v_front) is MDPVehicle:
                        neighbor_vehicle.append(v_front)
                    if v_rear is not None and type(v_rear) is MDPVehicle:
                        neighbor_vehicle.append(v_rear)
                except (KeyError, IndexError):
                    # 如果车道不存在或其他异常,跳过该车道
                    continue
            
            # Step 3: 将自己也加入邻域
            neighbor_vehicle.append(vehicle)
            
            # Step 4: 去重(同一辆车可能在多个车道扫描中被找到)
            neighbor_vehicle = list(set(neighbor_vehicle))
            
            # Step 5: 计算区域奖励(邻域内所有CAV的local_reward平均值)
            if len(neighbor_vehicle) > 0:
                regional_reward = sum(v.local_reward for v in neighbor_vehicle) / len(neighbor_vehicle)
            else:
                # 极端情况: 邻域为空(理论上不应该,因为至少有自己)
                regional_reward = vehicle.local_reward
            
            vehicle.regional_reward = regional_reward
    
    def _compute_instant_drfi(self) -> Tuple[float, dict]:
        """
        计算瞬时DRFI - 调用独立的drfi模块
        
        Returns:
            drfi_mean: float - 所有受控车辆的平均DRFI值
            drfi_dict: dict - 每个受控车辆的DRFI值 {vehicle_id: drfi_value}
        """
        return compute_instant_drfi(
            controlled_vehicles=self.controlled_vehicles,
            all_vehicles=self.road.vehicles,
            config=self.config
        )

    def _before_reward(self, action) -> None:
        if self.config.get("use_drfi", False):
            drfi_mean, drfi_dict = self._compute_instant_drfi()
            self._last_drfi_mean = drfi_mean
            self._last_drfi_values = drfi_dict
        else:
            self._last_drfi_mean = 0.0
            self._last_drfi_values = {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:                                        # 步骤
        agent_info = []                                                                                         # 代理信息
        obs, reward, done, info = super().step(action)                                                          # 调用父类的步骤
        info["agents_dones"] = tuple(self._agent_is_terminal(vehicle) for vehicle in self.controlled_vehicles)  # 代理是否终止
        for v in self.controlled_vehicles:                                                                      # 对于每一个车辆
            agent_info.append([v.position[0], v.position[1], v.speed])                                          # 添加车辆的位置和速度
        info["agents_info"] = agent_info                                                                        # 智能体信息

        info["drfi_mean"] = getattr(self, "_last_drfi_mean", 0.0)
        info["drfi_values"] = getattr(self, "_last_drfi_values", {})
        
        # === local_reward逐车计算（修复多智能体action传入tuple时的reward计算问题） ===
        if isinstance(action, (tuple, list, np.ndarray)):
            for i, vehicle in enumerate(self.controlled_vehicles):
                a_i = action[i] if i < len(action) else action[-1]
                vehicle.local_reward = self._agent_reward(a_i, vehicle, agent_id=i)
        else:
            for i, vehicle in enumerate(self.controlled_vehicles):
                vehicle.local_reward = self._agent_reward(action, vehicle, agent_id=i)
        # local reward
        info["agents_rewards"] = tuple(vehicle.local_reward for vehicle in self.controlled_vehicles)            # 智能体奖励
        # regional reward
        self._regional_reward()                                                                                 # 区域奖励
        info["regional_rewards"] = tuple(vehicle.regional_reward for vehicle in self.controlled_vehicles)       # 区域奖励

        # === 缓存上一时刻动作/车道，用于下一步计算“反复变道惩罚”和“合流事件判断” ===
        if isinstance(action, (tuple, list, np.ndarray)):
            for i, vehicle in enumerate(self.controlled_vehicles):
                if i < len(action):
                    try:
                        vehicle.prev_action = int(action[i])
                    except Exception:
                        vehicle.prev_action = action[i]
                vehicle.prev_lane_index = vehicle.lane_index
        else:
            for vehicle in self.controlled_vehicles:
                try:
                    vehicle.prev_action = int(action)
                except Exception:
                    vehicle.prev_action = action
                vehicle.prev_lane_index = vehicle.lane_index

        obs = np.asarray(obs).reshape((len(obs), -1))                                                           # 观测
        return obs, reward, done, info                                                                          # 返回观测，奖励，是否结束，信息

    def _is_terminal(self) -> bool:                                                                             # 是否终止
        """The episode is over when a collision occurs or when the access ramp has been passed."""
        return any(vehicle.crashed for vehicle in self.controlled_vehicles) \
               or self.steps >= self.config["duration"] * self.config["policy_frequency"]                       # 或者超过时间

    def _agent_is_terminal(self, vehicle: Vehicle) -> bool:                                                     # 智能体是否终止
        """The episode is over when a collision occurs or when the access ramp has been passed."""
        return vehicle.crashed \
               or self.steps >= self.config["duration"] * self.config["policy_frequency"]                       # 或者超过时间

    def _reset(self, num_CAV=0) -> None:                                                                        # 重置
        self._make_road()                                                                                       # 创建道路

        if self.config["traffic_density"] == 1:                                                                 # 交通密度
            # easy mode: 1-3 CAVs + 1-3 HDVs
            if num_CAV == 0:                                                                                    # 如果没有CAV
                num_CAV = np.random.choice(np.arange(1, 4), 1)[0]                                               # 随机选择1-3
            else:
                num_CAV = num_CAV                                                                               # 否则使用输入的CAV数量
            num_HDV = np.random.choice(np.arange(1, 4), 1)[0]                                                   # 随机选择1-3

        elif self.config["traffic_density"] == 2:
            # hard mode: 2-4 CAVs + 2-4 HDVs
            if num_CAV == 0:
                num_CAV = np.random.choice(np.arange(2, 5), 1)[0]
            else:
                num_CAV = num_CAV
            num_HDV = np.random.choice(np.arange(2, 5), 1)[0]

        elif self.config["traffic_density"] == 3:
            # hard mode: 4-6 CAVs + 3-5 HDVs
            if num_CAV == 0:
                num_CAV = np.random.choice(np.arange(4, 7), 1)[0]
            else:
                num_CAV = num_CAV
            num_HDV = np.random.choice(np.arange(3, 6), 1)[0]
        self._make_vehicles(num_CAV, num_HDV)                                                                   # 创建车辆

        # === 初始化“抑制抖动 + 合流事件奖励”相关的车辆状态 ===
        # prev_action/prev_lane_index用于下一步计算反复变道惩罚与合流事件；
        # started_on_ramp/merged/merge_rewarded用于合流成功/失败奖励只触发一次。
        ramp_edges = {('j', 'k'), ('k', 'b'), ('m', 'c')}
        for v in self.controlled_vehicles:
            v.prev_lane_index = v.lane_index
            v.prev_action = self.ACTIONS_ALL['IDLE']
            v.started_on_ramp = v.lane_index[0:2] in ramp_edges
            v.merged = False
            v.merge_rewarded = False
        self.action_is_safe = True                                                                              # 动作是否安全
        self.T = int(self.config["duration"] * self.config["policy_frequency"])                                 # 时间

    def _make_road(self, ) -> None:                                                                             # 创建道路
        """
        Make a road composed of a straight highway (dual lanes) and a merging lane.
        :return: the road
        """
        net = RoadNetwork()                                                                                     # 道路网络

        # Highway lanes - 主路双车道 (y=0右车道, y=-4左车道)
        c, s, n = LineType.CONTINUOUS_LINE, LineType.STRIPED, LineType.NONE                                     # 线类型
        
        # a->b段: 双车道
        net.add_lane("a", "b", StraightLane([0, 0], [sum(self.ends[:2]), 0], line_types=[s, c]))                # 右车道(lane 0): 左虚右实
        net.add_lane("a", "b", StraightLane([0, -4], [sum(self.ends[:2]), -4], line_types=[c, s]))              # 左车道(lane 1): 左实右虚
        
        # b->c段: 双车道
        net.add_lane("b", "c", StraightLane([sum(self.ends[:2]), 0], [sum(self.ends[:3]), 0], line_types=[s, s]))   # 右车道(lane 0): 左虚右实
        net.add_lane("b", "c", StraightLane([sum(self.ends[:2]), -4], [sum(self.ends[:3]), -4], line_types=[c, s])) # 左车道(lane 1): 左实右虚
        
        # c->d段: 双车道
        net.add_lane("c", "d", StraightLane([sum(self.ends[:3]), 0], [sum(self.ends), 0], line_types=[s, c]))   # 右车道(lane 0): 左虚右实
        net.add_lane("c", "d", StraightLane([sum(self.ends[:3]), -4], [sum(self.ends), -4], line_types=[c, s])) # 左车道(lane 1): 左实右虚

        # Merging lane - 匝道(使用独立edge "m"避免与主路lane_index冲突)
        amplitude = 3.25                                                                                        # 振幅
        ljk = StraightLane([0, 6.5 + 4], [self.ends[0], 6.5 + 4], line_types=[c, c], forbidden=True)            # 直线车道
        lkb = SineLane(ljk.position(self.ends[0], -amplitude), ljk.position(sum(self.ends[:2]), -amplitude),
                       amplitude, 2 * np.pi / (2 * self.ends[1]), np.pi / 2, line_types=[c, c], forbidden=True) # 正弦车道
        lbc = StraightLane(lkb.position(self.ends[1], 0), lkb.position(self.ends[1], 0) + [self.ends[2], 0],
                           line_types=[n, c], forbidden=True)                                                   # 合流段直线车道
        net.add_lane("j", "k", ljk)                                                                             # 添加匝道起始段
        net.add_lane("k", "b", lkb)                                                                             # 添加匝道弯道段
        net.add_lane("m", "c", lbc)                                                                             # 添加合流段(改用独立edge "m")
        road = Road(network=net, np_random=self.np_random, record_history=self.config["show_trajectories"])     # 道路
        road.objects.append(Obstacle(road, lbc.position(self.ends[2], 0)))                                      # 障碍物
        self.road = road                                                                                        # 道路

    def _make_vehicles(self, num_CAV=4, num_HDV=3) -> None:                                                     # 创建车辆
        """
        Populate a road with several vehicles on the highway and on the merging lane, as well as an ego-vehicle.
        :return: the ego-vehicle
        """
        road = self.road                                                                                        # 道路
        other_vehicles_type = utils.class_from_path(self.config["other_vehicles_type"])                         # 其他车辆类型
        self.controlled_vehicles = []                                                                           # 受控车辆

        spawn_points_s = [10, 50, 90, 130, 170, 210]                                                            # 生成点
        spawn_points_m = [5, 45, 85, 125, 165, 205]                                                             # 生成点

        """Spawn points for CAV"""
        # spawn point indexes on the straight road
        spawn_point_s_c = np.random.choice(spawn_points_s, num_CAV // 2, replace=False)                         # 生成点
        # spawn point indexes on the merging road
        spawn_point_m_c = np.random.choice(spawn_points_m, num_CAV - num_CAV // 2,
                                           replace=False)                                                       # 生成点
        spawn_point_s_c = list(spawn_point_s_c)                                                                 # 生成点
        spawn_point_m_c = list(spawn_point_m_c)                                                                 # 生成点
        # remove the points to avoid duplicate
        for a in spawn_point_s_c:                                                                               # 对于每一个生成点
            spawn_points_s.remove(a)                                                                            # 删除生成点
        for b in spawn_point_m_c:                                                                               # 对于每一个生成点
            spawn_points_m.remove(b)                                                                            # 删除生成点

        """Spawn points for HDV"""
        # spawn point indexes on the straight road
        spawn_point_s_h = np.random.choice(spawn_points_s, num_HDV // 2, replace=False)                         # 生成点
        # spawn point indexes on the merging road
        spawn_point_m_h = np.random.choice(spawn_points_m, num_HDV - num_HDV // 2,
                                           replace=False)                                                       # 生成点
        spawn_point_s_h = list(spawn_point_s_h)                                                                 # 生成点
        spawn_point_m_h = list(spawn_point_m_h)                                                                 # 生成点

        # initial speed with noise and location noise
        initial_speed = np.random.rand(num_CAV + num_HDV) * 2 + 25  # range from [25, 27]                       # 初始速度
        loc_noise = np.random.rand(num_CAV + num_HDV) * 3 - 1.5  # range from [-1.5, 1.5]                       # 位置噪声
        initial_speed = list(initial_speed)                                                                     # 转换为列表
        loc_noise = list(loc_noise)                                                                             # 转换为列表

        """spawn the CAV on the straight road first"""
        for _ in range(num_CAV // 2):                                                                           # 对于每一个CAV
            lane_id = np.random.choice([0, 1])                                                                  # 随机选择主路车道(0或1)
            ego_vehicle = self.action_type.vehicle_class(road, road.network.get_lane(("a", "b", lane_id)).position(
                spawn_point_s_c.pop(0) + loc_noise.pop(0), 0), speed=initial_speed.pop(0))                      # 创建车辆
            self.controlled_vehicles.append(ego_vehicle)                                                        # 添加车辆
            road.vehicles.append(ego_vehicle)                                                                   # 添加车辆
        """spawn the rest CAV on the merging road"""
        for _ in range(num_CAV - num_CAV // 2):                                                                 # 对于每一个CAV
            ego_vehicle = self.action_type.vehicle_class(road, road.network.get_lane(("j", "k", 0)).position(
                spawn_point_m_c.pop(0) + loc_noise.pop(0), 0), speed=initial_speed.pop(0))                      # 创建车辆
            self.controlled_vehicles.append(ego_vehicle)                                                        # 添加车辆
            road.vehicles.append(ego_vehicle)                                                                   # 添加车辆

        """spawn the HDV on the straight road first"""
        for _ in range(num_HDV // 2):                                                                           # 对于每一个HDV
            lane_id = np.random.choice([0, 1])                                                                  # 随机选择主路车道(0或1)
            road.vehicles.append(
                other_vehicles_type(road, road.network.get_lane(("a", "b", lane_id)).position(                  # 创建车辆
                    spawn_point_s_h.pop(0) + loc_noise.pop(0), 0),                                              # 位置
                                    speed=initial_speed.pop(0)))                                                # 速度

        """spawn the rest HDV on the merging road"""
        for _ in range(num_HDV - num_HDV // 2):                                                                 # 对于每一个HDV
            road.vehicles.append(
                other_vehicles_type(road, road.network.get_lane(("j", "k", 0)).position(                        # 创建车辆
                    spawn_point_m_h.pop(0) + loc_noise.pop(0), 0),                                              # 位置
                                    speed=initial_speed.pop(0)))                                                # 速度

    def terminate(self):                                                                                        # 终止
        return                                                                                                  # 返回

    def init_test_seeds(self, test_seeds):                                                                      # 初始化测试种子
        self.test_num = len(test_seeds)                                                                         # 测试数量
        self.test_seeds = test_seeds                                                                            # 测试种子


class MergeEnvMARL(MergeEnv):                                                                                   # 合并环境多智能体
    @classmethod
    def default_config(cls) -> dict:                                                                            # 默认配置
        config = super().default_config()                                                                       # 调用父类的默认配置
        config.update({                                                                                         # 更新配置
            "action": {                                                                                         # 动作
                "type": "MultiAgentAction",                                                                     # 多智能体动作
                "action_config": {                                                                              # 动作配置
                    "type": "DiscreteMetaAction",                                                               # 离散元动作
                    "lateral": True,                                                                            # 横向
                    "longitudinal": True                                                                        # 纵向
                }},
            "observation": {                                                                                    # 观测
                "type": "MultiAgentObservation",                                                                # 多智能体观测
                "observation_config": {                                                                         # 观测配置
                    "type": "Kinematics"                                                                        # 运动学
                }},
            "controlled_vehicles": 4                                                                            # 受控车辆
        })
        return config                                                                                           # 返回配置


register(                                                                                                       # 注册
    id='merge-v1',                                                                                              # id
    entry_point='highway_env.envs:MergeEnv',                                                                    # 入口点
)

register(                                                                                                       # 注册
    id='merge-multi-agent-v0',                                                                                  # id
    entry_point='highway_env.envs:MergeEnvMARL',                                                                # 入口点
)