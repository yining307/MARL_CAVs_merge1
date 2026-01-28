"""
DRFI (Driving Risk Field Intensity) Module
驾驶风险场强度计算模块

本模块实现基于风险场理论的瞬时风险评估算法，加入多智能体强化学习的奖励中。
主要功能:
1. compute_instant_drfi: 计算瞬时DRFI值
2. 支持椭圆风险场、速度扩张、方向性衰减等特性
"""

import numpy as np
from typing import Tuple, Dict, List
from highway_env.road.objects import Obstacle


def compute_instant_drfi(controlled_vehicles: List,
                         all_vehicles: List,
                         config: dict) -> Tuple[float, Dict[int, float]]:
    """
    计算瞬时DRFI(Driving Risk Field Intensity)风险场强度。
    
    基于论文公式实现，考虑:
    1. 距离衰减(指数mu)
    2. 方向性椭圆风险场(纵向l、横向w)
    3. 速度投影(相对速度方向)
    4. 加速度影响(可选)
    
    Args:
        controlled_vehicles: 受控车辆列表(CAVs)
        all_vehicles: 所有车辆列表(包括HDVs和CAVs)
        config: DRFI配置参数字典,包含:
            - drfi_mu: 距离衰减指数(默认2.0)
            - drfi_l: 纵向椭圆半轴[m](默认15.0)
            - drfi_w: 横向椭圆半轴[m](默认5.0)
            - drfi_k: 速度扩张系数(默认0.03)
            - drfi_alpha: 对方速度系数(默认0.1)
            - drfi_delta: 加速度系数(默认0.0)
            - drfi_mass: 等效质量(默认1.0)
            - drfi_clip: 数值裁剪上限(默认5.0)
            - drfi_zone_xmin: 计算区域X最小值(可选)
            - drfi_zone_xmax: 计算区域X最大值(可选)
    
    Returns:
        drfi_mean: float - 所有受控车辆的平均DRFI值
        drfi_dict: dict - 每个受控车辆的DRFI值 {vehicle_id: drfi_value}
    """
    # 读取DRFI配置参数
    mu = config.get("drfi_mu", 2.0)          # 距离衰减指数
    l = config.get("drfi_l", 15.0)           # 纵向椭圆半轴
    w = config.get("drfi_w", 5.0)            # 横向椭圆半轴
    k = config.get("drfi_k", 0.03)           # 速度扩张系数(论文中只有一个k)
    alpha = config.get("drfi_alpha", 0.1)    # 对方速度系数
    delta = config.get("drfi_delta", 0.0)    # 加速度系数
    m = config.get("drfi_mass", 1.0)         # 等效质量
    clip_max = config.get("drfi_clip", 5.0)  # 裁剪上限
    zone_xmin = config.get("drfi_zone_xmin", None)
    zone_xmax = config.get("drfi_zone_xmax", None)
    
    drfi_dict = {}  # 存储每辆车的DRFI值
    
    # 遍历每个受控车辆(ego vehicle)
    for ego_vehicle in controlled_vehicles:
        drfi_sum = 0.0  # 累积该车受到的所有其他车的风险场强度
        
        # 检查是否在DRFI计算区域内
        ego_x = ego_vehicle.position[0]
        if zone_xmin is not None and ego_x < zone_xmin:
            ego_vehicle.drfi_value = 0.0
            drfi_dict[ego_vehicle.id] = 0.0
            continue
        if zone_xmax is not None and ego_x > zone_xmax:
            ego_vehicle.drfi_value = 0.0
            drfi_dict[ego_vehicle.id] = 0.0
            continue
        
        # 遍历所有其他车辆(other vehicles)作为风险源
        for other_vehicle in all_vehicles:
            # 跳过自己
            if other_vehicle is ego_vehicle:
                continue
            
            # 跳过障碍物(Obstacle没有速度等属性)
            if isinstance(other_vehicle, Obstacle):
                continue
            
            # === 1. 计算相对位置向量 ===
            # ego坐标系下，other相对于ego的位置
            dx = other_vehicle.position[0] - ego_vehicle.position[0]  # 纵向(前正后负)
            dy = other_vehicle.position[1] - ego_vehicle.position[1]  # 横向(左正右负)
            
            # 计算欧氏距离
            distance = np.sqrt(dx**2 + dy**2)
            
            # 距离过远(>50m)忽略，节省计算
            if distance > 50.0:
                continue
            
            # 避免除零：距离极小时设为最小值
            if distance < 0.5:
                distance = 0.5
            
            # === 2. 计算ego车辆坐标系下的相对位置(考虑航向角) ===
            # ego的航向角
            theta_ego = ego_vehicle.heading
            # 旋转矩阵：将全局坐标转换为ego车辆坐标系
            cos_theta = np.cos(theta_ego)
            sin_theta = np.sin(theta_ego)
            x_rel = dx * cos_theta + dy * sin_theta   # ego坐标系纵向
            y_rel = -dx * sin_theta + dy * cos_theta  # ego坐标系横向
            
            # === 3. 计算速度矢量分量（用于方向因子cos(φ0), cos(φ)） ===
            # 目标车(other)速度分量
            v_other_x = other_vehicle.speed * np.cos(other_vehicle.heading)
            v_other_y = other_vehicle.speed * np.sin(other_vehicle.heading)
            # 自车(ego)速度分量
            v_ego_x = ego_vehicle.speed * np.cos(ego_vehicle.heading)
            v_ego_y = ego_vehicle.speed * np.sin(ego_vehicle.heading)
            v_other_norm = np.sqrt(v_other_x**2 + v_other_y**2)
            v_ego_norm = np.sqrt(v_ego_x**2 + v_ego_y**2)
            # 将目标车速度投影到ego坐标系(与x_rel/y_rel一致)
            v_other_x_rel = v_other_x * cos_theta + v_other_y * sin_theta
            v_other_y_rel = -v_other_x * sin_theta + v_other_y * cos_theta
            
            # === 4. 计算速度扩张后的椭圆尺度 ===
            # 【论文公式】v_{x0}是目标车纵向速度, v_{y0}是横向速度
            # 在高速公路场景中,车辆主要沿道路纵向行驶,横向速度v_y0≈0
            # 因此只有纵向椭圆l会随速度扩张,横向椭圆w基本不变
            # 为避免exp溢出，将指数裁剪到[-5, 5]
            v_x0 = v_other_norm  # 目标车纵向速度(近似等于速度模长)
            v_y0 = 0.0           # 目标车横向速度(高速公路场景下≈0)
            expansion_factor_x = np.exp(np.clip(k * v_x0, -5.0, 5.0))
            expansion_factor_y = np.exp(np.clip(v_y0, -5.0, 5.0))  # ≈1.0
            l_expanded = l * expansion_factor_x
            w_expanded = w * expansion_factor_y
            
            # 避免除零（通常expansion_factor>=1，但保险起见）
            if l_expanded < 1.0:
                l_expanded = 1.0
            if w_expanded < 1.0:
                w_expanded = 1.0
            
            # === 5. 计算椭圆归一化距离 ===
            # d_ellipse = sqrt((x_rel/l')^2 + (y_rel/w')^2)
            d_ellipse = np.sqrt((x_rel / l_expanded)**2 + (y_rel / w_expanded)**2)
            
            # 避免除零
            if d_ellipse < 0.1:
                d_ellipse = 0.1
            
            # === 6. 计算距离衰减因子 ===
            # 论文公式（图中）：E_r = (1/|r_i|^μ) · (r_i/|r_i|)
            # 这里decay_factor取其模长部分：|E_r| = 1/|r_m|^μ
            decay_factor = 1.0 / (d_ellipse ** mu)
            
            # === 7. 按论文公式计算速度/加速度项与方向因子 ===
            # 论文给出：
            #   E = E_r · e^(α(v0+δa0)) · cos(φ0)
            #   F = mE · e^(α(v+δa)) · cos(φ)
            #   DRFI = ||F||
            # 其中：
            #   cos(φ0) = (v0·r_i) / (|v0|·|r_i|)
            #   cos(φ)  = (v·E) / (|v|·|E|)；由于E方向与r_i一致，可化为 (v·r_i)/(|v|·|r_i|)
            
            # 目标车(other)与自车(ego)的纵向加速度命令（用于δ项）
            if hasattr(other_vehicle, 'action') and isinstance(other_vehicle.action, dict):
                a_other = other_vehicle.action.get('acceleration', 0.0)
            else:
                a_other = 0.0
            if hasattr(ego_vehicle, 'action') and isinstance(ego_vehicle.action, dict):
                a_ego = ego_vehicle.action.get('acceleration', 0.0)
            else:
                a_ego = 0.0
            
            # 【论文公式】方向因子计算
            # cos(φ0) = (v0·ri) / (|v0|·|ri|) - 目标车速度与相对位置向量夹角
            # 使用全局坐标系下的向量
            if v_other_norm > 0.1 and distance > 0.1:
                cos_phi0 = (v_other_x * dx + v_other_y * dy) / (v_other_norm * distance)
                cos_phi0 = float(np.clip(cos_phi0, -1.0, 1.0))
            else:
                cos_phi0 = 1.0
            
            # cos(φ) = (v·E) / (|v|·|E|) - 自车速度与场强方向夹角
            # 场强E方向与相对位置ri一致
            if v_ego_norm > 0.1 and distance > 0.1:
                cos_phi = (v_ego_x * dx + v_ego_y * dy) / (v_ego_norm * distance)
                cos_phi = float(np.clip(cos_phi, -1.0, 1.0))
            else:
                cos_phi = 1.0
            
            # 指数项：分别对应e^(α(v0+δa0)) 与 e^(α(v+δa))，并做裁剪防溢出
            exp_input_other = alpha * (v_other_norm + delta * a_other) * cos_phi0
            exp_input_other = np.clip(exp_input_other, -5.0, 5.0)
            exp_input_ego = alpha * (v_ego_norm + delta * a_ego) * cos_phi
            exp_input_ego = np.clip(exp_input_ego, -5.0, 5.0)
            
            velocity_factor = np.exp(exp_input_other) * np.exp(exp_input_ego)
            
            # === 8. 计算该other车辆对ego的DRFI贡献 ===
            # DRFI_ij = m * decay_factor * velocity_factor
            # 论文定义 DRFI = ||F||，这里对单车贡献取绝对值以对应范数
            drfi_contribution = abs(m * decay_factor * velocity_factor)
            
            # 单个贡献裁剪(避免单个车辆贡献过大)
            drfi_contribution = np.clip(drfi_contribution, 0.0, clip_max)
            
            drfi_sum += drfi_contribution
        
        # 【修正】动态裁剪上限,避免多车场景下风险信号失真
        # 上限设为: 单车上限 * 潜在风险源数量
        max_contributors = max(len(all_vehicles) - 1, 1)  # 排除自己
        drfi_sum = np.clip(drfi_sum, 0.0, clip_max * min(max_contributors, 10))
        
        # 存储到车辆属性中(供reward计算使用)
        ego_vehicle.drfi_value = drfi_sum
        drfi_dict[ego_vehicle.id] = drfi_sum
    
    # 计算所有受控车辆的平均DRFI
    if len(drfi_dict) > 0:
        drfi_mean = sum(drfi_dict.values()) / len(drfi_dict)
    else:
        drfi_mean = 0.0
    
    return drfi_mean, drfi_dict
