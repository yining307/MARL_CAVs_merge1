"""
全面测试双车道主路环境
验证道路结构、车辆生成、邻车搜索、区域奖励等功能
"""
import gym
import sys
sys.path.insert(0, 'highway-env')
import highway_env
import numpy as np

# 创建环境
env = gym.make('merge-multi-agent-v0')

# 配置环境
env.config['seed'] = 42
env.config['simulation_frequency'] = 15
env.config['duration'] = 20
env.config['policy_frequency'] = 5
env.config['traffic_density'] = 3  # hard mode
env.config['controlled_vehicles'] = 4

# 重置环境
obs = env.reset()

print("=" * 70)
print("双车道主路环境全面测试")
print("=" * 70)

# 1. 基本信息
print("\n【1. 基本环境信息】")
print(f"观测类型: {type(obs)}")
print(f"观测数量: {len(obs)} (每个agent一个)")
if len(obs) > 0:
    print(f"单个观测形状: {obs[0].shape}")
print(f"受控车辆数量: {len(env.controlled_vehicles)}")
print(f"总车辆数量: {len(env.road.vehicles)}")

# 2. 道路网络结构
print("\n【2. 道路网络结构】")
for from_node, connections in env.road.network.graph.items():
    for to_node, lane_list in connections.items():
        print(f"  Edge ({from_node}, {to_node}): {len(lane_list)} 条车道")

# 3. 车辆初始位置和车道分布
print("\n【3. 受控车辆初始位置】")
main_road_count = {"lane_0": 0, "lane_1": 0}
ramp_count = 0

for i, vehicle in enumerate(env.controlled_vehicles):
    edge = vehicle.lane_index[0:2]
    lane_id = vehicle.lane_index[2]
    
    if edge in [("a", "b"), ("b", "c"), ("c", "d")]:
        if lane_id == 0:
            main_road_count["lane_0"] += 1
            lane_desc = "主路右车道"
        else:
            main_road_count["lane_1"] += 1
            lane_desc = "主路左车道"
    else:
        ramp_count += 1
        lane_desc = "匝道"
    
    print(f"  CAV {i}: {vehicle.lane_index} @ ({vehicle.position[0]:.1f}, {vehicle.position[1]:.1f}) - {lane_desc}")

print(f"\n主路车道分布: 右车道={main_road_count['lane_0']}, 左车道={main_road_count['lane_1']}, 匝道={ramp_count}")

# 4. 测试 surrounding_vehicles 函数
print("\n【4. 测试邻车搜索功能】")
for i, vehicle in enumerate(env.controlled_vehicles[:2]):  # 只测试前2辆
    v_front, v_rear = env.road.surrounding_vehicles(vehicle)
    print(f"  CAV {i} ({vehicle.lane_index}):")
    print(f"    前车: {v_front.lane_index if v_front else None}")
    print(f"    后车: {v_rear.lane_index if v_rear else None}")
    
    # 测试相邻车道
    side_lanes = env.road.network.side_lanes(vehicle.lane_index)
    if side_lanes:
        v_front_side, v_rear_side = env.road.surrounding_vehicles(vehicle, side_lanes[0])
        print(f"    相邻车道 {side_lanes[0]} - 前车: {v_front_side.lane_index if v_front_side else None}, 后车: {v_rear_side.lane_index if v_rear_side else None}")

# 5. 测试区域奖励计算
print("\n【5. 测试区域奖励计算】")
# 先执行一步让车辆有local_reward
action = env.action_space.sample()
obs, reward, done, info = env.step(action)

if hasattr(env, '_regional_reward'):
    env._regional_reward()
    for i, vehicle in enumerate(env.controlled_vehicles[:2]):
        if hasattr(vehicle, 'regional_reward'):
            print(f"  CAV {i}: regional_reward = {vehicle.regional_reward:.4f}")

# 6. 运行几步测试稳定性
print("\n【6. 运行稳定性测试】")
print("运行50步测试...")
try:
    for step in range(50):
        action = env.action_space.sample()
        obs, reward, done, info = env.step(action)
        
        if done:
            print(f"  Episode在第{step}步结束，重置环境")
            obs = env.reset()
    
    print("✓ 稳定性测试通过")
except Exception as e:
    print(f"✗ 发生错误: {e}")
    import traceback
    traceback.print_exc()

# 7. 测试渲染
print("\n【7. 渲染测试】")
print("开始渲染环境 (运行100步后自动停止)...")
try:
    obs = env.reset()
    for step in range(100):
        action = env.action_space.sample()
        obs, reward, done, info = env.step(action)
        env.render()
        
        if done:
            print(f"\nEpisode结束于步数 {step}")
            obs = env.reset()
    
    print("\n✓ 渲染测试通过")
except KeyboardInterrupt:
    print("\n用户中断")
except Exception as e:
    print(f"\n✗ 渲染错误: {e}")
finally:
    env.close()

print("\n" + "=" * 70)
print("测试完成！")
print("=" * 70)
