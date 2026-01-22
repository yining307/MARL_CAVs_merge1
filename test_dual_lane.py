"""
测试双车道主路环境
验证道路结构、车辆生成和基本功能
"""
import gym
import sys
sys.path.insert(0, 'highway-env')
import highway_env

# 创建环境
env = gym.make('merge-multi-agent-v0')

# 配置环境
env.config['seed'] = 0
env.config['simulation_frequency'] = 15
env.config['duration'] = 20
env.config['policy_frequency'] = 5
env.config['traffic_density'] = 1
env.config['controlled_vehicles'] = 4

# 重置环境
obs = env.reset()

print("=" * 60)
print("双车道主路环境测试")
print("=" * 60)
print(f"\n观测类型: {type(obs)}")
print(f"观测数量: {len(obs)} (每个agent一个)")
if len(obs) > 0:
    print(f"单个观测形状: {obs[0].shape}")
print(f"受控车辆数量: {len(env.controlled_vehicles)}")
print(f"总车辆数量: {len(env.road.vehicles)}")

# 检查道路结构
print("\n道路网络结构:")
for from_node, connections in env.road.network.graph.items():
    for to_node, lane_list in connections.items():
        print(f"  Edge ({from_node}, {to_node}): {len(lane_list)} 条车道")

# 检查车辆初始位置
print("\n受控车辆初始位置:")
for i, vehicle in enumerate(env.controlled_vehicles):
    print(f"  CAV {i}: lane_index={vehicle.lane_index}, position=({vehicle.position[0]:.1f}, {vehicle.position[1]:.1f})")

# 运行几步并渲染
print("\n开始渲染环境 (按Ctrl+C停止)...")
try:
    for step in range(200):
        # 随机动作
        action = env.action_space.sample()
        obs, reward, done, info = env.step(action)
        
        env.render()
        
        if done:
            print(f"\nEpisode 结束于步数 {step}")
            obs = env.reset()
            
except KeyboardInterrupt:
    print("\n用户中断")
finally:
    env.close()
    print("\n测试完成！")
