"""
训练日志系统 - 用于记录和可视化MAPPO训练过程
作者: [Your Name]
日期: 2025-01-27

功能:
1. 实时记录训练指标(奖励、损失、DRFI等)
2. 自动保存日志到CSV和JSON
3. 生成训练曲线图
4. 支持TensorBoard可视化
"""

import os
import json
import csv
import time
from datetime import datetime
from typing import Dict, List, Any
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import matplotlib.pyplot as plt

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    print("警告: TensorBoard未安装,部分功能不可用。安装命令: pip install tensorboard")


class TrainingLogger:
    """
    训练日志记录器
    
    记录内容:
    - 训练指标: episode奖励、平均速度、碰撞率、DRFI值
    - 网络指标: actor损失、critic损失、梯度范数
    - 评估指标: 测试奖励、成功率、合流成功率
    - 系统指标: 训练时间、内存使用
    """
    
    def __init__(self, log_dir: str, experiment_name: str = None):
        """
        初始化日志记录器
        
        Args:
            log_dir: 日志保存根目录
            experiment_name: 实验名称(默认使用时间戳)
        """
        # 创建实验目录
        if experiment_name is None:
            experiment_name = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        self.log_dir = os.path.join(log_dir, experiment_name)
        os.makedirs(self.log_dir, exist_ok=True)
        
        # 创建子目录
        self.csv_dir = os.path.join(self.log_dir, "csv")
        self.plot_dir = os.path.join(self.log_dir, "plots")
        self.model_dir = os.path.join(self.log_dir, "models")
        os.makedirs(self.csv_dir, exist_ok=True)
        os.makedirs(self.plot_dir, exist_ok=True)
        os.makedirs(self.model_dir, exist_ok=True)
        
        # 初始化TensorBoard
        if TENSORBOARD_AVAILABLE:
            self.tb_writer = SummaryWriter(os.path.join(self.log_dir, "tensorboard"))
        else:
            self.tb_writer = None
        
        # 数据存储
        self.training_data = {
            'episode': [],
            'total_reward': [],
            'reward_short': [],
            'reward_long': [],
            'avg_speed': [],
            'collision_rate': [],
            'drfi_mean': [],
            'drfi_weight': [],
            'short_reward_weight': [],
            'long_reward_weight': [],
            'merge_success_rate': [],
            'episode_length': [],
            'actor_loss': [],
            'critic_loss': [],
            'gradient_norm': [],
        }
        
        self.eval_data = {
            'episode': [],
            'eval_reward': [],
            'eval_reward_short': [],
            'eval_reward_long': [],
            'eval_success_rate': [],
            'eval_collision_rate': [],
            'eval_avg_speed': [],
            'eval_drfi_mean': [],
            'eval_drfi_weight': [],
            'eval_short_reward_weight': [],
            'eval_long_reward_weight': [],
            'merge_success_rate': [],
        }
        
        # 时间记录
        self.start_time = time.time()
        self.episode_start_time = time.time()
        
        # 创建CSV文件
        self._init_csv_files()
        
        # 保存配置
        self.config = {}
        
        print(f"✅ 训练日志系统已初始化")
        print(f"📁 日志目录: {self.log_dir}")
        if self.tb_writer:
            print(f"📊 TensorBoard: tensorboard --logdir={self.log_dir}/tensorboard")
    
    def _init_csv_files(self):
        """初始化CSV文件"""
        # 训练日志CSV
        self.train_csv_path = os.path.join(self.csv_dir, "training_log.csv")
        with open(self.train_csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'Episode', 'TotalReward', 'RewardShort', 'RewardLong',
                'AvgSpeed', 'CollisionRate', 'DRFI_Mean', 'DRFI_Weight',
                'ShortRewardWeight', 'LongRewardWeight', 'MergeSuccessRate',
                'EpisodeLength', 'ActorLoss', 'CriticLoss',
                'GradientNorm', 'ElapsedTime'
            ])
        
        # 评估日志CSV
        self.eval_csv_path = os.path.join(self.csv_dir, "evaluation_log.csv")
        with open(self.eval_csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'Episode', 'EvalReward', 'EvalRewardShort', 'EvalRewardLong',
                'SuccessRate', 'CollisionRate', 'AvgSpeed',
                'DRFI_Mean', 'DRFI_Weight', 'ShortRewardWeight', 'LongRewardWeight',
                'MergeSuccessRate'
            ])
    
    def save_config(self, config: Dict[str, Any]):
        """保存实验配置"""
        self.config = config
        config_path = os.path.join(self.log_dir, "config.json")
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=4, ensure_ascii=False)
        print(f"💾 配置已保存: {config_path}")
    
    def log_training_step(self, episode: int, metrics: Dict[str, float]):
        """
        记录训练步骤
        
        Args:
            episode: 当前episode数
            metrics: 指标字典,包含:
                - total_reward: 总奖励
                - avg_speed: 平均速度
                - collision_rate: 碰撞率(0或1)
                - drfi_mean: 平均DRFI值
                - episode_length: episode长度
                - actor_loss: actor损失(可选)
                - critic_loss: critic损失(可选)
                - gradient_norm: 梯度范数(可选)
        """
        # 存储数据
        self.training_data['episode'].append(episode)
        self.training_data['total_reward'].append(metrics.get('total_reward', 0))
        self.training_data['reward_short'].append(metrics.get('reward_short', 0))
        self.training_data['reward_long'].append(metrics.get('reward_long', 0))
        self.training_data['avg_speed'].append(metrics.get('avg_speed', 0))
        self.training_data['collision_rate'].append(metrics.get('collision_rate', 0))
        self.training_data['drfi_mean'].append(metrics.get('drfi_mean', 0))
        self.training_data['drfi_weight'].append(metrics.get('drfi_weight', 0))
        self.training_data['short_reward_weight'].append(metrics.get('short_reward_weight', 0))
        self.training_data['long_reward_weight'].append(metrics.get('long_reward_weight', 0))
        self.training_data['merge_success_rate'].append(metrics.get('merge_success_rate', 0))
        self.training_data['episode_length'].append(metrics.get('episode_length', 0))
        self.training_data['actor_loss'].append(metrics.get('actor_loss', 0))
        self.training_data['critic_loss'].append(metrics.get('critic_loss', 0))
        self.training_data['gradient_norm'].append(metrics.get('gradient_norm', 0))
        
        # 写入CSV
        elapsed_time = time.time() - self.start_time
        with open(self.train_csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                episode,
                metrics.get('total_reward', 0),
                metrics.get('reward_short', 0),
                metrics.get('reward_long', 0),
                metrics.get('avg_speed', 0),
                metrics.get('collision_rate', 0),
                metrics.get('drfi_mean', 0),
                metrics.get('drfi_weight', 0),
                metrics.get('short_reward_weight', 0),
                metrics.get('long_reward_weight', 0),
                metrics.get('merge_success_rate', 0),
                metrics.get('episode_length', 0),
                metrics.get('actor_loss', 0),
                metrics.get('critic_loss', 0),
                metrics.get('gradient_norm', 0),
                elapsed_time
            ])
        
        # TensorBoard记录
        if self.tb_writer:
            self.tb_writer.add_scalar('Train/TotalReward', metrics.get('total_reward', 0), episode)
            self.tb_writer.add_scalar('Train/RewardShort', metrics.get('reward_short', 0), episode)
            self.tb_writer.add_scalar('Train/RewardLong', metrics.get('reward_long', 0), episode)
            self.tb_writer.add_scalar('Train/AvgSpeed', metrics.get('avg_speed', 0), episode)
            self.tb_writer.add_scalar('Train/CollisionRate', metrics.get('collision_rate', 0), episode)
            self.tb_writer.add_scalar('Train/DRFI_Mean', metrics.get('drfi_mean', 0), episode)
            self.tb_writer.add_scalar('Train/DRFI_Weight', metrics.get('drfi_weight', 0), episode)
            self.tb_writer.add_scalar('Train/ShortRewardWeight', metrics.get('short_reward_weight', 0), episode)
            self.tb_writer.add_scalar('Train/LongRewardWeight', metrics.get('long_reward_weight', 0), episode)
            self.tb_writer.add_scalar('Train/MergeSuccessRate', metrics.get('merge_success_rate', 0), episode)
            if 'actor_loss' in metrics:
                self.tb_writer.add_scalar('Loss/Actor', metrics['actor_loss'], episode)
            if 'critic_loss' in metrics:
                self.tb_writer.add_scalar('Loss/Critic', metrics['critic_loss'], episode)
    
    def log_evaluation(self, episode: int, eval_metrics: Dict[str, float]):
        """
        记录评估结果
        
        Args:
            episode: 当前episode数
            eval_metrics: 评估指标字典
        """
        self.eval_data['episode'].append(episode)
        self.eval_data['eval_reward'].append(eval_metrics.get('eval_reward', 0))
        self.eval_data['eval_reward_short'].append(eval_metrics.get('eval_reward_short', 0))
        self.eval_data['eval_reward_long'].append(eval_metrics.get('eval_reward_long', 0))
        self.eval_data['eval_success_rate'].append(eval_metrics.get('success_rate', 0))
        self.eval_data['eval_collision_rate'].append(eval_metrics.get('collision_rate', 0))
        self.eval_data['eval_avg_speed'].append(eval_metrics.get('avg_speed', 0))
        self.eval_data['eval_drfi_mean'].append(eval_metrics.get('drfi_mean', 0))
        self.eval_data['eval_drfi_weight'].append(eval_metrics.get('drfi_weight', 0))
        self.eval_data['eval_short_reward_weight'].append(eval_metrics.get('short_reward_weight', 0))
        self.eval_data['eval_long_reward_weight'].append(eval_metrics.get('long_reward_weight', 0))
        self.eval_data['merge_success_rate'].append(eval_metrics.get('merge_success_rate', 0))
        
        # 写入CSV
        with open(self.eval_csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                episode,
                eval_metrics.get('eval_reward', 0),
                eval_metrics.get('eval_reward_short', 0),
                eval_metrics.get('eval_reward_long', 0),
                eval_metrics.get('success_rate', 0),
                eval_metrics.get('collision_rate', 0),
                eval_metrics.get('avg_speed', 0),
                eval_metrics.get('drfi_mean', 0),
                eval_metrics.get('drfi_weight', 0),
                eval_metrics.get('short_reward_weight', 0),
                eval_metrics.get('long_reward_weight', 0),
                eval_metrics.get('merge_success_rate', 0)
            ])
        
        # TensorBoard记录
        if self.tb_writer:
            self.tb_writer.add_scalar('Eval/Reward', eval_metrics.get('eval_reward', 0), episode)
            self.tb_writer.add_scalar('Eval/RewardShort', eval_metrics.get('eval_reward_short', 0), episode)
            self.tb_writer.add_scalar('Eval/RewardLong', eval_metrics.get('eval_reward_long', 0), episode)
            self.tb_writer.add_scalar('Eval/SuccessRate', eval_metrics.get('success_rate', 0), episode)
            self.tb_writer.add_scalar('Eval/CollisionRate', eval_metrics.get('collision_rate', 0), episode)
            self.tb_writer.add_scalar('Eval/MergeSuccessRate', eval_metrics.get('merge_success_rate', 0), episode)
            self.tb_writer.add_scalar('Eval/DRFI_Mean', eval_metrics.get('drfi_mean', 0), episode)
            self.tb_writer.add_scalar('Eval/DRFI_Weight', eval_metrics.get('drfi_weight', 0), episode)
            self.tb_writer.add_scalar('Eval/ShortRewardWeight', eval_metrics.get('short_reward_weight', 0), episode)
            self.tb_writer.add_scalar('Eval/LongRewardWeight', eval_metrics.get('long_reward_weight', 0), episode)
    
    def plot_training_curves(self, save_path: str = None):
        """
        绘制训练曲线
        
        Args:
            save_path: 保存路径(默认为plot_dir)
        """
        if save_path is None:
            save_path = os.path.join(self.plot_dir, f"training_curves_{len(self.training_data['episode'])}.png")
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle('训练曲线 - MAPPO with DRFI', fontsize=16, fontweight='bold')
        
        episodes = self.training_data['episode']
        
        # 1. 总奖励
        ax = axes[0, 0]
        ax.plot(episodes, self.training_data['total_reward'], label='Total Reward', alpha=0.6)
        if len(episodes) > 10:
            window = min(50, len(episodes) // 10)
            smoothed = self._moving_average(self.training_data['total_reward'], window)
            ax.plot(episodes, smoothed, label=f'Smoothed (window={window})', linewidth=2)
        ax.set_xlabel('Episode')
        ax.set_ylabel('Total Reward')
        ax.set_title('Episode Reward')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 2. 平均速度
        ax = axes[0, 1]
        ax.plot(episodes, self.training_data['avg_speed'], label='Avg Speed', color='green', alpha=0.6)
        if len(episodes) > 10:
            smoothed = self._moving_average(self.training_data['avg_speed'], window)
            ax.plot(episodes, smoothed, label=f'Smoothed', linewidth=2, color='darkgreen')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Speed (m/s)')
        ax.set_title('Average Speed')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 3. 碰撞率
        ax = axes[0, 2]
        if len(episodes) > 10:
            collision_rate_smoothed = self._moving_average(self.training_data['collision_rate'], window)
            ax.plot(episodes, collision_rate_smoothed, label='Collision Rate', color='red', linewidth=2)
        else:
            ax.plot(episodes, self.training_data['collision_rate'], label='Collision Rate', color='red')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Collision Rate')
        ax.set_title('Collision Rate (Moving Avg)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim([-0.05, 1.05])
        
        # 4. DRFI均值
        ax = axes[1, 0]
        ax.plot(episodes, self.training_data['drfi_mean'], label='DRFI Mean', color='orange', alpha=0.6)
        if len(episodes) > 10:
            smoothed = self._moving_average(self.training_data['drfi_mean'], window)
            ax.plot(episodes, smoothed, label=f'Smoothed', linewidth=2, color='darkorange')
        ax.set_xlabel('Episode')
        ax.set_ylabel('DRFI Value')
        ax.set_title('Average DRFI (Risk Field Intensity)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 5. Actor & Critic Loss
        ax = axes[1, 1]
        if any(self.training_data['actor_loss']):
            ax.plot(episodes, self.training_data['actor_loss'], label='Actor Loss', alpha=0.6)
        if any(self.training_data['critic_loss']):
            ax.plot(episodes, self.training_data['critic_loss'], label='Critic Loss', alpha=0.6)
        ax.set_xlabel('Episode')
        ax.set_ylabel('Loss')
        ax.set_title('Network Losses')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 6. Episode长度
        ax = axes[1, 2]
        ax.plot(episodes, self.training_data['episode_length'], label='Episode Length', color='purple', alpha=0.6)
        if len(episodes) > 10:
            smoothed = self._moving_average(self.training_data['episode_length'], window)
            ax.plot(episodes, smoothed, label=f'Smoothed', linewidth=2, color='darkviolet')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Steps')
        ax.set_title('Episode Length')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"📈 训练曲线已保存: {save_path}")
    
    def _moving_average(self, data: List[float], window: int) -> List[float]:
        """计算移动平均"""
        if len(data) < window:
            return data
        smoothed = []
        for i in range(len(data)):
            start = max(0, i - window + 1)
            smoothed.append(np.mean(data[start:i+1]))
        return smoothed
    
    def print_summary(self, episode: int):
        """打印训练摘要"""
        if len(self.training_data['episode']) == 0:
            return
        
        recent_window = min(100, len(self.training_data['total_reward']))
        recent_rewards = self.training_data['total_reward'][-recent_window:]
        recent_speeds = self.training_data['avg_speed'][-recent_window:]
        recent_collisions = self.training_data['collision_rate'][-recent_window:]
        recent_drfi = self.training_data['drfi_mean'][-recent_window:]
        
        print("\n" + "="*80)
        print(f"📊 训练摘要 - Episode {episode}")
        print("="*80)
        print(f"最近{recent_window}个episodes统计:")
        print(f"  平均奖励: {np.mean(recent_rewards):.2f} ± {np.std(recent_rewards):.2f}")
        print(f"  平均速度: {np.mean(recent_speeds):.2f} m/s")
        print(f"  碰撞率:   {np.mean(recent_collisions)*100:.1f}%")
        print(f"  平均DRFI: {np.mean(recent_drfi):.3f}")
        
        if len(self.eval_data['episode']) > 0:
            print(f"\n最近评估结果 (Episode {self.eval_data['episode'][-1]}):")
            print(f"  评估奖励: {self.eval_data['eval_reward'][-1]:.2f}")
            print(f"  成功率:   {self.eval_data['eval_success_rate'][-1]*100:.1f}%")
            print(f"  合流成功率: {self.eval_data['merge_success_rate'][-1]*100:.1f}%")
        
        elapsed = time.time() - self.start_time
        print(f"\n训练时间: {elapsed/3600:.2f} 小时")
        print("="*80 + "\n")
    
    def close(self):
        """关闭日志记录器"""
        if self.tb_writer:
            self.tb_writer.close()
        
        # 保存最终统计
        summary = {
            'total_episodes': len(self.training_data['episode']),
            'total_time': time.time() - self.start_time,
            'final_avg_reward': float(np.mean(self.training_data['total_reward'][-100:])) if len(self.training_data['total_reward']) >= 100 else 0,
            'final_collision_rate': float(np.mean(self.training_data['collision_rate'][-100:])) if len(self.training_data['collision_rate']) >= 100 else 0,
        }
        
        summary_path = os.path.join(self.log_dir, "training_summary.json")
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=4)
        
        print(f"✅ 训练日志已关闭,摘要已保存: {summary_path}")


# 使用示例
if __name__ == "__main__":
    # 创建日志记录器
    logger = TrainingLogger(
        log_dir="./logs",
        experiment_name="MAPPO_DRFI_test"
    )
    
    # 保存配置
    config = {
        "algorithm": "MAPPO",
        "use_drfi": True,
        "drfi_weight": 0.5,
        "learning_rate": 0.0001,
        "batch_size": 100
    }
    logger.save_config(config)
    
    # 模拟训练
    for episode in range(1, 501):
        # 训练步骤
        metrics = {
            'total_reward': np.random.randn() * 10 + 50,
            'avg_speed': np.random.randn() * 2 + 25,
            'collision_rate': 1 if np.random.rand() < 0.1 else 0,
            'drfi_mean': np.random.rand() * 2,
            'episode_length': 100,
            'actor_loss': np.random.rand() * 0.5,
            'critic_loss': np.random.rand() * 1.0,
        }
        logger.log_training_step(episode, metrics)
        
        # 每100个episode评估一次
        if episode % 100 == 0:
            eval_metrics = {
                'eval_reward': np.random.randn() * 10 + 60,
                'success_rate': 0.8 + np.random.rand() * 0.2,
                'collision_rate': np.random.rand() * 0.1,
                'avg_speed': 26 + np.random.randn(),
                'drfi_mean': np.random.rand() * 1.5,
                'merge_success_rate': 0.85 + np.random.rand() * 0.15,
            }
            logger.log_evaluation(episode, eval_metrics)
            logger.print_summary(episode)
            logger.plot_training_curves()
    
    logger.close()
    print("示例运行完成!")
