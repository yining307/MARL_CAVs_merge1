import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import gym
import numpy as np


# 本脚本实现 merge-multi-agent-v0 环境下的“专家数据采集+清洗”完整管线：
# - collect 子命令：用规则专家策略控制所有 CAV，采集 obs/mask/raw_action/new_action 等数据到 .npz 分片
# - clean   子命令：基于 episodes.jsonl 过滤/再平衡数据，输出可直接用于 BC / KL 正则的干净数据集


def _repo_root() -> str:
    """返回项目根目录（MARL_CAVs_merge），方便构造 highway-env 和 expert_data 路径。"""
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _ensure_highway_env_on_path() -> None:
    root = _repo_root()
    highway_env_path = os.path.join(root, "highway-env")
    if highway_env_path not in sys.path:
        sys.path.append(highway_env_path)


_ensure_highway_env_on_path()
import highway_env  # noqa: F401  # register envs


ACTIONS_ALL = {"LANE_LEFT": 0, "IDLE": 1, "LANE_RIGHT": 2, "FASTER": 3, "SLOWER": 4}

MAIN_EDGES = {("a", "b"), ("b", "c"), ("c", "d")}
RAMP_EDGES = {("j", "k"), ("k", "b"), ("m", "c")}


def _timestamp() -> str:
    """生成形如 20260131_174500 的时间戳字符串，用于区分采集批次。"""
    return time.strftime("%Y%m%d_%H%M%S", time.localtime())


def compute_action_mask(env) -> np.ndarray:
    """为每个受控车辆计算当前动作可用性 mask（在 env.step() 之前调用）。

    返回形状为 (n_agents, n_actions) 的 0/1 数组，其中 1 表示该离散动作在当前时刻可用。
    """
    n_agents = len(env.controlled_vehicles)
    n_a = int(getattr(env, "n_a", 5))
    masks = np.zeros((n_agents, n_a), dtype=np.uint8)
    for i, v in enumerate(env.controlled_vehicles):
        available = env._get_available_actions(v, env)
        for a in available:
            a = int(a)
            if 0 <= a < n_a:
                masks[i, a] = 1
    return masks


def fallback_action(mask_i: Sequence[int]) -> int:
    """在给定单个 agent 的 mask 时，选择一个总是合法的“兜底动作”。"""
    if int(mask_i[ACTIONS_ALL["IDLE"]]) == 1:
        return ACTIONS_ALL["IDLE"]
    for a, ok in enumerate(mask_i):
        if int(ok) == 1:
            return int(a)
    return ACTIONS_ALL["IDLE"]


@dataclass
class CollectConfig:
    """采集阶段配置：环境信息、数据规模、专家参数以及渲染/录像开关。"""
    env_id: str = "merge-multi-agent-v0"
    out_dir: str = ""
    target_agent_steps: int = 200_000
    shard_size: int = 100_000
    seed: int = 0

    traffic_densities: Tuple[int, ...] = (1, 2, 3)
    num_cav: int = 4

    desired_speed_main: float = 30.0
    desired_speed_ramp: float = 28.0
    desired_speed_yield: float = 24.0

    lane_change_cooldown_steps: int = 6

    ttc_window: float = 2.0
    ttc_horizon: float = 6.0
    x_window: float = 30.0

    comfort_acc_max: float = 3.0
    comfort_acc_min: float = -5.0
    distance_wanted: float = 10.0
    time_wanted: float = 1.5
    delta: float = 4.0
    acc_threshold: float = 0.3

    lane_change_max_braking_imposed: float = 9.0

    render: bool = False
    save_video: bool = False
    video_fps: int = 15
    video_episodes: int = 1


class ShardWriter:
    """负责将按 step 累积的样本按 shard_size 分片写入 .npz 文件。"""
    def __init__(self, out_dir: str, shard_size: int) -> None:
        self.out_dir = out_dir
        self.shard_size = int(shard_size)
        self.shard_idx = 0
        self._buf: Dict[str, List[np.ndarray]] = {}
        os.makedirs(self.out_dir, exist_ok=True)

    def _append(self, key: str, values: np.ndarray) -> None:
        if key not in self._buf:
            self._buf[key] = []
        self._buf[key].append(values)

    def add_batch(self, batch: Dict[str, np.ndarray]) -> None:
        n = None
        for k, v in batch.items():
            if n is None:
                n = int(v.shape[0])
            elif int(v.shape[0]) != n:
                raise ValueError("batch fields must share same first dimension")
            self._append(k, v)

        if self.size() >= self.shard_size:
            self.flush()

    def size(self) -> int:
        if not self._buf:
            return 0
        any_key = next(iter(self._buf.keys()))
        return int(sum(int(x.shape[0]) for x in self._buf[any_key]))

    def flush(self) -> None:
        if not self._buf:
            return
        arrays = {k: np.concatenate(chunks, axis=0) for k, chunks in self._buf.items()}
        path = os.path.join(self.out_dir, f"shard_{self.shard_idx:05d}.npz")
        np.savez_compressed(path, **arrays)
        self.shard_idx += 1
        self._buf.clear()


class SimpleRuleExpert:
    """极简专家策略，仅用于说明结构。

    - 只使用 mask 与简单的 keep-right(如果在左车道且允许，则向右变道)
    - 纵向不做控制，默认 IDLE
    """

    def act(self, env, obs: np.ndarray, masks: np.ndarray) -> Tuple[int, ...]:
        """给出当前时刻所有 CAV 的离散动作元组。"""
        actions: List[int] = []
        for i, v in enumerate(env.controlled_vehicles):
            lane_id = int(v.lane_index[2])
            mask_i = masks[i]

            # keep-right on main road: if in lane 1 and can go right -> go right
            if lane_id == 1 and int(mask_i[ACTIONS_ALL["LANE_RIGHT"]]) == 1:
                actions.append(ACTIONS_ALL["LANE_RIGHT"])
            else:
                actions.append(fallback_action(mask_i))
        return tuple(actions)


class MergeRuleExpert:
    """基于 IDM + MOBIL + 几何礼让规则的 merge 专家策略。

    - 几何触发礼让：主路右车道在合流区附近根据 TTC/相对位置判断是否进入礼让模式
    - 纵向：用 IDM 计算连续加速度，再离散成 FASTER / SLOWER / IDLE
    - 横向：用 MOBIL 检查变道是否会让目标车道后车急刹，不安全则禁止变道
    - 冷却：变道后若干步内禁止再次变道，防止左右来回抖动
    """
    def __init__(self, cfg: CollectConfig) -> None:
        self.cfg = cfg
        self._cooldown: Dict[int, int] = {}

    def reset_episode(self, env) -> None:
        """在每个 episode 开始时重置变道冷却，并标记 CAV 是否从匝道起步。"""
        self._cooldown.clear()
        for v in env.controlled_vehicles:
            vid = int(v.id)
            self._cooldown[vid] = 0
            try:
                v.started_on_ramp = tuple(v.lane_index[0:2]) in RAMP_EDGES
            except Exception:
                v.started_on_ramp = False

    def _merge_x_end(self, env) -> float:
        ends = getattr(env, "ends", [220, 100, 100, 100])
        return float(sum(ends[:3]))

    def _pre_merge_zone(self, env, ego) -> bool:
        edge = tuple(ego.lane_index[0:2])
        if edge == ("b", "c"):
            return True
        if edge == ("a", "b"):
            ends = getattr(env, "ends", [220, 100, 100, 100])
            return float(ego.position[0]) > float(ends[0])
        return False

    def _should_yield(self, env, ego) -> bool:
        """判断主路右车道上的车是否需要对匝道来车进入“礼让模式”。"""
        edge = tuple(ego.lane_index[0:2])
        lane_id = int(ego.lane_index[2])
        if edge not in MAIN_EDGES:
            return False
        if lane_id != 0:
            return False
        if not self._pre_merge_zone(env, ego):
            return False

        x_end = self._merge_x_end(env)
        ego_x = float(ego.position[0])
        ego_v = max(float(ego.speed), 0.1)
        if ego_x >= x_end:
            return False
        t_ego = (x_end - ego_x) / ego_v
        if t_ego > float(self.cfg.ttc_horizon):
            return False

        for ov in env.road.vehicles:
            if ov is ego or getattr(ov, "crashed", False):
                continue
            oedge = tuple(ov.lane_index[0:2])
            if oedge not in RAMP_EDGES:
                continue
            ox = float(ov.position[0])
            if abs(ox - ego_x) > float(self.cfg.x_window):
                continue
            ov_v = max(float(ov.speed), 0.1)
            if ox >= x_end:
                continue
            t_ramp = (x_end - ox) / ov_v
            if t_ramp > float(self.cfg.ttc_horizon):
                continue
            if abs(t_ego - t_ramp) < float(self.cfg.ttc_window):
                return True
        return False

    def _idm_desired_gap(self, ego, front) -> float:
        d0 = float(self.cfg.distance_wanted)
        tau = float(self.cfg.time_wanted)
        a = float(self.cfg.comfort_acc_max)
        b = float(self.cfg.comfort_acc_min)
        ab = -a * b
        dv = float(np.dot(ego.velocity - front.velocity, ego.direction))
        return d0 + float(ego.speed) * tau + float(ego.speed) * dv / (2.0 * np.sqrt(max(ab, 1e-6)))

    def _idm_acceleration(self, ego, front=None, v0: float = 30.0) -> float:
        """IDM 纵向加速度模型：根据期望速度、当前速度和前车距离计算连续加速度。"""
        v = max(float(ego.speed), 0.0)
        v0 = max(float(v0), 0.1)
        a = float(self.cfg.comfort_acc_max)
        acc = a * (1.0 - (v / v0) ** float(self.cfg.delta))
        if front is not None:
            d = max(float(ego.lane_distance_to(front)), 0.1)
            s_star = self._idm_desired_gap(ego, front)
            acc -= a * (s_star / d) ** 2
        return float(acc)

    def _mobil_safe(self, env, ego, target_lane_index: Tuple[str, str, int]) -> bool:
        """MOBIL 风格安全检查：目标车道后车在 ego 并入后是否会出现过大的制动。"""
        new_preceding, new_following = env.road.neighbour_vehicles(ego, target_lane_index)
        if new_following is None:
            return True

        v0_nf = float(getattr(new_following, "target_speed", self.cfg.desired_speed_main))
        a_nf_pred = self._idm_acceleration(new_following, front=ego, v0=v0_nf)
        return a_nf_pred > -float(self.cfg.lane_change_max_braking_imposed)

    def _speed_action(self, env, ego, mask_i: Sequence[int], v0: float) -> int:
        """将 IDM 连续加速度离散化为 FASTER / SLOWER / IDLE。"""
        front, _ = env.road.neighbour_vehicles(ego)
        a_idm = self._idm_acceleration(ego, front=front, v0=v0)

        if a_idm > float(self.cfg.acc_threshold) and int(mask_i[ACTIONS_ALL["FASTER"]]) == 1:
            return ACTIONS_ALL["FASTER"]
        if a_idm < -float(self.cfg.acc_threshold) and int(mask_i[ACTIONS_ALL["SLOWER"]]) == 1:
            return ACTIONS_ALL["SLOWER"]
        return fallback_action(mask_i)

    def act(self, env, obs: np.ndarray, masks: np.ndarray) -> Tuple[int, ...]:
        actions: List[int] = []

        if not self._cooldown:
            self.reset_episode(env)

        for i, ego in enumerate(env.controlled_vehicles):
            vid = int(ego.id)
            mask_i = masks[i]
            edge = tuple(ego.lane_index[0:2])
            lane_id = int(ego.lane_index[2])

            cooldown = int(self._cooldown.get(vid, 0))
            lane_change_allowed = cooldown <= 0

            is_main = edge in MAIN_EDGES
            is_ramp = edge in RAMP_EDGES

            yield_mode = False
            if is_main:
                yield_mode = self._should_yield(env, ego)

            # yield: main road right lane -> go left if safe
            if is_main and lane_id == 0 and yield_mode and lane_change_allowed:
                if int(mask_i[ACTIONS_ALL["LANE_RIGHT"]]) == 1:
                    target = (ego.lane_index[0], ego.lane_index[1], lane_id + 1)
                    if self._mobil_safe(env, ego, target):
                        actions.append(ACTIONS_ALL["LANE_RIGHT"])
                        self._cooldown[vid] = int(self.cfg.lane_change_cooldown_steps)
                        continue

                a = self._speed_action(env, ego, mask_i, v0=float(self.cfg.desired_speed_yield))
                actions.append(int(a))
                continue

            # keep-right: left lane -> go right if safe
            if is_main and lane_id == 1 and lane_change_allowed:
                if int(mask_i[ACTIONS_ALL["LANE_LEFT"]]) == 1:
                    target = (ego.lane_index[0], ego.lane_index[1], lane_id - 1)
                    if self._mobil_safe(env, ego, target):
                        actions.append(ACTIONS_ALL["LANE_LEFT"])
                        self._cooldown[vid] = int(self.cfg.lane_change_cooldown_steps)
                        continue

            v0 = float(self.cfg.desired_speed_main if is_main else self.cfg.desired_speed_ramp)
            a = self._speed_action(env, ego, mask_i, v0=v0)

            # prevent ramp vehicles from proposing lane left (if ever available)
            if is_ramp and int(a) == ACTIONS_ALL["LANE_RIGHT"]:
                a = fallback_action(mask_i)

            actions.append(int(a))

        # cooldown tick
        for k in list(self._cooldown.keys()):
            if int(self._cooldown[k]) > 0:
                self._cooldown[k] = int(self._cooldown[k]) - 1

        return tuple(actions)


def collect_expert_data(cfg: CollectConfig) -> None:
    """主采集函数：循环与环境交互，写入 .npz 分片和 episodes.jsonl。"""
    if not cfg.out_dir:
        cfg.out_dir = os.path.join(_repo_root(), "expert_data", f"merge_expert_{_timestamp()}")
    os.makedirs(cfg.out_dir, exist_ok=True)

    meta = {
        "env_id": cfg.env_id,
        "target_agent_steps": int(cfg.target_agent_steps),
        "shard_size": int(cfg.shard_size),
        "seed": int(cfg.seed),
        "traffic_densities": list(cfg.traffic_densities),
        "num_cav": int(cfg.num_cav),
        "actions": ACTIONS_ALL,
        "time": _timestamp(),
    }
    with open(os.path.join(cfg.out_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # 创建环境实例，并打开动作 mask 与安全监督
    env = gym.make(cfg.env_id)
    env.config["action_masking"] = True
    env.config["safety_guarantee"] = True

    rng = np.random.RandomState(cfg.seed)
    writer = ShardWriter(cfg.out_dir, cfg.shard_size)
    expert = MergeRuleExpert(cfg)

    video_writer = None
    if bool(cfg.save_video):
        try:
            import imageio  # type: ignore
        except Exception as e:
            raise ImportError("save_video requires imageio. Please install imageio in your env.") from e
        video_path = os.path.join(cfg.out_dir, "rollout.mp4")
        video_writer = imageio.get_writer(video_path, fps=int(cfg.video_fps))

    total_agent_steps = 0
    episode_id = 0
    episodes_jsonl = os.path.join(cfg.out_dir, "episodes.jsonl")

    try:
        # 不断采集直到达到目标的 agent-step 数量
        while total_agent_steps < int(cfg.target_agent_steps):
            env.config["traffic_density"] = int(rng.choice(cfg.traffic_densities))

            obs, _ = env.reset(is_training=True, testing_seeds=int(cfg.seed + episode_id), num_CAV=int(cfg.num_cav))
            obs = np.asarray(obs, dtype=np.float32)

            expert.reset_episode(env)

            done = False
            t = 0
            ep_interventions = 0
            ep_agent_steps = 0

            # 单个 episode 内逐步采样
            while not done:
                if bool(cfg.render):
                    env.render()
                if video_writer is not None and int(episode_id) < int(cfg.video_episodes):
                    frame = env.render(mode="rgb_array")
                    if frame is not None:
                        video_writer.append_data(frame)

                masks = compute_action_mask(env)
                raw_action = expert.act(env, obs, masks)

                next_obs, global_reward, done, info = env.step(raw_action)
                next_obs = np.asarray(next_obs, dtype=np.float32)

            new_action = info.get("new_action", raw_action)
            if not isinstance(new_action, (tuple, list, np.ndarray)):
                new_action = tuple([int(new_action)] * len(env.controlled_vehicles))

            agents_dones = info.get("agents_dones", tuple([done] * len(env.controlled_vehicles)))

            drfi_values = info.get("drfi_values", {})

            n_agents = len(env.controlled_vehicles)
            raw_a = np.asarray(raw_action, dtype=np.int32)
            new_a = np.asarray(new_action, dtype=np.int32)
            intervened = (raw_a != new_a).astype(np.uint8)

            batch = {
                "episode_id": np.full((n_agents,), episode_id, dtype=np.int32),
                "t": np.full((n_agents,), t, dtype=np.int32),
                "agent_id": np.arange(n_agents, dtype=np.int32),
                "obs": obs.astype(np.float32),
                "mask": masks.astype(np.uint8),
                "raw_action": raw_a,
                "new_action": new_a,
                "intervened": intervened,
                "agent_done": np.asarray(agents_dones, dtype=np.uint8),
                "done": np.full((n_agents,), int(done), dtype=np.uint8),
                "edge": np.asarray(["%s-%s" % tuple(v.lane_index[0:2]) for v in env.controlled_vehicles], dtype=np.dtype("U8")),
                "lane_id": np.asarray([int(v.lane_index[2]) for v in env.controlled_vehicles], dtype=np.int8),
                "x": np.asarray([float(v.position[0]) for v in env.controlled_vehicles], dtype=np.float32),
                "y": np.asarray([float(v.position[1]) for v in env.controlled_vehicles], dtype=np.float32),
                "speed": np.asarray([float(v.speed) for v in env.controlled_vehicles], dtype=np.float32),
                "drfi": np.asarray([float(drfi_values.get(int(v.id), 0.0)) for v in env.controlled_vehicles], dtype=np.float32),
            }

            ep_interventions += int(intervened.sum())
            ep_agent_steps += int(n_agents)
            total_agent_steps += int(n_agents)

            writer.add_batch(batch)

            obs = next_obs
            t += 1

        collision = bool(any(getattr(v, "crashed", False) for v in env.controlled_vehicles))
        intervention_rate = float(ep_interventions) / float(max(ep_agent_steps, 1))

        with open(episodes_jsonl, "a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "episode_id": int(episode_id),
                        "traffic_density": int(env.config.get("traffic_density", -1)),
                        "steps": int(t),
                        "agent_steps": int(ep_agent_steps),
                        "collision": bool(collision),
                        "intervention_rate": float(intervention_rate),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

            episode_id += 1
    finally:
        writer.flush()
        env.close()
        if video_writer is not None:
            try:
                video_writer.close()
            except Exception:
                pass


@dataclass
class CleanConfig:
    """清洗阶段配置:过滤阈值、IDLE 下采样与 episode 切分比例。"""
    in_dir: str
    out_dir: str
    max_intervention_rate: float = 0.30
    drop_collision_episodes: bool = True
    drop_intervened_steps: bool = False
    idle_max_ratio: Optional[float] = None
    intervened_weight: float = 0.3
    seed: int = 0

    train_ratio: float = 0.8
    val_ratio: float = 0.1


def _read_episodes_jsonl(path: str) -> List[dict]:
    episodes = []
    if not os.path.exists(path):
        return episodes
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            episodes.append(json.loads(line))
    return episodes


def _list_shards(in_dir: str) -> List[str]:
    files = []
    for name in os.listdir(in_dir):
        if name.startswith("shard_") and name.endswith(".npz"):
            files.append(os.path.join(in_dir, name))
    files.sort()
    return files


def _load_npz(path: str) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def clean_dataset(cfg: CleanConfig) -> None:
    """离线清洗采集到的数据：

    1. 基于 episodes.jsonl 过滤掉碰撞多/干预率高的 episode
    2. 可选地丢弃有干预的样本、或对 IDLE 动作做下采样
    3. 输出新的 shard_*.npz、train/val/test 切分以及清洗统计
    """
    os.makedirs(cfg.out_dir, exist_ok=True)

    episodes_path = os.path.join(cfg.in_dir, "episodes.jsonl")
    episodes = _read_episodes_jsonl(episodes_path)
    if not episodes:
        raise FileNotFoundError(f"episodes.jsonl not found in {cfg.in_dir}")

    keep_episode_ids = set()
    for ep in episodes:
        if cfg.drop_collision_episodes and bool(ep.get("collision", False)):
            continue
        if float(ep.get("intervention_rate", 0.0)) > float(cfg.max_intervention_rate):
            continue
        keep_episode_ids.add(int(ep["episode_id"]))

    shards = _list_shards(cfg.in_dir)
    writer = ShardWriter(cfg.out_dir, shard_size=200_000)

    rng = np.random.RandomState(cfg.seed)
    idle_keep_prob = 1.0
    if cfg.idle_max_ratio is not None:
        idle_action = int(ACTIONS_ALL["IDLE"])
        n_idle = 0
        n_non_idle = 0
        for sp in shards:
            batch = _load_npz(sp)
            ep_ids = batch["episode_id"].astype(np.int32)
            keep = np.isin(ep_ids, np.array(sorted(list(keep_episode_ids)), dtype=np.int32))
            if cfg.drop_intervened_steps:
                keep = keep & (batch["intervened"].astype(np.uint8) == 0)
            if not np.any(keep):
                continue
            a = batch["new_action"].astype(np.int32)[keep]
            n_idle += int(np.sum(a == idle_action))
            n_non_idle += int(np.sum(a != idle_action))

        r = float(cfg.idle_max_ratio)
        if n_idle > 0 and r > 0.0 and r < 1.0:
            idle_keep_prob = min(1.0, (r * float(n_non_idle)) / (max(1.0 - r, 1e-6) * float(n_idle)))

    kept_steps = 0
    for sp in shards:
        batch = _load_npz(sp)
        ep_ids = batch["episode_id"].astype(np.int32)
        keep = np.isin(ep_ids, np.array(sorted(list(keep_episode_ids)), dtype=np.int32))
        if cfg.drop_intervened_steps:
            keep = keep & (batch["intervened"].astype(np.uint8) == 0)

        if cfg.idle_max_ratio is not None and idle_keep_prob < 1.0:
            a = batch["new_action"].astype(np.int32)
            is_idle = a == int(ACTIONS_ALL["IDLE"])
            idle_draw = rng.rand(int(a.shape[0])) < float(idle_keep_prob)
            keep = keep & (~is_idle | idle_draw)

        if not np.any(keep):
            continue

        filtered = {k: v[keep] for k, v in batch.items()}
        if "intervened" in filtered:
            filtered["sample_weight"] = np.where(
                filtered["intervened"].astype(np.uint8) == 1,
                float(cfg.intervened_weight),
                1.0,
            ).astype(np.float32)
        writer.add_batch(filtered)
        kept_steps += int(filtered["episode_id"].shape[0])

    writer.flush()

    # episode-level split by ids
    ids = np.array(sorted(list(keep_episode_ids)), dtype=np.int32)
    rng.shuffle(ids)

    n = int(ids.shape[0])
    n_train = int(n * float(cfg.train_ratio))
    n_val = int(n * float(cfg.val_ratio))

    split = {
        "train": ids[:n_train].tolist(),
        "val": ids[n_train : n_train + n_val].tolist(),
        "test": ids[n_train + n_val :].tolist(),
    }
    with open(os.path.join(cfg.out_dir, "split_episode_ids.json"), "w", encoding="utf-8") as f:
        json.dump(split, f, ensure_ascii=False, indent=2)

    stats = {
        "kept_episode_count": int(len(keep_episode_ids)),
        "kept_agent_steps": int(kept_steps),
    }
    with open(os.path.join(cfg.out_dir, "clean_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)


def _build_parser() -> argparse.ArgumentParser:
    """构建命令行解析器，支持 collect / clean 两个子命令。"""
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")

    p_collect = sub.add_parser("collect")
    p_collect.add_argument("--out", type=str, default="")
    p_collect.add_argument("--steps", type=int, default=200_000)
    p_collect.add_argument("--shard", type=int, default=100_000)
    p_collect.add_argument("--seed", type=int, default=0)
    p_collect.add_argument("--num-cav", type=int, default=4)
    p_collect.add_argument("--traffic", type=str, default="1,2,3")
    p_collect.add_argument("--env-id", type=str, default="merge-multi-agent-v0")
    p_collect.add_argument("--render", action="store_true")
    p_collect.add_argument("--video", action="store_true")
    p_collect.add_argument("--video-fps", type=int, default=15)
    p_collect.add_argument("--video-episodes", type=int, default=1)

    p_clean = sub.add_parser("clean")
    p_clean.add_argument("--in", dest="in_dir", type=str, required=True)
    p_clean.add_argument("--out", dest="out_dir", type=str, required=True)
    p_clean.add_argument("--max-intervention", type=float, default=0.30)
    p_clean.add_argument("--keep-intervened", action="store_true")
    p_clean.add_argument("--drop-intervened", action="store_true")
    p_clean.add_argument("--keep-collision", action="store_true")
    p_clean.add_argument("--idle-max-ratio", type=float, default=None)
    p_clean.add_argument("--intervened-weight", type=float, default=0.3)
    p_clean.add_argument("--seed", type=int, default=0)

    return parser


def main() -> None:
    """脚本入口：解析命令行并分派到 collect 或 clean。"""
    parser = _build_parser()
    args = parser.parse_args()

    if getattr(args, "cmd", None) is None:
        parser.print_help()
        raise SystemExit(2)

    if args.cmd == "collect":
        traffic = tuple(int(x) for x in args.traffic.split(",") if x.strip() != "")
        cfg = CollectConfig(
            env_id=args.env_id,
            out_dir=args.out,
            target_agent_steps=int(args.steps),
            shard_size=int(args.shard),
            seed=int(args.seed),
            traffic_densities=traffic,
            num_cav=int(args.num_cav),
            render=bool(args.render),
            save_video=bool(args.video),
            video_fps=int(args.video_fps),
            video_episodes=int(args.video_episodes),
        )
        collect_expert_data(cfg)
        return

    if args.cmd == "clean":
        cfg = CleanConfig(
            in_dir=args.in_dir,
            out_dir=args.out_dir,
            max_intervention_rate=float(args.max_intervention),
            drop_collision_episodes=not bool(args.keep_collision),
            drop_intervened_steps=bool(args.drop_intervened),
            idle_max_ratio=args.idle_max_ratio,
            intervened_weight=float(args.intervened_weight),
            seed=int(args.seed),
        )
        clean_dataset(cfg)
        return


if __name__ == "__main__":
    main()
