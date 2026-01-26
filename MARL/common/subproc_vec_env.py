import multiprocessing as mp
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


def make_gym_env(env_id: str, env_config: Dict[str, Any]):
    import gym
    import highway_env

    env = gym.make(env_id)
    env.config.update(env_config)
    if 'seed' in env.config:
        try:
            env.seed = env.config['seed']
            env.unwrapped.seed = env.config['seed']
        except Exception:
            pass
    return env


def _worker(remote, parent_remote, make_env: Callable[[], Any]):
    parent_remote.close()
    env = make_env()
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == 'reset':
                obs, action_mask = env.reset(**data)
                remote.send((obs, action_mask))
            elif cmd == 'step':
                obs, reward, done, info = env.step(data)
                remote.send((obs, reward, done, info))
            elif cmd == 'get_collision':
                remote.send(bool(any(v.crashed for v in env.controlled_vehicles)))
            elif cmd == 'close':
                try:
                    env.close()
                finally:
                    remote.close()
                break
            elif cmd == 'get_attr':
                remote.send(getattr(env, data))
            elif cmd == 'set_config':
                env.config.update(data)
                if isinstance(data, dict) and 'seed' in data:
                    try:
                        env.seed = env.config.get('seed', env.seed)
                        env.unwrapped.seed = env.seed
                    except Exception:
                        pass
                remote.send(True)
            else:
                raise RuntimeError(f'Unknown cmd: {cmd}')
    except KeyboardInterrupt:
        pass


class SubprocVecEnv:
    def __init__(
        self,
        make_env_fns: Sequence[Callable[[], Any]],
    ):
        self.num_envs = len(make_env_fns)
        ctx = mp.get_context('spawn')
        self.remotes, self.work_remotes = zip(*[ctx.Pipe() for _ in range(self.num_envs)])
        self.ps = [
            ctx.Process(target=_worker, args=(work_remote, remote, make_env_fn), daemon=True)
            for (work_remote, remote, make_env_fn) in zip(self.work_remotes, self.remotes, make_env_fns)
        ]
        for p in self.ps:
            p.start()
        for wr in self.work_remotes:
            wr.close()

        self.n_s = self.get_attr('n_s')
        self.n_a = self.get_attr('n_a')

    def set_config(self, config: Dict[str, Any]) -> None:
        for remote in self.remotes:
            remote.send(('set_config', config))
        for remote in self.remotes:
            remote.recv()

    def set_config_at(self, index: int, config: Dict[str, Any]) -> None:
        remote = self.remotes[index]
        remote.send(('set_config', config))
        remote.recv()

    def get_attr(self, name: str):
        self.remotes[0].send(('get_attr', name))
        return self.remotes[0].recv()

    def reset(self, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
        for remote in self.remotes:
            remote.send(('reset', kwargs))
        results = [remote.recv() for remote in self.remotes]

        target_n_agents = results[0][0].shape[0]
        aligned = list(results)
        for i, (obs_i, mask_i) in enumerate(aligned):
            tries = 0
            while obs_i.shape[0] != target_n_agents and tries < 50:
                obs_i, mask_i = self.reset_at(i, **kwargs)
                tries += 1
            if obs_i.shape[0] != target_n_agents:
                raise RuntimeError(
                    f"SubprocVecEnv.reset: cannot align n_agents for env {i}, "
                    f"got {obs_i.shape[0]}, target {target_n_agents}"
                )
            aligned[i] = (obs_i, mask_i)

        obs, masks = zip(*aligned)
        return np.stack(obs, axis=0), np.stack(masks, axis=0)

    def reset_at(self, index: int, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
        remote = self.remotes[index]
        remote.send(('reset', kwargs))
        obs, mask = remote.recv()
        return obs, mask

    def step(self, actions: Sequence[Any]):
        for remote, action in zip(self.remotes, actions):
            remote.send(('step', action))
        results = [remote.recv() for remote in self.remotes]
        obs, reward, done, info = zip(*results)
        return np.stack(obs, axis=0), np.asarray(reward), np.asarray(done, dtype=bool), list(info)

    def get_collisions(self) -> np.ndarray:
        for remote in self.remotes:
            remote.send(('get_collision', None))
        results = [remote.recv() for remote in self.remotes]
        return np.asarray(results, dtype=bool)

    def close(self):
        for remote in self.remotes:
            remote.send(('close', None))
        for p in self.ps:
            p.join(timeout=1)
