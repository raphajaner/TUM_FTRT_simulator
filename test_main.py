from __future__ import annotations

import os
import sys
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf, open_dict

REPO_ROOT = Path(__file__).resolve().parent
SIMULATOR_ROOT = REPO_ROOT / 'simulator'
if str(SIMULATOR_ROOT) not in sys.path:
    sys.path.insert(0, str(SIMULATOR_ROOT))

from f110_gym.envs import F110Env  # noqa: E402


def available_maps(maps_root: Path) -> list[str]:
    return sorted(path.name for path in maps_root.iterdir() if path.is_dir())


def detect_map_ext(track_dir: Path, map_name: str) -> str:
    for ext in ('.png', '.pgm'):
        if (track_dir / f'{map_name}{ext}').exists():
            return ext
    raise FileNotFoundError(f'Could not find {map_name}.png or {map_name}.pgm in {track_dir}.')


@hydra.main(version_base=None, config_path='configs/', config_name='config')
def main(cfg: DictConfig) -> int:
    env_cfg = cfg
    map_name = cfg.maps.maps_train[0]

    env = F110Env(
        config=env_cfg,
        map_names=[map_name],
        seed=int(cfg.seed),
        render_mode="human" if cfg.render else None,
    )

    action = np.array([[0.0, 1.0]])

    obs, _ = env.reset()
    print(f"Pose: x={obs['pose_x'][0]:.2f}, y={obs['pose_y'][0]:.2f}, yaw={obs['pose_psi'][0]:.2f}")

    for step in range(1, 400):
        obs, reward, terminated, truncated, _ = env.step(action)
        print(f"Pose: x={obs['pose_x'][0]:.2f}, y={obs['pose_y'][0]:.2f}, yaw={obs['pose_psi'][0]:.2f}")

        if terminated or truncated:
            print('Episode finished.')
            break

    print("Finished testing main.py")


if __name__ == '__main__':
    main()
