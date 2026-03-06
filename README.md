# TUM FTRT Simulator

Custom F1TENTH simulator version maintained by the **TUM FTRT team**.

## What is different in this version?

- **Faster lidar raytracing** via the vectorized DDA implementation in `f110_gym/envs/laser_models.py`
- **Magic tire lateral dynamics** via the Pacejka-based model in `f110_gym/envs/dynamic_models_magic_tire.py`
- **Hydra-based configuration** for experiments and demos

## Maps

The repository includes a set of maps in `maps/`.
Each map typically contains:

- `<map>.yaml`
- `<map>.png` or `<map>.pgm`
- `<map>_centerline.csv`
- `<map>_raceline.csv`

Default map groups are defined in `configs/maps.yaml`.
Custom random maps can be generated with `random_track_generator.py`.

## Quick start

Install the simulator in editable mode:

```bash
pip install -e simulator
```

Run the visualization demo:

```bash
python test_main.py
```

## Notes

- This is a **TUM FTRT custom version**, not a plain upstream mirror.
- The simulator package lives in `simulator/`.
- The top-level demo uses the repository configs and maps directly.
