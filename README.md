# PSO CartPole

A Python experiment applying Particle Swarm Optimization (PSO) to Gym's CartPole-v0 task.

The controller is a linear policy. It calculates the dot product of the four-element environment observation and a candidate weight vector, then chooses action 1 when the result is positive and action 0 otherwise. PSO searches for weights that maximize average episode length.

## Algorithm

- Each particle represents four policy weights.
- Fitness is the average number of steps over 100 episodes.
- Particle velocity uses inertia, personal-best attraction, and global-best attraction.
- Each weight is constrained to [0, 1]; an out-of-range value is replaced with a random value.
- After optimization, the best weights are evaluated in 10 rendered episodes.

Parameters in `PSO_CartPole-v0.py`:

| Parameter | Default | Description |
| --- | ---: | --- |
| `dimensions` | 4 | Number of policy weights |
| `SwarmSize` | 5 | Number of particles |
| `maxIter` | 100 | Maximum PSO iterations |
| `c1`, `c2` | 2 | Personal/global acceleration coefficients |
| `_w` | 1 | Initial inertia weight |
| `wDamp` | 0.9 | Inertia damping factor |

## Requirements and installation

- Python
- NumPy
- OpenAI Gym providing the legacy `CartPole-v0` environment API

```bash
python -m pip install numpy gym
```

The code expects the older API: `reset()` returns an observation and `step()` returns four values. Newer Gym and Gymnasium versions use a different API. Use a compatible legacy release or adapt the environment calls before using a newer release.

## Run

```bash
python PSO_CartPole-v0.py
```

Optimization starts when the script is executed. It prints the global-best fitness and weights after each iteration, then renders 10 evaluation episodes. Rendering requires a graphical environment.

## Project structure

- `PSO_CartPole-v0.py` — environment setup, fitness evaluation, PSO loop, and final evaluation.
- `README.md` — project documentation.
- `LICENSE` — license terms.

## Limitations

- Each fitness evaluation runs 100 episodes, so a full optimization can be computationally expensive.
- The project uses the deprecated `CartPole-v0` identifier and legacy Gym API.
- Random initialization and environment episodes are not seeded, so results can vary.
- The controller is a simple linear threshold policy, not a general-purpose reinforcement-learning framework.
- Optimization runs at module level; importing this script also starts the experiment.

## License

See [LICENSE](LICENSE).
