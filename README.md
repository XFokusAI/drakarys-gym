# Drakarys RL Environment

Pure-Python reinforcement learning environment for Drakarys Game 0 (`sim_engine.py`).

The project is live at: https://xfokus.ai/projects/drakarys

![Drakarys Promo](./artifacts/drakarys-game-0-overview.png)

## Setup

Install Python dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Basic environment usage

```python
from drakarys_env import DrakarysEnv

env = DrakarysEnv()
obs, info = env.reset()

for _ in range(100):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        obs, info = env.reset()

env.close()
```

Verify the environment with:

```bash
python3 test_env.py
```

### Training agents

#### 1. Deep Q-Network (`train_dqn.py`)

`dqn_agent.py` implements a Double DQN with experience replay and a target network over 18 macro-actions (6 team-level movement patterns: `hold`, `attack`, `defend`, `push_up`, `push_down`, `chase_ball` × 3 ball commands: `none`, `pass`, `shoot`) and a 94-dim team-relative observation encoding (including the team 0/1 indicator).

`train_dqn.py` rolls out matches in parallel across CPU worker processes (`--workers`), streams completed matches back to the main process, updates the network every `--update-every` completed matches, and runs 1 gradient step per `--train-freq` transitions:

```bash
# Train with parallel workers (default: min(cpu_count, 8) workers, update_every=2, train_freq=4)
python3 train_dqn.py --episodes 500 --workers 4

# Resume from a checkpoint
python3 train_dqn.py --resume dqn_model.pt --episodes 500 --workers 4

# Sequential single-worker run
python3 train_dqn.py --episodes 500 --workers 1
```

Key flags:
- `--workers N`: number of parallel rollout worker processes (`1` for sequential).
- `--update-every N`: trigger a network update and weight sync every `N` completed matches (default `2`).
- `--train-freq N`: run 1 gradient update every `N` collected transitions (default `4`).
- `--resume PATH`: load policy, target, optimizer, and epsilon state from a checkpoint.

#### 2. Deep Q-Network v2 — 3-3-4 Independent Groups (`train_dqn_v2.py`)

`dqn_v2_agent.py` expands the action space to **648 joint actions** (`6 × 6 × 6 × 3`) using a Branching Dueling Double DQN where the 10 outfield players move independently in 3 tactical groups matching the 4-3-3 kickoff formation: **3 forwards** (`[8, 9, 10]`), **3 midfielders** (`[5, 6, 7]`), and **4 defenders** (`[1, 2, 3, 4]`), plus 3 ball commands (`none`, `pass`, `shoot`):

```bash
python3 train_dqn_v2.py --episodes 500 --workers 4
python3 train_dqn_v2.py --resume dqn_v2_model.pt --episodes 500 --workers 4
```

#### 3. MCTS + Policy-Value Neural Network (`train_mcts.py`)

`mcts_agent.py` implements an AlphaZero-style Monte Carlo Tree Search agent with PUCT selection, progressive widening, a shared MLP policy-value network (`PolicyValueNet`), and team-symmetric state encoding so one network plays both teams via self-play:

```bash
# Run self-play training
python3 train_mcts.py --iterations 20 --games-per-iter 10 --simulations 48

# Run unit + self-play smoke tests
python3 test_mcts.py
```

#### 4. Tabular Q-learning (`train_agent.py`)

```bash
python3 train_agent.py --episodes 1000
python3 train_agent.py --agent dqn --episodes 1000 --model-path dqn_model.pt
```

### Recording and playing out matches

Pass `record=True` to `DrakarysEnv` (or `--record` to `test_env.py`, `train_agent.py`, `train_dqn.py`) to save matches as JSON files in `recordings/`:

```python
env = DrakarysEnv(record=True, record_dir="recordings", record_every=1)
```

```bash
# Record a test match
python3 test_env.py --record

# Record every 10th episode while training
python3 train_dqn.py --episodes 100 --record --record-every 10

# Open the match playout viewer (controls: Autoplay, Prev, Next, Restart, Speed)
python3 playout.py
python3 playout.py recordings/<match_file>.json
```

Keyboard shortcuts in the playout viewer: `←` / `→` step to previous/next state, `Space` toggles autoplay, `R` restarts.

### Custom agent implementation

```python
from drakarys_env import DrakarysEnv

class MyAgent:
    def get_action(self, state):
        return {
            "player_deltas": [[0, 0]] * 11,
            "pass_target": 0,
            "shoot": 0,
        }

agent = MyAgent()
env = DrakarysEnv()
state, info = env.reset()
done = False
truncated = False

while not (done or truncated):
    action = agent.get_action(state)
    state, reward, done, truncated, info = env.step(action)

env.close()
```

## Environment Details

### Observation Space

- `player_positions`: `(2, 11, 2)` — x, y coordinates for each player
- `ball_holder`: `(2,)` — `(team_idx, player_idx)` of the ball holder
- `score`: `(2,)` — goals for each team
- `state_idx`: `(1,)` — current round number
- `player_stats`: `(2, 11, 2)` — skill and speed for each player (drawn fresh per match; reproducible via `env.reset(seed=k)`)
- `player_team`: `int` — which team the agent is playing as (`0` or `1`)

### Action Space

- `player_deltas`: `(11, 2)` — `(dx, dy)` movement per player, clamped to `[-5, 5]`
- `pass_target`: `int` — player index to pass to (`0..10`)
- `shoot`: `int` — whether to shoot (`0` or `1`)

### Game Rules

- 2 teams of 11 players each (goalkeepers pinned)
- Field size: `1024 × 512`
- 20 rounds per match
- Each round resolves movement, press/interception, pass, and shot in order via `DrakarysSim`
