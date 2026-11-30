import gymnasium as gym
from gymnasium import spaces
from gridworld import GridWorld, shaping_bonus

class MazeEnv(gym.Env):
    metadata = {'render_modes': []}
    
    def __init__(self, depth=0, noise=0.0):
        super().__init__()
        self.world = GridWorld(depth, noise)
        self.observation_space = spaces.Discrete(self.world.n_states)
        self.action_space = spaces.Discrete(4)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self.world.reset(seed)

    def step(self, action):
        return self.world.step(int(action))

class RewardShaping(gym.Wrapper):
    def __init__(self, env, method, gamma=0.99, scale=0.1):
        super().__init__(env)
        self.method, self.gamma, self.scale = method, gamma, scale

    def reset(self, **kwargs):
        self.state, info = self.env.reset(**kwargs)
        return self.state, info

    def step(self, action):
        nxt, reward, terminated, truncated, info = self.env.step(action)
        bonus = shaping_bonus(self.env.unwrapped.world, self.state, nxt,
                              self.method, self.gamma, self.scale)
        self.state = nxt
        return nxt, reward + bonus, terminated, truncated, {**info, 
                                                            'base_reward': reward, 
                                                            'shaping_bonus': bonus}
