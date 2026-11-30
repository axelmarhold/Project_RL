from collections import deque
import numpy as np

ACTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))
METHODS = ('none', 'naive', 'pbrs_manhattan', 'pbrs_shortest')

class GridWorld:
    def __init__(self, depth=0, noise=0.0):
        if not 0 <= depth <= 10 or not 0 <= noise <= 1:
            raise ValueError('depth must be 0..10 and noise 0..1')
        
        self.rows, self.cols = 9, 15
        self.start, self.goal = (4, 1), (4, 13)
        self.noise = noise
        self.walls = {(r, c) for r in range(self.rows) for c in range(self.cols)
                      if r in (0, self.rows-1) or c in (0, self.cols-1)}

        if depth:
            tip = 2 + depth
            self.walls |= {(r, c) for r in (3, 5) for c in range(2, tip+1)}
            self.walls.add((4, tip))

        self.n_states = self.rows * self.cols
        self.distances = self._bfs()
        assert self.start in self.distances
        self.rng = np.random.default_rng()
        self.position = self.start

    def encode(self, position):
        return position[0]*self.cols + position[1]

    def decode(self, state):
        return divmod(int(state), self.cols)

    def neighbor(self, position, action):
        dr, dc = ACTIONS[action]
        p = (position[0]+dr, position[1]+dc)
        return position if p in self.walls else p

    def _bfs(self):
        distances = {self.goal: 0}
        queue = deque([self.goal])

        while queue:
            p = queue.popleft()
            for a in range(4):
                nxt = self.neighbor(p, a)
                if nxt not in distances:
                    distances[nxt] = distances[p] + 1
                    queue.append(nxt)

        return distances

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.position = self.start

        return self.encode(self.position), {}

    def step(self, action):
        if self.rng.random() < self.noise:
            action = int(self.rng.integers(4))

        self.position = self.neighbor(self.position, action)
        terminated = self.position == self.goal
        return self.encode(self.position), float(terminated), terminated, False, {}

    def distance(self, state, shortest=False):
        p = self.decode(state)

        if shortest:
            return self.distances[p]
        return abs(p[0]-self.goal[0]) + abs(p[1]-self.goal[1])


def shaping_bonus(world, state, next_state, method, gamma, scale):
    if method == 'none':
        return 0.0
    if method not in METHODS:
        raise ValueError(method)
    
    shortest = method == 'pbrs_shortest'
    d = world.distance(state, shortest)
    d_next = world.distance(next_state, shortest)

    if method == 'naive':
        return scale * max(0, d-d_next)

    return scale * (d - gamma*d_next)
