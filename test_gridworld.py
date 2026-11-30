import unittest
from gridworld import GridWorld, shaping_bonus

class GridTests(unittest.TestCase):
    def test_dead_end(self):
        for depth in (2, 6, 10):
            w = GridWorld(depth)
            tip = (4, depth+1)
            self.assertEqual(w.neighbor(tip, 3), tip)
            self.assertEqual(w.neighbor(tip, 0), tip)
            self.assertEqual(w.neighbor(tip, 1), tip)
            self.assertGreater(w.distances[tip], w.distances[w.start])

    def test_open(self):
        w = GridWorld(0)
        self.assertEqual(w.distances[w.start], 12)

    def test_naive_loop_and_pbrs(self):
        w = GridWorld(6)
        s, t = w.encode(w.start), w.encode((4,2))
        gamma, c = 0.99, 0.1
        naive = shaping_bonus(w,s,t,'naive',gamma,c) + gamma*shaping_bonus(w,t,s,'naive',gamma,c)
        self.assertGreater(naive, 0)
        for method in ('pbrs_manhattan','pbrs_shortest'):
            actual = shaping_bonus(w,s,t,method,gamma,c) + gamma*shaping_bonus(w,t,s,method,gamma,c)
            phi = -c*w.distance(s, method=='pbrs_shortest')
            self.assertAlmostEqual(actual, (gamma**2-1)*phi)
            
    def test_goal(self):
        w=GridWorld(0)
        w.position=(4,12)
        _, reward, done, truncated, _=w.step(3)
        self.assertEqual(reward,1)
        self.assertTrue(done)
        self.assertFalse(truncated)

if __name__ == '__main__':
    unittest.main()
