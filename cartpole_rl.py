import copy, math, random, sys
from collections import defaultdict, deque
import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, kl_divergence

GAMMA, LR = 0.99, 2.5e-4
env = gym.make('CartPole-v1')   # state 숫자 4개, action 2개, 500 step에서 끊긴다

def net(n_out, n_in=4):
    return nn.Sequential(nn.Linear(n_in, 120), nn.ReLU(),
                         nn.Linear(120, 84), nn.ReLU(), nn.Linear(84, n_out))

def stack(rows):   # (s, a, r, ...) 여러 줄을 항목마다 tensor 하나로
    return [torch.stack(c) if torch.is_tensor(c[0]) else torch.tensor(c) for c in zip(*rows)]

def update(opt, loss):
    opt.zero_grad(); loss.backward(); opt.step()

class Agent:   # 방법마다 이 네 곳만 바꾼다
    seed = None
    def act(self, s): return random.randrange(2)
    def step(self, s, a, r, s2, g, over): pass
    def end(self): pass

def run(agent, episodes):
    scores = []
    for _ in range(episodes):
        s, over, score = torch.tensor(env.reset(seed=agent.seed)[0]), False, 0
        while not over:
            a = agent.act(s)
            s2, r, done, cut, _ = env.step(a)
            s2, over = torch.tensor(s2), done or cut
            g = 0.0 if done else GAMMA   # 넘어졌으면 뒤가 없다. 시간이 끊긴 것은 뒤가 있다
            agent.step(s, a, r, s2, g, over)
            s, score = s2, score + r
        agent.end()
        scores.append(score)
    return scores


class QLearning(Agent):
    def __init__(self):
        self.Q, self.eps, self.alpha = defaultdict(lambda: [0.0, 0.0]), 0.1, 0.1
    def key(self, s):   # 숫자 4개를 저마다 8칸으로 자른다
        lim = (2.4, 3.0, 0.21, 3.5)
        return tuple(min(7, max(0, int((x / m + 1) * 4))) for x, m in zip(s.tolist(), lim))
    def act(self, s):
        q = self.Q[self.key(s)]
        return random.randrange(2) if random.random() < self.eps else q.index(max(q))
    def next_value(self, s2):
        return max(self.Q[self.key(s2)])
    def step(self, s, a, r, s2, g, over):
        q = self.Q[self.key(s)]
        q[a] += self.alpha * (r + g * self.next_value(s2) - q[a])

class Sarsa(QLearning):
    next_a = None
    def act(self, s):
        a = super().act(s) if self.next_a is None else self.next_a
        self.next_a = None
        return a
    def next_value(self, s2):   # 다음에 정말로 할 action을 먼저 고른다
        self.next_a = super().act(s2)
        return self.Q[self.key(s2)][self.next_a]
    def end(self):
        self.next_a = None


class DQN(Agent):
    start, every, batch = 10_000, 10, 128
    def __init__(self):
        self.q = self.make()
        self.q_old = copy.deepcopy(self.q)   # target network
        self.opt = torch.optim.Adam(self.q.parameters(), LR)
        self.buf, self.t, self.n = deque(maxlen=10_000), 0, 0
    def make(self):
        return net(2)
    def act(self, s):
        eps = max(0.05, 1 - 0.95 * self.t / 250_000)
        if random.random() < eps: return random.randrange(2)
        with torch.no_grad(): return self.q(s[None]).argmax().item()
    def step(self, s, a, r, s2, g, over):
        self.store((s, a, r, s2, g))
        self.t += 1
        if self.t > self.start and self.t % self.every == 0: self.learn()
    def store(self, row):
        self.buf.append(row)
    def next_value(self, s2):
        return self.q_old(s2).max(1).values
    def losses(self, s, a, r, s2, g):
        with torch.no_grad(): y = r + g * self.next_value(s2)
        return (y - self.q(s).gather(1, a[:, None])[:, 0]) ** 2
    def learn(self):
        rows = random.sample(self.buf, self.batch)
        update(self.opt, self.losses(*stack(rows)).mean())
        self.sync()
    def sync(self):
        self.n += 1
        if self.n % 50 == 0: self.q_old.load_state_dict(self.q.state_dict())

class DoubleDQN(DQN):
    def next_value(self, s2):
        a = self.q(s2).argmax(1, keepdim=True)   # 고르는 것은 배우는 network
        return self.q_old(s2).gather(1, a)[:, 0]   # 값을 매기는 것은 target network

class DuelingNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(4, 120), nn.ReLU(), nn.Linear(120, 84), nn.ReLU())
        self.v, self.adv = nn.Linear(84, 1), nn.Linear(84, 2)
    def forward(self, s):
        h = self.f(s)
        adv = self.adv(h)
        return self.v(h) + adv - adv.mean(1, keepdim=True)

class DuelingDQN(DQN):
    def make(self):
        return DuelingNet()

class PER(DQN):
    def __init__(self):
        super().__init__()
        self.pr, self.top = deque(maxlen=10_000), 1.0   # 줄마다 얼마나 빗나갔는지
    def store(self, row):
        self.buf.append(row)
        self.pr.append(self.top)   # 새 줄은 한 번은 뽑히게 가장 큰 값
    def priority(self, l):
        return l.sqrt()   # |TD error|
    def learn(self):
        p = torch.tensor(self.pr) ** 0.5
        p = p / p.sum()
        i = torch.multinomial(p, self.batch, replacement=True)
        beta = min(1.0, 0.4 + 0.6 * self.t / 500_000)
        w = (len(p) * p[i]) ** -beta   # 자주 뽑힌 만큼 덜 반영
        l = self.losses(*stack([self.buf[k] for k in i.tolist()]))
        update(self.opt, (w / w.max() * l).mean())
        for k, v in zip(i.tolist(), (self.priority(l.detach()) + 1e-6).tolist()):
            self.pr[k], self.top = v, max(self.top, v)
        self.sync()

class Noisy(nn.Module):   # weight마다 noise의 크기를 함께 배운다
    def __init__(self, i, o):
        super().__init__()
        self.l = nn.Linear(i, o)
        self.w = nn.Parameter(torch.full((o, i), 0.5 / i ** 0.5))
        self.b = nn.Parameter(torch.full((o,), 0.5 / i ** 0.5))
    def forward(self, x):
        f = lambda n: (e := torch.randn(n)).sign() * e.abs().sqrt()
        e_in, e_out = f(self.w.shape[1]), f(self.w.shape[0])
        return F.linear(x, self.l.weight + self.w * torch.outer(e_out, e_in),
                        self.l.bias + self.b * e_out)

class RainbowNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(Noisy(4, 120), nn.ReLU(), Noisy(120, 84), nn.ReLU())
        self.v, self.adv = Noisy(84, 51), Noisy(84, 2 * 51)
    def forward(self, s):   # action마다 return의 분포 51칸(log 확률)
        h = self.f(s)
        adv = self.adv(h).view(-1, 2, 51)
        return (self.v(h)[:, None] + adv - adv.mean(1, keepdim=True)).log_softmax(-1)

class Rainbow(PER):
    z = torch.linspace(0, 500, 51)   # 칸마다의 return
    def __init__(self):
        super().__init__()
        self.last = deque()
    def make(self):
        return RainbowNet()
    def act(self, s):   # weight의 noise가 헤매는 일을 맡는다
        with torch.no_grad(): return (self.q(s[None]).exp() @ self.z).argmax().item()
    def step(self, s, a, r, s2, g, over):   # 3 step의 reward를 모아 한 줄로
        self.last.append((s, a, r))
        while len(self.last) == 3 or (over and self.last):
            R = sum(GAMMA ** k * x[2] for k, x in enumerate(self.last))
            n = len(self.last)
            s0, a0, _ = self.last.popleft()
            self.store((s0, a0, R, s2, g * GAMMA ** (n - 1)))
        self.t += 1
        if self.t > self.start and self.t % self.every == 0: self.learn()
    def priority(self, l):
        return l
    def losses(self, s, a, r, s2, g):
        k = torch.arange(len(a))
        with torch.no_grad():
            best = (self.q(s2).exp() @ self.z).argmax(1)   # Double
            p = self.q_old(s2)[k, best].exp()
            x = (r[:, None] + g[:, None] * self.z).clamp(0, 500) / 10   # 옮겨 간 자리
            lo = x.floor().long().clamp(max=49)
            y = torch.zeros_like(p)   # 자리 양옆의 두 칸에 나눠 담는다
            y.scatter_add_(1, lo, p * (lo + 1 - x))
            y.scatter_add_(1, lo + 1, p * (x - lo))
        return -(y * self.q(s)[k, a]).sum(1)

class PQN(DQN):
    def __init__(self):
        super().__init__()
        self.opt, self.mem = torch.optim.RAdam(self.q.parameters(), LR), []
    def make(self):
        return nn.Sequential(nn.Linear(4, 120), nn.LayerNorm(120), nn.ReLU(),
                             nn.Linear(120, 84), nn.LayerNorm(84), nn.ReLU(), nn.Linear(84, 2))
    def step(self, s, a, r, s2, g, over):   # 512 step을 모아 배우고 버린다
        self.mem.append((s, a, r, s2, g, over))
        self.t += 1
        if len(self.mem) == 512: self.learn(); self.mem = []
    def learn(self):
        s, a, r, s2, g, over = stack(self.mem)
        with torch.no_grad(): v = self.q(s2).max(1).values   # target network 없이
        G, y = 0.0, torch.zeros(512)
        for t in reversed(range(512)):
            G = v[t] if over[t] or t == 511 else 0.65 * G + 0.35 * v[t]
            y[t] = G = r[t] + g[t] * G
        for _ in range(4):
            for i in torch.randperm(512).chunk(4):
                update(self.opt, F.mse_loss(self.q(s[i]).gather(1, a[i, None])[:, 0], y[i]))


class SimplePG(Agent):
    def __init__(self):
        self.pi, self.mem = net(2), []
        self.opt = torch.optim.Adam(self.pi.parameters(), LR)
    def act(self, s):
        with torch.no_grad(): return Categorical(logits=self.pi(s)).sample().item()
    def logp(self, s, a):
        return Categorical(logits=self.pi(s)).log_prob(a)
    def step(self, s, a, r, s2, g, over):
        self.mem.append((s, a, r, s2, g, over))
    def weight(self, s, r):   # episode 전체의 return 하나를 모든 action에
        G = sum(GAMMA ** t * x for t, x in enumerate(r))
        return G.expand(len(r))
    def end(self):
        s, a, r, *_ = stack(self.mem)
        update(self.opt, -(self.weight(s, r) * self.logp(s, a)).sum())
        self.mem = []

class REINFORCE(SimplePG):
    def weight(self, s, r):   # action마다 그 뒤에 받은 return
        G, out = 0.0, []
        for x in reversed(r):
            G = x + GAMMA * G
            out.append(G)
        return torch.stack(out[::-1])

class Baseline(REINFORCE):
    def __init__(self):
        super().__init__()
        self.v = net(1)
        self.opt_v = torch.optim.Adam(self.v.parameters(), LR)
    def weight(self, s, r):
        G = super().weight(s, r)
        v = self.v(s)[:, 0]
        update(self.opt_v, F.mse_loss(v, G))   # V는 G에 맞춘다
        return G - v.detach()

class ActorCritic(Baseline):
    def step(self, s, a, r, s2, g, over):   # 한 step마다 배운다
        v = self.v(s)[0]
        with torch.no_grad(): y = r + g * self.v(s2)[0]
        update(self.opt_v, (y - v) ** 2)   # V는 r + γV(s′)에 맞춘다
        update(self.opt, -(y - v.detach()) * self.logp(s, torch.tensor(a)))
    def end(self):
        pass

class PPO(ActorCritic):
    lam, clip = 0.95, 0.2
    def step(self, s, a, r, s2, g, over):   # 512 step을 모아 배우고 버린다
        self.mem.append((s, a, r, s2, g, over))
        if len(self.mem) == 512: self.learn(*stack(self.mem)); self.mem = []
    def gae(self, s, r, s2, g, over):
        with torch.no_grad(): v, v2 = self.v(s)[:, 0], self.v(s2)[:, 0]
        delta, A, out = r + g * v2 - v, 0.0, torch.zeros(len(r))
        for t in reversed(range(len(r))):
            out[t] = A = delta[t] + (0.0 if over[t] else GAMMA * self.lam * A)
        return out, out + v
    def learn(self, s, a, r, s2, g, over):
        A, y = self.gae(s, r, s2, g, over)
        with torch.no_grad(): old = self.logp(s, a)
        for _ in range(4):   # 같은 기록을 네 번
            for i in torch.randperm(len(s)).chunk(4):
                self.improve(s[i], a[i], A[i], old[i])
                update(self.opt_v, F.mse_loss(self.v(s[i])[:, 0], y[i]))
    def improve(self, s, a, A, old):
        A = (A - A.mean()) / (A.std() + 1e-8)
        ratio = (self.logp(s, a) - old).exp()
        gain = torch.min(ratio * A, ratio.clamp(1 - self.clip, 1 + self.clip) * A)
        entropy = Categorical(logits=self.pi(s)).entropy()
        update(self.opt, -(gain + 0.01 * entropy).mean())

class TRPO(PPO):
    max_kl = 0.01
    def learn(self, s, a, r, s2, g, over):
        A, y = self.gae(s, r, s2, g, over)
        with torch.no_grad(): old = self.logp(s, a)
        self.improve(s, a, A, old)   # policy는 한 번만 크게
        for _ in range(4):
            for i in torch.randperm(len(s)).chunk(4):
                update(self.opt_v, F.mse_loss(self.v(s[i])[:, 0], y[i]))
    def improve(self, s, a, A, old):
        A, P = (A - A.mean()) / (A.std() + 1e-8), list(self.pi.parameters())
        flat = lambda gs: torch.cat([x.reshape(-1) for x in gs])
        gain = lambda: ((self.logp(s, a) - old).exp() * A).mean()
        with torch.no_grad(): before = Categorical(logits=self.pi(s))
        kl = lambda: kl_divergence(before, Categorical(logits=self.pi(s))).mean()
        dkl = flat(torch.autograd.grad(kl(), P, create_graph=True))
        H = lambda x: flat(torch.autograd.grad(dkl @ x, P, retain_graph=True)) + 0.1 * x
        b = flat(torch.autograd.grad(gain(), P))
        x, res = torch.zeros_like(b), b.clone()   # conjugate gradient로 Hx = b를 푼다
        d = res.clone()
        for _ in range(15):
            if res @ res < 1e-10: break
            Hd, rr = H(d), res @ res
            k = rr / (d @ Hd)
            x, res = x + k * d, res - k * Hd
            d = res + (res @ res) / rr * d
        full = (2 * self.max_kl / (x @ H(x) + 1e-8)).sqrt() * x   # KL이 울타리에 닿는 걸음
        with torch.no_grad():
            start, base = nn.utils.parameters_to_vector(P), gain()
            for k in range(10):   # 울타리를 넘거나 나빠지면 걸음을 줄인다
                nn.utils.vector_to_parameters(start + 0.8 ** k * full, P)
                if kl() <= self.max_kl and gain() > base: return
            nn.utils.vector_to_parameters(start, P)

class RLOO(SimplePG):
    seed, K, groups = 0, 8, 4   # 출발 state 4개에서 8번씩
    def __init__(self):
        super().__init__()
        self.eps = []
    def advantage(self, R):   # R (묶음, 8). 나를 뺀 나머지의 평균과 견준다
        return R - (R.sum(1, keepdim=True) - R) / (self.K - 1)
    def end(self):
        self.eps.append(self.mem); self.mem = []
        if len(self.eps) % self.K == 0: self.seed += 1   # 8번마다 다른 출발 state
        if len(self.eps) < self.K * self.groups: return
        R = torch.tensor([float(sum(x[2] for x in e)) for e in self.eps])
        A = self.advantage(R.view(-1, self.K)).reshape(-1)
        A = torch.cat([A[k].expand(len(e)) for k, e in enumerate(self.eps)])
        s, a, *_ = stack([x for e in self.eps for x in e])
        self.improve(s, a, A)
        self.eps = []
    def improve(self, s, a, A):
        update(self.opt, -(A * self.logp(s, a)).mean())

class GRPO(RLOO):
    def advantage(self, R):   # 묶음의 평균을 빼고 표준편차로 나눈다
        return (R - R.mean(1, keepdim=True)) / (R.std(1, keepdim=True) + 1e-4)
    def improve(self, s, a, A):
        with torch.no_grad(): old = self.logp(s, a)
        for _ in range(4):
            ratio = (self.logp(s, a) - old).exp()
            update(self.opt, -torch.min(ratio * A, ratio.clamp(0.8, 1.2) * A).mean())


class Recorder(Agent):   # 아무렇게나 움직인 기록만 남긴다
    def __init__(self):
        self.buf = []
    def step(self, s, a, r, s2, g, over):
        self.buf.append((s, a, r, s2, g))

def run_offline(agent, episodes, updates):
    rec = Recorder()
    run(rec, episodes)
    agent.buf = rec.buf
    for _ in range(updates): agent.learn()   # 환경은 다시 건드리지 않는다

class CQL(DQN):
    alpha = 1.0
    def losses(self, s, a, r, s2, g):
        q = self.q(s)
        gap = q.logsumexp(1) - q.gather(1, a[:, None])[:, 0]   # 기록에 없는 action의 Q를 누른다
        return 0.5 * super().losses(s, a, r, s2, g) + self.alpha * gap

class IQL(DQN):
    tau, beta = 0.9, 3.0
    def __init__(self):
        super().__init__()
        self.v, self.pi = net(1), net(2)
        self.opt_v = torch.optim.Adam(self.v.parameters(), LR)
        self.opt_pi = torch.optim.Adam(self.pi.parameters(), LR)
    def act(self, s):
        with torch.no_grad(): return self.pi(s).argmax().item()
    def next_value(self, s2):   # max를 쓰지 않는다
        return self.v(s2)[:, 0]
    def learn(self):
        s, a, r, s2, g = stack(random.sample(self.buf, self.batch))
        with torch.no_grad(): q = self.q_old(s).gather(1, a[:, None])[:, 0]
        d = q - self.v(s)[:, 0]
        w = torch.where(d > 0, self.tau, 1 - self.tau)   # V가 좋은 쪽 Q로 기운다
        update(self.opt_v, (w * d ** 2).mean())
        update(self.opt, self.losses(s, a, r, s2, g).mean())
        good = (self.beta * d.detach()).exp().clamp(max=100)   # 좋았던 action을 더 세게 흉내
        update(self.opt_pi, (good * F.cross_entropy(self.pi(s), a, reduction='none')).mean())
        self.sync()


class Dreamer(ActorCritic):
    H, gamma, lam, scale = 15, 0.997, 0.95, torch.tensor([1.0, 1.0, 0.1, 1.0])
    def __init__(self):
        super().__init__()
        self.model, self.v_old = net(5, n_in=6), copy.deepcopy(self.v)
        self.opt_m = torch.optim.Adam(self.model.parameters(), 1e-3)
        self.buf, self.t, self.size = [], 0, 1.0
    def imagine(self, s, a):   # 다음 state와, 넘어지지 않을 확률(logit)
        o = self.model(torch.cat([s / self.scale, F.one_hot(a, 2).float()], 1))
        return s + o[:, :4] * self.scale * 0.05, o[:, 4]
    def step(self, s, a, r, s2, g, over):
        self.buf.append((s, a, r, s2, g)); self.t += 1
        if self.t >= 1000 and self.t % 5 == 0: self.learn()
    def learn(self):
        s, a, r, s2, g = stack(random.choices(self.buf, k=256))
        p, c = self.imagine(s, a)   # 1. 겪은 것으로 model을 배운다
        fit = (((p - s2) / self.scale / 0.05) ** 2).mean()
        update(self.opt_m, fit + F.binary_cross_entropy_with_logits(c, (g > 0).float()))
        with torch.no_grad():   # 2. model 안에서 15 step을 상상한다
            S, A, C = [s], [], []
            for _ in range(self.H):
                A.append(Categorical(logits=self.pi(S[-1])).sample())
                x, c = self.imagine(S[-1], A[-1])
                S.append(x); C.append(self.gamma * c.sigmoid())
            V = [self.v_old(x)[:, 0] for x in S]
            G, out = V[-1], []
            for h in reversed(range(self.H)):   # λ-return. reward는 늘 1
                G = 1 + C[h] * ((1 - self.lam) * V[h + 1] + self.lam * G)
                out.append(G)
            G, V = torch.cat(out[::-1]), torch.cat(V[:-1])
            w = torch.stack([torch.ones(256)] + C[:-1]).cumprod(0).reshape(-1)
            lo, hi = G.quantile(0.05), G.quantile(0.95)
            self.size = 0.99 * self.size + 0.01 * (hi - lo).item()
            adv = (G - V) / max(1.0, self.size)
        S, A = torch.cat(S[:-1]), torch.cat(A)   # 3. 상상한 것만으로 actor와 critic을 배운다
        pi = Categorical(logits=self.pi(S))
        update(self.opt, -(w * (adv * pi.log_prob(A) + 3e-4 * pi.entropy())).mean())
        update(self.opt_v, (w * (self.v(S)[:, 0] - G) ** 2).mean())
        for p, q in zip(self.v.parameters(), self.v_old.parameters()): q.data.lerp_(p.data, 0.02)

class Node:   # 나무의 한 자리
    def __init__(self, p): self.p, self.n, self.sum, self.r, self.x, self.kids = p, 0, 0.0, 0.0, None, []
    def value(self): return self.sum / self.n if self.n else 0.0

class MuZero(Agent):
    sims, unroll, td, gamma = 50, 10, 50, 0.997
    def __init__(self):
        self.h, self.g, self.f = net(8), net(9, n_in=10), net(3, n_in=8)
        P = [*self.h.parameters(), *self.g.parameters(), *self.f.parameters()]
        self.opt, self.mem, self.games = torch.optim.Adam(P, LR), [], deque(maxlen=500)
    def dynamics(self, x, a):   # hidden vector와 action → 다음 hidden vector, reward
        o = self.g(torch.cat([x, F.one_hot(a, 2).float()], 1))
        return torch.tanh(o[:, :8]), o[:, 8]
    def expand(self, node, x):
        node.x, o = x, self.f(x)[0]
        node.kids = [Node(p) for p in o[:2].softmax(0).tolist()]
        return squash_inv(o[2]).item()
    def pick(self, node, lo, hi):   # 값이 좋거나, 덜 가 봤거나
        c = 1.25 + math.log((node.n + 19652 + 1) / 19652)
        def score(k):
            q = (k.r + self.gamma * k.value() - lo) / (hi - lo) if k.n and hi > lo else 0.0
            return q + c * k.p * math.sqrt(node.n) / (1 + k.n)
        return max((0, 1), key=lambda a: score(node.kids[a]))
    @torch.no_grad()
    def act(self, s):
        root, lo, hi = Node(1.0), math.inf, -math.inf
        self.expand(root, torch.tanh(self.h(s[None])))
        noise = torch.distributions.Dirichlet(torch.full((2,), 0.25)).sample().tolist()
        for k, e in zip(root.kids, noise): k.p = 0.75 * k.p + 0.25 * e
        for _ in range(self.sims):
            path = [root]
            while path[-1].kids:
                a = self.pick(path[-1], lo, hi)
                path.append(path[-1].kids[a])
            x, r = self.dynamics(path[-2].x, torch.tensor([a]))
            path[-1].r, G = r.item(), self.expand(path[-1], x)
            for node in reversed(path):   # 잎에서 뿌리로 되돌아가며 적는다
                node.sum += G; node.n += 1
                G = node.r + self.gamma * G
                if node is not root: lo, hi = min(lo, G_ := node.r + self.gamma * node.value()), max(hi, G_)
        n = torch.tensor([float(k.n) for k in root.kids])
        self.found = (n / n.sum(), root.value())
        return torch.multinomial(n, 1).item()
    def step(self, s, a, r, s2, g, over):
        self.mem.append((s, a, r, *self.found))
    def end(self):
        self.games.append(self.mem); self.mem = []
        for _ in range(len(self.games[-1]) // 10 + 1): self.learn()
    def target(self, game, t):   # 실제 reward 50개, 그 뒤는 tree search의 value
        G = game[t + self.td][4] * self.gamma ** self.td if t + self.td < len(game) else 0.0
        return G + sum(self.gamma ** k * x[2] for k, x in enumerate(game[t:t + self.td]))
    def learn(self):
        rows = []
        for game in random.choices(self.games, k=128):
            t = random.randrange(len(game))
            for k in range(self.unroll + 1):   # 끝난 뒤는 reward 0, value 0
                live = t + k < len(game)
                _, a, r, p, _ = game[t + k] if live else (None, random.randrange(2), 0.0, torch.full((2,), 0.5), 0.0)
                rows.append((game[t][0], a, float(r), p, self.target(game, t + k) if live else 0.0))
        s, a, r, p, G = [c.view(128, self.unroll + 1, *c.shape[1:]) for c in stack(rows)]
        x, loss = torch.tanh(self.h(s[:, 0])), 0.0
        for k in range(self.unroll + 1):   # 진짜 action을 따라 머릿속에서 간다
            o = self.f(x)
            loss = loss + F.cross_entropy(o[:, :2], p[:, k]) + 0.25 * F.mse_loss(o[:, 2], squash(G[:, k]))
            if k < self.unroll:
                x, rk = self.dynamics(x, a[:, k])
                loss = loss + F.mse_loss(rk, r[:, k])
        update(self.opt, loss / self.unroll)

def squash(x):   # 큰 value를 줄여서 배운다
    return x.sign() * ((x.abs() + 1).sqrt() - 1) + 0.001 * x
def squash_inv(y):
    return y.sign() * ((((1 + 0.004 * (y.abs() + 1.001)).sqrt() - 1) / 0.002) ** 2 - 1)


if __name__ == '__main__':   # python cartpole_rl.py PPO 500
    name, episodes = sys.argv[1], int(sys.argv[2])
    agent = globals()[name]()
    if name in ('CQL', 'IQL'): run_offline(agent, episodes, updates=10_000)
    scores = run(agent, 100 if name in ('CQL', 'IQL') else episodes)
    print(name, '마지막 100 episode의 평균', sum(scores[-100:]) / len(scores[-100:]))
