<p align="center"><a href="https://scpark20.github.io/SteRL/rl_book.html"><img src="images/cover.png" width="100%" alt="밑바닥부터 시작하는 강화학습"></a></p>

<p align="center">
<a href="https://scpark20.github.io/SteRL/rl_book.html"><img src="images/btn_book.png" height="44" alt="책 읽기"></a>&nbsp;&nbsp;
<a href="https://scpark20.github.io/SteRL/gridworld_pseudo.html"><img src="images/btn_grid.png" height="44" alt="GridWorld 수도코드"></a>&nbsp;&nbsp;
<a href="https://scpark20.github.io/SteRL/rl_cartpole.html"><img src="images/btn_cartpole.png" height="44" alt="CartPole을 여러 방법으로"></a>
</p>

# 밑바닥부터 시작하는 강화학습

슬롯머신을 고르는 문제에서 시작해 PPO, GRPO, SAC, DreamerV3, ReinFlow까지 갑니다. 방법마다 왜 나왔는지, 식이 어떻게 나왔는지를 한 줄도 건너뛰지 않고 풀고, 수도코드와 실제 코드를 나란히 놓았습니다. 수렴 증명도 들어 있습니다.

> 페이지 주소: **<https://scpark20.github.io/SteRL/rl_book.html>**

## 차례

장이나 절을 누르면 책의 그 자리가 바로 열립니다.

<table>
<tr>
<td width="500" valign="top">
<h3><a href="https://scpark20.github.io/SteRL/rl_book.html#c1">1. Bandit Problem</a></h3>
<p><a href="https://scpark20.github.io/SteRL/rl_book.html#s1.1">1.1 Reinforcement learning이란</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s1.2">1.2 Bandit problem</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s1.3">1.3 평균을 고쳐 가는 식과 ε-greedy</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s1.4">1.4 구현과 실험</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s1.5">1.5 Non-stationary problem</a></p>
</td>
<td width="500" valign="top">
<h3><a href="https://scpark20.github.io/SteRL/rl_book.html#c2">2. Markov Decision Process</a></h3>
<p><a href="https://scpark20.github.io/SteRL/rl_book.html#s2.1">2.1 상황이 바뀌는 문제</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s2.2">2.2 Environment와 agent를 식으로 적기</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s2.3">2.3 목표: return과 value</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s2.4">2.4 GridWorld</a></p>
</td>
</tr>
<tr>
<td width="500" valign="top">
<h3><a href="https://scpark20.github.io/SteRL/rl_book.html#c3">3. Bellman Equation</a></h3>
<p><a href="https://scpark20.github.io/SteRL/rl_book.html#s3.1">3.1 Bellman equation을 끌어내기</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s3.2">3.2 두 칸짜리 세계에서 풀어 보기</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s3.3">3.3 Action value function</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s3.4">3.4 Bellman optimality equation</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s3.5">3.5 두 칸짜리 세계의 optimal policy</a></p>
</td>
<td width="500" valign="top">
<h3><a href="https://scpark20.github.io/SteRL/rl_book.html#c4">4. Dynamic Programming</a></h3>
<p><a href="https://scpark20.github.io/SteRL/rl_book.html#s4.1">4.1 Iterative policy evaluation</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s4.2">4.2 GridWorld의 policy를 평가하기</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s4.3">4.3 Policy iteration</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s4.4">4.4 Policy iteration을 GridWorld에</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s4.5">4.5 Value iteration</a></p>
</td>
</tr>
<tr>
<td width="500" valign="top">
<h3><a href="https://scpark20.github.io/SteRL/rl_book.html#c5">5. Monte Carlo Method</a></h3>
<p><a href="https://scpark20.github.io/SteRL/rl_book.html#s5.1">5.1 뽑아서 평균 내기</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s5.2">5.2 Monte Carlo policy evaluation</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s5.3">5.3 GridWorld에서 평가하기</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s5.4">5.4 Monte Carlo control</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s5.5">5.5 Off-policy와 importance sampling</a></p>
</td>
<td width="500" valign="top">
<h3><a href="https://scpark20.github.io/SteRL/rl_book.html#c6">6. Temporal Difference Method</a></h3>
<p><a href="https://scpark20.github.io/SteRL/rl_book.html#s6.1">6.1 TD policy evaluation</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s6.2">6.2 SARSA</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s6.3">6.3 Off-policy SARSA</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s6.4">6.4 Q-learning</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s6.5">6.5 확률을 적지 않는 코드</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s4-6">4~6장 방법 비교</a></p>
</td>
</tr>
<tr>
<td width="500" valign="top">
<h3><a href="https://scpark20.github.io/SteRL/rl_book.html#c7">7. Neural Networks and Q-Learning</a></h3>
<p><a href="https://scpark20.github.io/SteRL/rl_book.html#s7.1">7.1 조금씩 내려가기: gradient descent</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s7.2">7.2 직선으로 맞추기: linear regression</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s7.3">7.3 Neural network</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s7.4">7.4 Q-learning과 neural network를 합치기</a></p>
</td>
<td width="500" valign="top">
<h3><a href="https://scpark20.github.io/SteRL/rl_book.html#c8">8. Deep Q-Network (DQN)</a></h3>
<p><a href="https://scpark20.github.io/SteRL/rl_book.html#s8.1">8.1 CartPole</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s8.2">8.2 두 가지 처방</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s8.3">8.3 DQN 한눈에 보기</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s8.4">8.4 DQN을 넓힌 방법들</a></p>
</td>
</tr>
<tr>
<td width="500" valign="top">
<h3><a href="https://scpark20.github.io/SteRL/rl_book.html#c9">9. Policy Gradient Method</a></h3>
<p><a href="https://scpark20.github.io/SteRL/rl_book.html#s9.1">9.1 가장 간단한 policy gradient</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s9.2">9.2 REINFORCE</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s9.3">9.3 Baseline</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s9.4">9.4 Actor-critic</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s9.5">9.5 Policy를 직접 배우면 좋은 점</a></p>
</td>
<td width="500" valign="top">
<h3><a href="https://scpark20.github.io/SteRL/rl_book.html#c10">10. 지금 쓰는 방법들</a></h3>
<p><a href="https://scpark20.github.io/SteRL/rl_book.html#s10.1">10.1 GAE: Monte Carlo와 TD를 섞기</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s10.2">10.2 TRPO와 PPO: 한 번에 너무 멀리 가지 않기</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s10.3">10.3 RLOO와 GRPO: critic 없이 배우기</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s10.4">10.4 DDPG, TD3, SAC: 연속한 action을 Q로 배우기</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s10.5">10.5 Rainbow와 PQN: DQN의 두 갈래</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s10.6">10.6 MuZero와 DreamerV3: 머릿속에서 해 보기</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s10.7">10.7 CQL과 IQL: 기록만 보고 배우기</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s10.8">10.8 DPPO와 ReinFlow: 로봇의 policy를 다듬기</a><br>
<a href="https://scpark20.github.io/SteRL/rl_book.html#s10.9">10.9 Monte Carlo와 TD는 끝났는가</a></p>
</td>
</tr>
</table>

## 10장에서 다루는 방법

| 절 | 방법 | 한 줄로 | 논문 | 코드 |
|---|---|---|---|---|
| [10.1](https://scpark20.github.io/SteRL/rl_book.html#s10.1) | **GAE** | Monte Carlo와 TD를 λ로 섞어 advantage를 구한다 | [GAE](https://arxiv.org/abs/1506.02438) | [cleanrl](https://github.com/vwxyzjn/cleanrl/blob/e421c2e50b81febf639fced51a69e2602593d50d/cleanrl/ppo.py#L220-L231) |
| [10.2](https://scpark20.github.io/SteRL/rl_book.html#s10.2) | **TRPO, PPO** | 한 번에 policy를 너무 멀리 고치지 않는다 | [TRPO](https://arxiv.org/abs/1502.05477)<br>[PPO](https://arxiv.org/abs/1707.06347) | [stable-baselines3-contrib](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib/blob/d67de8029c6c5585be12b9a8a3ce5bd5b0d341dd/sb3_contrib/trpo/trpo.py#L331-L346)<br>[cleanrl](https://github.com/vwxyzjn/cleanrl/blob/e421c2e50b81febf639fced51a69e2602593d50d/cleanrl/ppo.py#L250-L267) |
| [10.3](https://scpark20.github.io/SteRL/rl_book.html#s10.3) | **RLOO, GRPO** | critic 없이 같은 질문의 답끼리 비교한다 | [RLOO](https://arxiv.org/abs/2402.14740)<br>[GRPO](https://arxiv.org/abs/2402.03300) | [trl](https://github.com/huggingface/trl/blob/6ec105785ffd5342f35b673062b1eeaa959be29e/trl/trainer/rloo_trainer.py#L1948-L1950) |
| [10.4](https://scpark20.github.io/SteRL/rl_book.html#s10.4) | **DDPG, TD3, SAC** | 연속한 action을 Q로 배운다 | [DDPG](https://arxiv.org/abs/1509.02971)<br>[TD3](https://arxiv.org/abs/1802.09477)<br>[SAC](https://arxiv.org/abs/1801.01290) | [cleanrl](https://github.com/vwxyzjn/cleanrl/blob/004f8a086a892a2a180f4dd332b90d83a968aa7a/cleanrl/sac_continuous_action.py#L258-L292) |
| [10.5](https://scpark20.github.io/SteRL/rl_book.html#s10.5) | **Rainbow, PQN** | DQN에 여섯 가지를 더한 것과 덜어 낸 것 | [Rainbow](https://arxiv.org/abs/1710.02298)<br>[PQN](https://arxiv.org/abs/2407.04811) | [cleanrl](https://github.com/vwxyzjn/cleanrl/blob/1ed80620842b4cdeb1edc07e12825dff18091da9/cleanrl/pqn.py#L206-L218) |
| [10.6](https://scpark20.github.io/SteRL/rl_book.html#s10.6) | **MuZero, DreamerV3** | environment를 흉내 내는 model을 배워 그 안에서 해 본다 | [MuZero](https://arxiv.org/abs/1911.08265)<br>[DreamerV3](https://arxiv.org/abs/2301.04104) | [muzero-general](https://github.com/werner-duvaud/muzero-general/blob/8c65818f917fa6b601c013e0ca65e19c472f8c35/self_play.py#L616-L635)<br>[dreamerv3](https://github.com/danijar/dreamerv3/blob/f8817c4040cebada9bb9712554b0234c70c291d5/dreamerv3/agent.py#L482-L490) |
| [10.7](https://scpark20.github.io/SteRL/rl_book.html#s10.7) | **CQL, IQL** | 새로 움직이지 않고 기록만으로 배운다 | [CQL](https://arxiv.org/abs/2006.04779)<br>[IQL](https://arxiv.org/abs/2110.06169) | [implicit_q_learning](https://github.com/ikostrikov/implicit_q_learning/blob/e3d4e613c7e526abc9af2d893ac6de3376ea82e2/critic.py#L8-L41) |
| [10.8](https://scpark20.github.io/SteRL/rl_book.html#s10.8) | **DPPO, ReinFlow** | diffusion과 flow로 움직이는 로봇의 policy를 고친다 | [DPPO](https://arxiv.org/abs/2409.00588)<br>[ReinFlow](https://arxiv.org/abs/2505.22094) | [dppo](https://github.com/irom-princeton/dppo/blob/dc8e0c9edce7ac2b2ff112abe460e1c21b0b3bdc/model/diffusion/diffusion_ppo.py#L144-L174)<br>[ReinFlow](https://github.com/ReinFlow/ReinFlow/blob/32235bcdb20b09a19bf0ee035165b23bfb1ca73a/model/flow/ft_ppo/ppoflow.py#L258-L271) |

## 동영상

그림을 누르면 재생됩니다. 모두 한국어 음성이 들어 있습니다.

<table>
<tr>
<td width="33%" valign="top"><a href="https://scpark20.github.io/SteRL/videos/1.3_epsilon_greedy.mp4"><img src="images/1.3_epsilon_greedy.webp" alt="평균을 고쳐 가는 식과 ε-greedy"></a><br><a href="https://scpark20.github.io/SteRL/rl_book.html#s1.3">1.3</a> 평균을 고쳐 가는 식과 ε-greedy</td>
<td width="33%" valign="top"><a href="https://scpark20.github.io/SteRL/videos/1.5_non_stationary.mp4"><img src="images/1.5_non_stationary.webp" alt="Non-stationary problem"></a><br><a href="https://scpark20.github.io/SteRL/rl_book.html#s1.5">1.5</a> Non-stationary problem</td>
<td width="33%" valign="top"><a href="https://scpark20.github.io/SteRL/videos/2.1_mdp.mp4"><img src="images/2.1_mdp.webp" alt="상황이 바뀌는 문제"></a><br><a href="https://scpark20.github.io/SteRL/rl_book.html#s2.1">2.1</a> 상황이 바뀌는 문제</td>
</tr>
<tr>
<td width="33%" valign="top"><a href="https://scpark20.github.io/SteRL/videos/3.1_bellman_equation.mp4"><img src="images/3.1_bellman_equation.webp" alt="Bellman equation을 끌어내기"></a><br><a href="https://scpark20.github.io/SteRL/rl_book.html#s3.1">3.1</a> Bellman equation을 끌어내기</td>
<td width="33%" valign="top"><a href="https://scpark20.github.io/SteRL/videos/4.1_policy_evaluation.mp4"><img src="images/4.1_policy_evaluation.webp" alt="Iterative policy evaluation"></a><br><a href="https://scpark20.github.io/SteRL/rl_book.html#s4.1">4.1</a> Iterative policy evaluation</td>
<td width="33%" valign="top"><a href="https://scpark20.github.io/SteRL/videos/4.3_policy_iteration.mp4"><img src="images/4.3_policy_iteration.webp" alt="Policy iteration"></a><br><a href="https://scpark20.github.io/SteRL/rl_book.html#s4.3">4.3</a> Policy iteration</td>
</tr>
<tr>
<td width="33%" valign="top"><a href="https://scpark20.github.io/SteRL/videos/4.5_value_iteration.mp4"><img src="images/4.5_value_iteration.webp" alt="Value iteration"></a><br><a href="https://scpark20.github.io/SteRL/rl_book.html#s4.5">4.5</a> Value iteration</td>
<td width="33%" valign="top"><a href="https://scpark20.github.io/SteRL/videos/5.2_monte_carlo_policy_evaluation.mp4"><img src="images/5.2_monte_carlo_policy_evaluation.webp" alt="Monte Carlo policy evaluation"></a><br><a href="https://scpark20.github.io/SteRL/rl_book.html#s5.2">5.2</a> Monte Carlo policy evaluation</td>
<td width="33%" valign="top"><a href="https://scpark20.github.io/SteRL/videos/5.4_monte_carlo_control.mp4"><img src="images/5.4_monte_carlo_control.webp" alt="Monte Carlo control"></a><br><a href="https://scpark20.github.io/SteRL/rl_book.html#s5.4">5.4</a> Monte Carlo control</td>
</tr>
<tr>
<td width="33%" valign="top"><a href="https://scpark20.github.io/SteRL/videos/5.5_off_policy_importance_sampling.mp4"><img src="images/5.5_off_policy_importance_sampling.webp" alt="Off-policy와 importance sampling"></a><br><a href="https://scpark20.github.io/SteRL/rl_book.html#s5.5">5.5</a> Off-policy와 importance sampling</td>
<td width="33%" valign="top"><a href="https://scpark20.github.io/SteRL/videos/6.1_td_policy_evaluation.mp4"><img src="images/6.1_td_policy_evaluation.webp" alt="TD policy evaluation"></a><br><a href="https://scpark20.github.io/SteRL/rl_book.html#s6.1">6.1</a> TD policy evaluation</td>
<td width="33%" valign="top"><a href="https://scpark20.github.io/SteRL/videos/6.2_sarsa.mp4"><img src="images/6.2_sarsa.webp" alt="SARSA"></a><br><a href="https://scpark20.github.io/SteRL/rl_book.html#s6.2">6.2</a> SARSA</td>
</tr>
<tr>
<td width="33%" valign="top"><a href="https://scpark20.github.io/SteRL/videos/6.3_off_policy_sarsa.mp4"><img src="images/6.3_off_policy_sarsa.webp" alt="Off-policy SARSA"></a><br><a href="https://scpark20.github.io/SteRL/rl_book.html#s6.3">6.3</a> Off-policy SARSA</td>
<td width="33%" valign="top"><a href="https://scpark20.github.io/SteRL/videos/6.4_q_learning.mp4"><img src="images/6.4_q_learning.webp" alt="Q-learning"></a><br><a href="https://scpark20.github.io/SteRL/rl_book.html#s6.4">6.4</a> Q-learning</td>
<td width="33%" valign="top"><a href="https://scpark20.github.io/SteRL/videos/6.5_q_learning_sample_model.mp4"><img src="images/6.5_q_learning_sample_model.webp" alt="확률을 적지 않는 코드"></a><br><a href="https://scpark20.github.io/SteRL/rl_book.html#s6.5">6.5</a> 확률을 적지 않는 코드</td>
</tr>
<tr>
<td width="33%" valign="top"><a href="https://scpark20.github.io/SteRL/videos/7.4_q_learning_neural_network.mp4"><img src="images/7.4_q_learning_neural_network.webp" alt="Q-learning과 neural network를 합치기"></a><br><a href="https://scpark20.github.io/SteRL/rl_book.html#s7.4">7.4</a> Q-learning과 neural network를 합치기</td>
<td width="33%" valign="top"><a href="https://scpark20.github.io/SteRL/videos/8.2_experience_replay.mp4"><img src="images/8.2_experience_replay.webp" alt="Experience replay"></a><br><a href="https://scpark20.github.io/SteRL/rl_book.html#s8.2">8.2</a> Experience replay</td>
<td width="33%" valign="top"><a href="https://scpark20.github.io/SteRL/videos/8.2_target_network.mp4"><img src="images/8.2_target_network.webp" alt="Target network"></a><br><a href="https://scpark20.github.io/SteRL/rl_book.html#s8.2">8.2</a> Target network</td>
</tr>
<tr>
<td width="33%" valign="top"><a href="https://scpark20.github.io/SteRL/videos/9.1_policy_gradient.mp4"><img src="images/9.1_policy_gradient.webp" alt="가장 간단한 policy gradient"></a><br><a href="https://scpark20.github.io/SteRL/rl_book.html#s9.1">9.1</a> 가장 간단한 policy gradient</td>
<td width="33%" valign="top"><a href="https://scpark20.github.io/SteRL/videos/9.2_reinforce.mp4"><img src="images/9.2_reinforce.webp" alt="REINFORCE"></a><br><a href="https://scpark20.github.io/SteRL/rl_book.html#s9.2">9.2</a> REINFORCE</td>
<td width="33%" valign="top"><a href="https://scpark20.github.io/SteRL/videos/9.3_baseline.mp4"><img src="images/9.3_baseline.webp" alt="Baseline"></a><br><a href="https://scpark20.github.io/SteRL/rl_book.html#s9.3">9.3</a> Baseline</td>
</tr>
<tr>
<td width="33%" valign="top"><a href="https://scpark20.github.io/SteRL/videos/9.4_actor_critic.mp4"><img src="images/9.4_actor_critic.webp" alt="Actor-critic"></a><br><a href="https://scpark20.github.io/SteRL/rl_book.html#s9.4">9.4</a> Actor-critic</td>
<td width="33%" valign="top"><a href="https://scpark20.github.io/SteRL/videos/10.1_gae.mp4"><img src="images/10.1_gae.webp" alt="GAE: Monte Carlo와 TD를 섞기"></a><br><a href="https://scpark20.github.io/SteRL/rl_book.html#s10.1">10.1</a> GAE: Monte Carlo와 TD를 섞기</td>
<td width="33%" valign="top"><a href="https://scpark20.github.io/SteRL/videos/10.2_ppo.mp4"><img src="images/10.2_ppo.webp" alt="TRPO와 PPO: 한 번에 너무 멀리 가지 않기"></a><br><a href="https://scpark20.github.io/SteRL/rl_book.html#s10.2">10.2</a> TRPO와 PPO: 한 번에 너무 멀리 가지 않기</td>
</tr>
<tr>
<td width="33%" valign="top"><a href="https://scpark20.github.io/SteRL/videos/10.3_rloo_grpo.mp4"><img src="images/10.3_rloo_grpo.webp" alt="RLOO와 GRPO: critic 없이 배우기"></a><br><a href="https://scpark20.github.io/SteRL/rl_book.html#s10.3">10.3</a> RLOO와 GRPO: critic 없이 배우기</td>
<td width="33%" valign="top"><a href="https://scpark20.github.io/SteRL/videos/10.4_ddpg_td3_sac.mp4"><img src="images/10.4_ddpg_td3_sac.webp" alt="DDPG, TD3, SAC: 연속한 action을 Q로 배우기"></a><br><a href="https://scpark20.github.io/SteRL/rl_book.html#s10.4">10.4</a> DDPG, TD3, SAC: 연속한 action을 Q로 배우기</td>
<td width="33%" valign="top"><a href="https://scpark20.github.io/SteRL/videos/10.5_rainbow_pqn.mp4"><img src="images/10.5_rainbow_pqn.webp" alt="Rainbow와 PQN: DQN의 두 갈래"></a><br><a href="https://scpark20.github.io/SteRL/rl_book.html#s10.5">10.5</a> Rainbow와 PQN: DQN의 두 갈래</td>
</tr>
<tr>
<td width="33%" valign="top"><a href="https://scpark20.github.io/SteRL/videos/10.6_muzero_dreamer.mp4"><img src="images/10.6_muzero_dreamer.webp" alt="MuZero와 DreamerV3: 머릿속에서 해 보기"></a><br><a href="https://scpark20.github.io/SteRL/rl_book.html#s10.6">10.6</a> MuZero와 DreamerV3: 머릿속에서 해 보기</td>
<td width="33%" valign="top"><a href="https://scpark20.github.io/SteRL/videos/10.7_cql_iql.mp4"><img src="images/10.7_cql_iql.webp" alt="CQL과 IQL: 기록만 보고 배우기"></a><br><a href="https://scpark20.github.io/SteRL/rl_book.html#s10.7">10.7</a> CQL과 IQL: 기록만 보고 배우기</td>
<td width="33%" valign="top"><a href="https://scpark20.github.io/SteRL/videos/10.8_dppo_reinflow.mp4"><img src="images/10.8_dppo_reinflow.webp" alt="DPPO와 ReinFlow: 로봇의 policy를 다듬기"></a><br><a href="https://scpark20.github.io/SteRL/rl_book.html#s10.8">10.8</a> DPPO와 ReinFlow: 로봇의 policy를 다듬기</td>
</tr>
</table>

## 같이 있는 것

| 파일 | 내용 |
|---|---|
| [gridworld_pseudo.html](https://scpark20.github.io/SteRL/gridworld_pseudo.html) | GridWorld를 푸는 방법마다 수도코드와 그림 |
| [rl_cartpole.html](https://scpark20.github.io/SteRL/rl_cartpole.html) | 같은 CartPole 문제를 여러 방법으로 푼 과정 |
| [cartpole_rl.py](cartpole_rl.py) | 위 페이지의 코드 |

## 내려받아 보기

```bash
git clone https://github.com/scpark20/SteRL.git
```

`rl_book.html`을 브라우저로 엽니다. 글꼴과 수식은 파일 안에 있고 동영상은 `videos/`에서 읽으므로 인터넷 없이도 보입니다.

## 코드의 출처와 라이선스

1~9장의 예제 코드는 [WegraLee/deep-learning-from-scratch-4](https://github.com/WegraLee/deep-learning-from-scratch-4)(MIT)에서 가져왔습니다. [1장](https://github.com/WegraLee/deep-learning-from-scratch-4/tree/master/ch01), [4장](https://github.com/WegraLee/deep-learning-from-scratch-4/tree/master/ch04), [5장](https://github.com/WegraLee/deep-learning-from-scratch-4/tree/master/ch05), [6장](https://github.com/WegraLee/deep-learning-from-scratch-4/tree/master/ch06), [7장](https://github.com/WegraLee/deep-learning-from-scratch-4/tree/master/ch07), [8장](https://github.com/WegraLee/deep-learning-from-scratch-4/tree/master/ch08), [9장](https://github.com/WegraLee/deep-learning-from-scratch-4/tree/master/ch09)

10장의 코드는 아래 저장소에서 가져왔습니다. 저작권 표시와 라이선스 전문은 책 맨 아래에 있습니다.

| 저장소 | 쓰인 절 |
|---|---|
| [WegraLee/deep-learning-from-scratch-4](https://github.com/WegraLee/deep-learning-from-scratch-4) | [1.3](https://scpark20.github.io/SteRL/rl_book.html#s1.3), [1.4](https://scpark20.github.io/SteRL/rl_book.html#s1.4), [1.5](https://scpark20.github.io/SteRL/rl_book.html#s1.5), [2.4](https://scpark20.github.io/SteRL/rl_book.html#s2.4), [4.1](https://scpark20.github.io/SteRL/rl_book.html#s4.1), [4.2](https://scpark20.github.io/SteRL/rl_book.html#s4.2), [4.4](https://scpark20.github.io/SteRL/rl_book.html#s4.4), [4.5](https://scpark20.github.io/SteRL/rl_book.html#s4.5), [5.1](https://scpark20.github.io/SteRL/rl_book.html#s5.1), [5.3](https://scpark20.github.io/SteRL/rl_book.html#s5.3), [5.4](https://scpark20.github.io/SteRL/rl_book.html#s5.4), [5.5](https://scpark20.github.io/SteRL/rl_book.html#s5.5), [6.1](https://scpark20.github.io/SteRL/rl_book.html#s6.1), [6.2](https://scpark20.github.io/SteRL/rl_book.html#s6.2), [6.3](https://scpark20.github.io/SteRL/rl_book.html#s6.3), [6.4](https://scpark20.github.io/SteRL/rl_book.html#s6.4), [6.5](https://scpark20.github.io/SteRL/rl_book.html#s6.5), [7.2](https://scpark20.github.io/SteRL/rl_book.html#s7.2), [7.3](https://scpark20.github.io/SteRL/rl_book.html#s7.3), [7.4](https://scpark20.github.io/SteRL/rl_book.html#s7.4), [8.1](https://scpark20.github.io/SteRL/rl_book.html#s8.1), [8.2](https://scpark20.github.io/SteRL/rl_book.html#s8.2), [9.1](https://scpark20.github.io/SteRL/rl_book.html#s9.1), [9.2](https://scpark20.github.io/SteRL/rl_book.html#s9.2), [9.4](https://scpark20.github.io/SteRL/rl_book.html#s9.4) |
| [vwxyzjn/cleanrl](https://github.com/vwxyzjn/cleanrl) | [10.1](https://scpark20.github.io/SteRL/rl_book.html#s10.1), [10.2](https://scpark20.github.io/SteRL/rl_book.html#s10.2), [10.4](https://scpark20.github.io/SteRL/rl_book.html#s10.4), [10.5](https://scpark20.github.io/SteRL/rl_book.html#s10.5) |
| [Stable-Baselines-Team/stable-baselines3-contrib](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib) | [10.2](https://scpark20.github.io/SteRL/rl_book.html#s10.2) |
| [huggingface/trl](https://github.com/huggingface/trl) | [10.3](https://scpark20.github.io/SteRL/rl_book.html#s10.3) |
| [werner-duvaud/muzero-general](https://github.com/werner-duvaud/muzero-general) | [10.6](https://scpark20.github.io/SteRL/rl_book.html#s10.6) |
| [danijar/dreamerv3](https://github.com/danijar/dreamerv3) | [10.6](https://scpark20.github.io/SteRL/rl_book.html#s10.6) |
| [ikostrikov/implicit_q_learning](https://github.com/ikostrikov/implicit_q_learning) | [10.7](https://scpark20.github.io/SteRL/rl_book.html#s10.7) |
| [irom-princeton/dppo](https://github.com/irom-princeton/dppo) | [10.8](https://scpark20.github.io/SteRL/rl_book.html#s10.8) |
| [ReinFlow/ReinFlow](https://github.com/ReinFlow/ReinFlow) | [10.8](https://scpark20.github.io/SteRL/rl_book.html#s10.8) |


## SteRL 시리즈

| 책 | 내용 | 저장소 |
|---|---|---|
| [강화학습 총정리 교과서](https://scpark20.github.io/SteRL-AllinOne/allinone_rl_book.html) | 아래 네 권을 한 권으로 엮은 책 | [SteRL-AllinOne](https://github.com/scpark20/SteRL-AllinOne) |
| [밑바닥부터 시작하는 강화학습](https://scpark20.github.io/SteRL/rl_book.html) | 강화학습의 기초. Bandit부터 PPO, SAC, DreamerV3까지 | 이 저장소 |
| [VLA에 적용된 강화학습 기법 총정리 교과서](https://scpark20.github.io/SteRL-VLA/vla_rl_book.html) | 로봇을 움직이는 VLA에 쓰인 강화학습 | [SteRL-VLA](https://github.com/scpark20/SteRL-VLA) |
| [LLM에 적용된 강화학습 기법 총정리 교과서](https://scpark20.github.io/SteRL-LLM/llm_rl_book.html) | LLM에 쓰인 강화학습 | [SteRL-LLM](https://github.com/scpark20/SteRL-LLM) |
| [Media Generation에 적용된 강화학습 기법 총정리 교과서](https://scpark20.github.io/SteRL-Media/media_rl_book.html) | 그림, 소리, 영상을 만드는 model에 쓰인 강화학습 | [SteRL-Media](https://github.com/scpark20/SteRL-Media) |
