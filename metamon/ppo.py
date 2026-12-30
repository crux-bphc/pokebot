import numpy
import torch
from metamon.baselines import get_baseline
from metamon.data import ParsedReplayDataset
from metamon.env import BattleAgainstBaseline, get_metamon_teams
from metamon.interface import (
    DefaultActionSpace,
    DefaultObservationSpace,
    DefaultShapedReward,
    TokenizedObservationSpace,
)
from metamon.tokenizer import get_tokenizer
from torch import nn

team_set = get_metamon_teams("gen1ou", "competitive")
base_obs_space = DefaultObservationSpace()
tokenized_space = TokenizedObservationSpace(
    base_obs_space=base_obs_space,
    tokenizer=get_tokenizer("DefaultObservationSpace-v0"),
)
reward_fn = DefaultShapedReward()
action_space = DefaultActionSpace()

env = BattleAgainstBaseline(
    battle_format="gen1ou",
    observation_space=tokenized_space,
    action_space=action_space,
    reward_function=reward_fn,
    team_set=team_set,
    opponent_type=get_baseline("Gen1BossAI"),
)

device = (
    torch.accelerator.current_accelerator().type
    if torch.accelerator.is_available()
    else "cpu"
)


class PolicyNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(48, 100),
            nn.ReLU(),
            nn.Linear(100, 100),
            nn.ReLU(),
            nn.Linear(100, 9),
        )

    def forward(self, x):
        logits = self.linear_relu_stack(x)
        return logits


pn = PolicyNetwork().to(device)

policy_optimizer = torch.optim.SGD(pn.parameters(), lr=1e-3)
action_list = numpy.arange(1, 10)
maxxer = nn.Softmax(dim=-1)


class ValueFunctionNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(48, 100),
            nn.ReLU(),
            nn.Linear(100, 100),
            nn.ReLU(),
            nn.Linear(100, 1),
        )

    def forward(self, x):
        logits = self.linear_relu_stack(x)
        return logits


vfn = ValueFunctionNetwork().to(device)

vf_optimizer = torch.optim.SGD(vfn.parameters(), lr=1e-3)

torch.autograd.set_detect_anomaly(True)

discount_factor = 0.99

episodes = 100
for episode in range(episodes):
    obs_list = []
    action_taken_list = []
    old_prob_list = []
    reward_list = []
    obs, info = env.reset()

    print(f"episode no. {episode}")
    terminated = False
    truncated = False

    while not (terminated or truncated):
        pred = pn(torch.tensor(obs["numbers"], device=device))
        norm_pred = maxxer(pred)

        res = numpy.random.choice(action_list, 1, p=norm_pred.detach().cpu().numpy())
        next_obs, reward, terminated, truncated, info = env.step(res[0])

        obs_list.append(obs["numbers"])
        action_taken_list.append(res[0] - 1)
        old_prob_list.append(norm_pred[res[0] - 1].detach())
        reward_list.append(reward)
        obs = next_obs

    observations = torch.tensor(numpy.stack(obs_list), device=device)
    actions = torch.tensor(numpy.array(action_taken_list), device=device)
    old_probs = torch.stack(old_prob_list)

    rewards = numpy.array(reward_list, dtype=numpy.float64)
    discounts = discount_factor ** numpy.arange(len(rewards))
    returns = numpy.cumsum((rewards * discounts)[::-1])[::-1] / discounts
    returns = torch.tensor(returns.copy(), dtype=torch.float32, device=device)

    epochs = 5
    ep = 0.1

    with torch.no_grad():
        advantages = returns - vfn(observations).squeeze(-1)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    for i in range(epochs):
        print(f"epoch no. {i}")

        probs = maxxer(pn(observations))
        new_probs = probs.gather(1, actions.unsqueeze(1)).squeeze(1)
        ratios = new_probs / old_probs

        values = vfn(observations).squeeze(-1)
        vloss = ((returns - values) ** 2).mean()

        vf_optimizer.zero_grad()
        vloss.backward()
        vf_optimizer.step()

        clipped_ratios = torch.clamp(ratios, min=(1 - ep), max=(1 + ep))
        ploss = -torch.min(ratios * advantages, clipped_ratios * advantages).mean()

        policy_optimizer.zero_grad()
        ploss.backward()
        policy_optimizer.step()

        print(f"policy network loss: {ploss}")
        print(f"value network loss: {vloss}")

    print(f"episode {episode} reward: {sum(reward_list)}")

torch.save(pn.state_dict(), "policynet.pt")
torch.save(vfn.state_dict(), "vfn.pt")
