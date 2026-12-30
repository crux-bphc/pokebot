from metamon.env import get_metamon_teams
from metamon.interface import DefaultObservationSpace, DefaultShapedReward, DefaultActionSpace, TokenizedObservationSpace
from metamon.env import BattleAgainstBaseline
from metamon.baselines import get_baseline
from metamon.data import ParsedReplayDataset
from metamon.tokenizer import get_tokenizer
import torch
import numpy
from torch import nn

team_set = get_metamon_teams("gen1ou", "competitive")
base_obs_space = DefaultObservationSpace()
tokenized_space = TokenizedObservationSpace(
    base_obs_space = base_obs_space,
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

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"

class PolicyNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(48, 100),
            nn.ReLU(),
            nn.Linear(100, 100),
            nn.ReLU(),
            nn.Linear(100, 9)
        )
    def forward(self, x):
        logits = self.linear_relu_stack(x)
        return logits

pn = PolicyNetwork().to(device)

policy_optimizer = torch.optim.SGD(pn.parameters(), lr = 1e-3)
action_list = numpy.arange(1, 10)
maxxer = nn.Softmax(dim=0)


class ValueFunctionNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(48, 100),
            nn.ReLU(),
            nn.Linear(100, 100),
            nn.ReLU(),
            nn.Linear(100, 1)
        )
    def forward(self, x):
        logits = self.linear_relu_stack(x)
        return logits

vfn = ValueFunctionNetwork().to(device)

vf_optimizer = torch.optim.SGD(vfn.parameters(), lr = 1e-3)

torch.autograd.set_detect_anomaly(True)

discount_factor = 0.99

episodes = 100
for episode in range(episodes):
    reward_list = []
    batch_list = []
    obs, info = env.reset()

    print(f"episode no. {episode}")
    terminated = False
    truncated = False

    while(not(terminated or truncated)):
        pred = pn(torch.tensor(obs["numbers"]))
        norm_pred = maxxer(pred)

        res = numpy.random.choice(action_list, 1, p=norm_pred.detach().numpy())
        next_obs, reward, terminated, truncated, info = env.step(res[0])

        batch_list.append([obs["numbers"], res[0], reward, norm_pred[res[0]-1].detach()])
        reward_list.append(reward)
        obs = next_obs

    def reward_calc(index, length):
        future_reward = 0
        for i in range(index, length):
            future_reward += (discount_factor ** (i - index)) * reward_list[i]
        return future_reward

    epochs = 5

    advantage_list = []
    value_list = []

    for i in range(len(batch_list)):
        advantage_list.append(reward_calc(i, len(reward_list)) - vfn(torch.tensor((batch_list[i][0]))).detach())
        
    advantages = torch.stack(advantage_list).detach()
    advantages = (advantages - advantages.mean()) / (
    advantages.std() + 1e-8
    )

    for i in range(epochs):
        print(f"epoch no. {i}")
        ratio_list = []

        for i in range(len(batch_list)):
            predy = maxxer(pn(torch.tensor(batch_list[i][0])))
            ratio_list.append((predy[batch_list[i][1]- 1]/batch_list[i][3].detach()))

        ratio_list = torch.stack(ratio_list)

        vloss = 0
        for i in range(len(batch_list)):
            value = vfn(torch.tensor(batch_list[i][0]))
            vloss += (reward_calc(i, len(reward_list)) - value) ** 2

        vloss = vloss/(len(advantage_list))

        vf_optimizer.zero_grad()
        vloss.backward()
        vf_optimizer.step()

        ploss = 0
        ep = 0.1
        for i in range(len(ratio_list)):
            ploss = ploss + torch.min(ratio_list[i] * advantages[i], torch.clamp((ratio_list[i]), min=(1-ep), max=(1+ep))*advantages[i])

        ploss = -ploss / len(ratio_list)

        policy_optimizer.zero_grad()
        ploss.backward()
        policy_optimizer.step()

        print(f"policy network loss: {ploss}")
        print(f"value network loss: {vloss}")

    print(f"episode {episode} reward: {sum(reward_list)}")

torch.save(pn.state_dict(), "policynet.pt")
torch.save(vfn.state_dict(), "vfn.pt")