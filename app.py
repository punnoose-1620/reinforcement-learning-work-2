import os
import time
import torch
import random
import argparse
from viz import *
import numpy as np
from tqdm import trange
import gymnasium as gym
from dqn_agent import DQNAgent
import matplotlib.pyplot as plt
from replay_buffer import ReplayBuffer

def parse_args():
    """
    Parses command-line arguments for training or evaluating a DQN agent on a Gym environment.

    Returns:
        argparse.Namespace: Parsed arguments including options for training, evaluation, environment settings,
                            hyperparameters, and reproducibility.
    """
    parser = argparse.ArgumentParser("DQN LunarLander")
    parser.add_argument("--train", action="store_true", help="Train a DQN agent")
    parser.add_argument("--eval", action="store_true", help="Evaluate a saved agent")
    parser.add_argument("--env", type=str, default="LunarLander-v3", help="Gym env name")
    parser.add_argument("--episodes", type=int, default=1000, help="Number of training episodes")
    parser.add_argument("--max-steps", type=int, default=1000, help="Max steps per episode")
    parser.add_argument("--batch-size", type=int, default=64, help="Replay batch size")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--buffer-size", type=int, default=100000)
    parser.add_argument("--target-update", type=int, default=1000, help="Target net hard update (steps)")
    parser.add_argument("--save-path", type=str, default="models/lunarlander_dqn.pth")
    parser.add_argument("--render", action="store_true", help="Render during evaluation")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()

def build_env(env_name, seed=42, render_mode=None):
    """
    Creates and initializes a Gym environment with the specified name and seed.

    This function sets seeds for the environment, NumPy, random, and PyTorch to ensure reproducibility.
    It returns the environment instance, the dimension of the state space, and the number of possible actions.

    Args:
        env_name (str): The name of the Gym environment to create.
        seed (int, optional): The random seed for reproducibility. Defaults to 42.
        render_mode (str, optional): The render mode for the environment. Defaults to None.

    Returns:
        env: The created Gym environment.
        state_dim (int): The dimension of the observation (state) space.
        action_dim (int): The number of possible actions in the action space.
    """
    if render_mode:
        env = gym.make(env_name, render_mode=render_mode)
    else:
        env = gym.make(env_name)
    
    # set seeds for reproducibility
    env.reset(seed=seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    return env, state_dim, action_dim

def train(args):
    # Create necessary directories
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    
    env, state_dim, action_dim = build_env(args.env, seed=args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    rb = ReplayBuffer(args.buffer_size)
    agent = DQNAgent(state_dim, action_dim, device=device, lr=args.lr, gamma=args.gamma,
                     batch_size=args.batch_size, target_update=args.target_update, buffer=rb)
    rewards_history = []
    epsilon_start = 1.0
    epsilon_final = 0.05
    epsilon_decay = 500000  # steps

    total_steps = 0
    for ep in range(1, args.episodes + 1):
        state, _ = env.reset()
        ep_reward = 0.0
        for t in range(args.max_steps):
            epsilon = epsilon_final + (epsilon_start - epsilon_final) * np.exp(-1.0 * total_steps / epsilon_decay)
            action = agent.select_action(state, epsilon)
            next_state, reward, done, truncated, _ = env.step(action)
            # optional reward shaping: small penalty per step to encourage fuel saving (optional)
            reward -= 0.001 * (abs(action) > 0)  # not used by default
            agent.store_transition(state, action, reward, next_state, float(done or truncated))
            loss = agent.optimize_model()
            state = next_state
            ep_reward += reward
            total_steps += 1
            if done or truncated:
                break

        rewards_history.append(ep_reward)
        if ep % 10 == 0 or ep == 1:
            avg_last = np.mean(rewards_history[-10:])
            print(f"Ep {ep:4d} | Reward {ep_reward:7.2f} | Avg10 {avg_last:7.2f} | Eps {epsilon:.3f} | Steps {total_steps} | Buffer {len(rb)}")
        # save checkpoint
        if ep % 100 == 0:
            agent.save(args.save_path)
    # final save
    agent.save(args.save_path)
    env.close()
    # plot rewards
    plt.figure(figsize=(8,4))
    plt.plot(rewards_history)
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.grid()
    plt.savefig("logs/rewards.png")
    print("Training finished. Saved model to", args.save_path, "and logs/rewards.png")

def evaluate(args):
    env, state_dim, action_dim = make_env_for_record(args.env, seed=args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    agent = DQNAgent(state_dim, action_dim, device=device)
    if not os.path.exists(args.save_path):
        raise FileNotFoundError("Model file not found: " + args.save_path)
    agent.load(args.save_path)
    episodes = args.episodes if hasattr(args, 'episodes') else 10
    total_rewards = []
    for ep in range(episodes):
        frames, ep_reward, steps = record_episode_frames(env, agent, max_steps=args.max_steps)
        total_rewards.append(ep_reward)
        print(f"Eval Ep {ep+1} | Reward {ep_reward:.2f} | Steps {steps} | Frames {len(frames)}")
        # Save GIF for the first evaluation episode (or every ep if you want)
        if len(frames) > 0:
            gif_path = f"logs/lunarlander_eval_ep{ep+1}.gif"
            save_gif(frames, gif_path, fps=20)
            print("Saved GIF:", gif_path)
    env.close()
    print("Avg reward:", sum(total_rewards)/len(total_rewards))

if __name__ == "__main__":
    args = parse_args()
    if args.train:
        train(args)
    elif args.eval:
        evaluate(args)
    else:
        print("Run with --train or --eval")
