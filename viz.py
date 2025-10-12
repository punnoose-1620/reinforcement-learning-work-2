import matplotlib.pyplot as plt
import gymnasium as gym
import numpy as np
import imageio
import random
import torch
import os

def ensure_dir(path):
    """Create directory if not exists."""
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def make_env_for_record(env_name, seed=42):
    """
    Create a gymnasium env configured to produce RGB frames via render_mode='rgb_array'.
    Returns the env and state/action dims.
    """
    # Some gym versions require render_mode on make()
    try:
        env = gym.make(env_name, render_mode="rgb_array")
    except TypeError:
        # fallback: older style (rare with gymnasium)
        env = gym.make(env_name)
    # seed the env
    env.reset(seed=seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    return env, state_dim, action_dim

def record_episode_frames(env, agent, max_steps=1000):
    """
    Run a single episode with `agent` (object with select_action(state, epsilon)) and collect frames.
    Returns: frames (list of uint8 RGB arrays), total_reward(float), length(int).
    NOTE: env must be created with render_mode='rgb_array' or support env.render() -> frame.
    """
    frames = []
    state, info = env.reset()
    total_reward = 0.0
    done = False
    steps = 0

    while not done and steps < max_steps:
        # get action greedily (epsilon=0)
        action = agent.select_action(state, epsilon=0.0)
        next_state, reward, terminated, truncated, info = env.step(action)
        done = bool(terminated or truncated)
        total_reward += float(reward)
        steps += 1

        # try to grab a frame. gymnasium supports env.render() only if env was created with render_mode
        try:
            # some environments return a frame from render()
            frame = env.render()
        except Exception:
            # fallback: use env.render() with explicit mode if supported
            try:
                frame = env.render()
            except Exception:
                frame = None

        if frame is None:
            # last resort: if env has attribute 'render_mode' we can use render() again or break
            pass
        else:
            # convert frame to uint8 if necessary
            frame = np.asarray(frame)
            if frame.dtype != np.uint8:
                frame = (255.0 * (frame - frame.min()) / (frame.ptp() + 1e-8)).astype(np.uint8)
            frames.append(frame)

        state = next_state

    return frames, total_reward, steps

def save_gif(frames, path, fps=30):
    """
    Save list of frames (uint8 RGB arrays) to a GIF.
    fps -> frames per second. Smaller fps reduces GIF size (try 15).
    """
    if len(frames) == 0:
        raise ValueError("No frames to save.")
    ensure_dir(os.path.dirname(path) or ".")
    # convert fps to duration per frame
    duration = 1.0 / float(fps)
    # imageio expects duration per frame in seconds when saving gifs
    imageio.mimsave(path, frames, duration=duration)

def plot_reward_curve(rewards, path, window=20):
    """
    Plot rewards list to file (png).
    `window` is smoothing window for rolling average.
    """
    ensure_dir(os.path.dirname(path) or ".")
    plt.figure(figsize=(10,4))
    plt.plot(rewards, label='episode reward', alpha=0.5)
    if len(rewards) >= 1:
        # rolling mean
        smooth = np.convolve(rewards, np.ones(window)/window, mode='valid')
        plt.plot(range(window-1, window-1+len(smooth)), smooth, label=f'{window}-ep avg', color='red')
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()