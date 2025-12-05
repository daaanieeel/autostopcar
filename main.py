import pygame
import random
import numpy as np
from collections import deque
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, losses
import matplotlib.pyplot as plt
import os
import threading
import queue

WIDTH, HEIGHT = 400, 600

pygame.init()

displayFont = pygame.font.SysFont("Arial", 16)

class AutoStopEnv:
    def __init__(self, render_mode=False):
        self.render_mode = render_mode
        if render_mode:
            self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
            pygame.display.set_caption("Auto-Stop Car")
            self.clock = pygame.time.Clock()

        self.car = pygame.Rect(WIDTH//2 - 25, HEIGHT - 100, 50, 80)
        self.obstacle = pygame.Rect(0, 100, WIDTH, 80)
        self.car_speed = 3
        self.max_speed = 6
        self.min_speed = 0
        self.displayValues = [0,0,0,0]

    def reset(self):
        self.car.y = HEIGHT - 100
        self.car_speed = 3
        self.obstacle.y = random.randint(50, 200)
        return self._get_state()

    def _get_state(self):
        distance = self.obstacle.y - self.car.y
        return np.array([distance, self.car_speed], dtype=np.float32)

    def step(self, action):
        if action == 1:
            self.car_speed = max(self.min_speed, self.car_speed - 0.2)
        else:
            self.car_speed = min(self.max_speed, self.car_speed + 0.1)

        self.car.y -= self.car_speed

        distance = abs(self.obstacle.y - self.car.y)
        done = False

        if self.car.colliderect(self.obstacle):
            reward = -10
            done = True

        elif self.car_speed < 0.05 and distance < 20:
            reward = 10
            done = True

        else:
            reward = -distance / 100   # closer = better
            reward -= 0.01             # small step cost

        return self._get_state(), reward, done, {}
    
    def setDisplayValues(self, ep, reward, steps, epsilon):
        self.displayValues[0] = ep
        self.displayValues[1] = reward
        self.displayValues[2] = steps
        self.displayValues[3] = epsilon

    def render(self):
        if not self.render_mode:
            return

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                quit()

        self.screen.fill((30, 30, 30))
        pygame.draw.rect(self.screen, (0, 128, 255), self.car)
        pygame.draw.rect(self.screen, (255, 0, 0), self.obstacle)

        text_surface = displayFont.render(f'Episode {self.displayValues[0]} | Reward {self.displayValues[1]:.2f} | Steps {self.displayValues[2]} | Epsilon {self.displayValues[3]:.2f}', True, (255, 255, 0))

        text_rect = text_surface.get_rect()
        text_rect.center = (WIDTH // 2, HEIGHT - 20)

        self.screen.blit(text_surface, text_rect)

        pygame.display.flip()
        self.clock.tick(60)

    def close(self):
        if self.render_mode:
            pygame.quit()

class DQN:
    def __init__(self, state_size, action_size, model_file="dqn.weights.h5"):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=4000)
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.995
        self.model_file = model_file

        self.model = self.build_model()

        if os.path.exists(model_file):
            self.model.load_weights(model_file)
            print("Loaded trained weights.")

            if os.path.exists("epsilon.txt"):
                with open("epsilon.txt", "r") as f:
                    self.epsilon = float(f.read())
            print(f"Restored epsilon = {self.epsilon}")

    def build_model(self):
        model = models.Sequential([
            layers.Dense(32, activation='relu', input_shape=(self.state_size,)),
            layers.Dense(32, activation='relu'),
            layers.Dense(self.action_size, activation='linear')
        ])
        model.compile(optimizer=optimizers.Adam(0.001),
                      loss=losses.MeanSquaredError())
        return model

    def act(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.action_size)
        q_values = self.model.predict(state[np.newaxis], verbose=0)
        return np.argmax(q_values)

    def remember(self, s, a, r, s2, done):
        self.memory.append((s, a, r, s2, done))

    def replay(self):
        if len(self.memory) < 64:
            return

        minibatch = random.sample(self.memory, 64)

        for s, a, r, s2, done in minibatch:
            target = r
            if not done:
                target += self.gamma * np.max(self.model.predict(s2[np.newaxis], verbose=0))
            q_vals = self.model.predict(s[np.newaxis], verbose=0)
            q_vals[0][a] = target
            self.model.fit(s[np.newaxis], q_vals, epochs=1, verbose=0)

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def save(self):
        self.model.save_weights(self.model_file)

        with open("epsilon.txt", "w") as f:
            f.write(str(self.epsilon))

def training_loop(agent, env, episode_queue, episodes=300):
    for ep in range(episodes):
        state = env.reset()
        total_reward = 0
        steps = 0
        episode_trace = []

        for t in range(500):
            action = agent.act(state)
            next_state, reward, done, _ = env.step(action)

            agent.remember(state, action, reward, next_state, done)

            state = next_state
            total_reward += reward
            steps += 1

            episode_trace.append((state.copy(), action))

            if done:
                break

        agent.replay()
        agent.save()

        display_data = (ep+1, total_reward, steps, agent.epsilon)
        episode_queue.put((episode_trace, display_data))

        print(f"Episode {ep+1}/{episodes} | Reward: {total_reward:.2f} | Steps: {steps} | Epsilon: {agent.epsilon:.2f}", flush=True)

if __name__ == "__main__":
    stepsX = list(range(300))
    stepsY = [0]*300

    rewardX = list(range(300))
    rewardY = [0]*300
    env_train = AutoStopEnv(render_mode=False)
    state_size = 2
    action_size = 2
    agent = DQN(state_size, action_size)

    episode_queue = queue.Queue()

    training_thread = threading.Thread(target=training_loop,
                                       args=(agent, env_train, episode_queue))
    training_thread.start()

    env_vis = AutoStopEnv(render_mode=True)

    running = True
    current_episode = []

    while running:
        try:
            queue_data = episode_queue.get(timeout=0.1)
            current_episode, display_data = queue_data
            stepsY[display_data[0]-1] = display_data[2]
            rewardY[display_data[0]-1] = display_data[1]
            env_vis.setDisplayValues(display_data[0], display_data[1], display_data[2], display_data[3])
        except queue.Empty:
            current_episode = []

        if current_episode:
            for state, action in current_episode:
                env_vis.car_speed = state[1]
                env_vis.car.y = env_vis.obstacle.y - state[0]
                env_vis.step(action)
                env_vis.render()
            current_episode = []
        else:
            env_vis.render()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        if not training_thread.is_alive() and episode_queue.empty():
            running = False

    fig1 = plt.figure()

    plt.scatter(stepsX, stepsY, color='b', label='Episode vs Steps')
    plt.ylabel('Steps')
    plt.xlabel('Episode')
    plt.plot(np.unique(stepsX), np.poly1d(np.polyfit(stepsX, stepsY, 1))(np.unique(stepsX)), linewidth=1)

    plt.savefig('training_performance1.png', dpi=300)
    
    plt.close(fig1)

    fig2 = plt.figure()
    
    plt.scatter(rewardX, rewardY, color='r', label='Episode vs Reward')
    plt.ylabel('Reward')
    plt.xlabel('Episode')
    plt.plot(np.unique(rewardX), np.poly1d(np.polyfit(rewardX, rewardY, 1))(np.unique(rewardX)), linewidth=1)

    plt.savefig('training_performance2.png', dpi=300)
    plt.close(fig2)


    env_vis.close()
    training_thread.join()
    env_train.close()