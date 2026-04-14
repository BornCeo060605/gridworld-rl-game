import numpy as np
import random
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# Grid size
n = 4

# Rewards grid
grid = np.array([
    [0, 0, 0, -10],
    [0, -10, 0, 0],
    [0, 0, -10, 0],
    [0, 0, 0, 10]
])

# Q-table
Q = np.zeros((n, n, 4))  # 4 actions

# Actions: up, down, left, right
actions = [0, 1, 2, 3]

alpha = 0.1
gamma = 0.9
epsilon = 0.2
episodes = 500

def get_next_state(x, y, action):
    if action == 0: x = max(0, x-1)
    elif action == 1: x = min(n-1, x+1)
    elif action == 2: y = max(0, y-1)
    elif action == 3: y = min(n-1, y+1)
    return x, y

# -----------------------------
# 🧠 TRAINING (Q-Learning)
# -----------------------------
for ep in range(episodes):
    x, y = 0, 0
    
    while True:
        if random.uniform(0,1) < epsilon:
            action = random.choice(actions)
        else:
            action = np.argmax(Q[x, y])
        
        nx, ny = get_next_state(x, y, action)
        reward = grid[nx, ny] if grid[nx, ny] != 0 else -1
        
        Q[x, y, action] += alpha * (
            reward + gamma * np.max(Q[nx, ny]) - Q[x, y, action]
        )
        
        x, y = nx, ny
        
        if grid[x, y] == 10 or grid[x, y] == -10:
            break

# -----------------------------
# 🎬 GET OPTIMAL PATH
# -----------------------------
x, y = 0, 0
path = [(x, y)]

while grid[x, y] != 10:
    action = np.argmax(Q[x, y])
    x, y = get_next_state(x, y, action)
    path.append((x, y))
    
    if len(path) > 20:
        break

print("Optimal Path:", path)

# -----------------------------
# 🎨 ANIMATION SETUP
# -----------------------------
fig, ax = plt.subplots()

# Create display grid
display_grid = np.zeros((n, n))

for i in range(n):
    for j in range(n):
        if grid[i][j] == -10:
            display_grid[i][j] = -1   # penalty
        elif grid[i][j] == 10:
            display_grid[i][j] = 2    # goal

img = ax.imshow(display_grid)

# Grid lines
ax.set_xticks(np.arange(-.5, n, 1), minor=True)
ax.set_yticks(np.arange(-.5, n, 1), minor=True)
ax.grid(which="minor", linestyle='-', linewidth=1)

# Remove tick labels
ax.set_xticks([])
ax.set_yticks([])

# Agent marker
agent, = ax.plot([], [], marker='o', markersize=12)

# -----------------------------
# 🔄 ANIMATION FUNCTIONS
# -----------------------------
def init():
    agent.set_data([], [])
    return (agent,)

def update(frame):
    x, y = path[frame]
    agent.set_data([y], [x])  # ✅ FIXED (must be list)
    return (agent,)

ani = animation.FuncAnimation(
    fig,
    update,
    frames=len(path),
    init_func=init,
    blit=True,
    repeat=False,
    interval=800
)

plt.title("RL Agent Reaching Goal")
plt.show()