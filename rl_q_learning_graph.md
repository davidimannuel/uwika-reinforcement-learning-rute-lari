# Rangkuman: Q-Learning pada Graph Peta

> Materi belajar step-by-step implementasi Reinforcement Learning (Q-Learning) untuk menemukan rute terpendek pada data peta menggunakan Python.

---

## Daftar Isi

1. [Step 1: Struktur Data Peta sebagai Graph](#step-1-struktur-data-peta-sebagai-graph)
2. [Step 2: Menghitung Jarak dengan Formula Haversine](#step-2-menghitung-jarak-dengan-formula-haversine)
3. [Step 3: Visualisasi Graph sebagai Peta](#step-3-visualisasi-graph-sebagai-peta)
4. [Step 4: Membangun Environment RL dari Graph](#step-4-membangun-environment-rl-dari-graph)
5. [Step 5: Implementasi Q-Learning pada Graph Peta](#step-5-implementasi-q-learning-pada-graph-peta)
6. [Bonus: Sistem Reward (Penjelasan Detail)](#bonus-sistem-reward-penjelasan-detail)
7. [Bonus: Visualisasi Q-Table pada Graph](#bonus-visualisasi-q-table-pada-graph)
8. [Referensi Perbandingan: Grid vs Graph](#referensi-perbandingan-grid-vs-graph)

---

## Step 1: Struktur Data Peta sebagai Graph

### Teori

Setiap peta jalan pada dasarnya adalah sebuah **graph** yang terdiri dari dua komponen:

- **Node** — titik-titik di peta. Di OpenStreetMap, setiap node punya `id` unik dan koordinat `lat` (latitude) serta `lon` (longitude). Dalam konteks peta jalan, node merepresentasikan persimpangan atau titik belok.
- **Edge** — garis yang menghubungkan dua node. Merepresentasikan ruas jalan. Setiap edge punya atribut seperti jarak, nama jalan, dan apakah jalan itu satu arah (one-way) atau dua arah.

**Adjacency list** adalah cara paling umum menyimpan graph di Python, menggunakan dictionary.

### Kode

#### Definisikan Nodes

```python
nodes = {
    1: {"lat": -7.250, "lon": 112.750, "name": "Persimpangan A"},
    2: {"lat": -7.252, "lon": 112.752, "name": "Persimpangan B"},
    3: {"lat": -7.248, "lon": 112.754, "name": "Persimpangan C"},
    4: {"lat": -7.254, "lon": 112.755, "name": "Persimpangan D"},
    5: {"lat": -7.250, "lon": 112.758, "name": "Persimpangan E"},
    6: {"lat": -7.253, "lon": 112.760, "name": "Persimpangan F"},
}
```

#### Definisikan Edges

```python
edges = [
    {"from": 1, "to": 2, "name": "Jl. Satu", "oneway": False},
    {"from": 1, "to": 3, "name": "Jl. Dua", "oneway": False},
    {"from": 2, "to": 4, "name": "Jl. Tiga", "oneway": False},
    {"from": 3, "to": 5, "name": "Jl. Empat", "oneway": False},
    {"from": 4, "to": 5, "name": "Jl. Lima", "oneway": True},  # satu arah: 4 -> 5
    {"from": 4, "to": 6, "name": "Jl. Enam", "oneway": False},
    {"from": 5, "to": 6, "name": "Jl. Tujuh", "oneway": False},
]
```

#### Bangun Adjacency List

```python
def build_graph(nodes, edges):
    graph = {node_id: [] for node_id in nodes}

    for edge in edges:
        graph[edge["from"]].append(edge["to"])
        if not edge["oneway"]:
            graph[edge["to"]].append(edge["from"])

    return graph

graph = build_graph(nodes, edges)

for node_id, neighbors in graph.items():
    print(f"Node {node_id} ({nodes[node_id]['name']}) -> bisa ke node {neighbors}")
```

### Poin Penting

- Jalan **two-way**: edge muncul di kedua sisi adjacency list.
- Jalan **one-way**: edge hanya muncul di satu sisi (dari `from` ke `to`).

---

## Step 2: Menghitung Jarak dengan Formula Haversine

### Teori

**Formula Haversine** menghitung jarak antara dua titik di permukaan bola (bumi) berdasarkan koordinat latitude dan longitude. Tidak bisa pakai Euclidean distance biasa karena bumi itu bulat.

**Formula:**

```
a = sin²(Δlat/2) + cos(lat1) × cos(lat2) × sin²(Δlon/2)
c = 2 × atan2(√a, √(1-a))
jarak = R × c
```

Dimana `R` = radius bumi (6.371 km) dan `Δ` = selisih.

**Langkah-langkah:**

1. Ambil selisih latitude dan longitude antara dua titik
2. Konversi dari derajat ke radian
3. Terapkan formula haversine
4. Kalikan dengan radius bumi untuk mendapatkan jarak dalam kilometer

### Kode

#### Fungsi Haversine

```python
import math

def haversine(lat1, lon1, lat2, lon2):
    R = 6371  # radius bumi dalam km

    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = math.sin(dlat / 2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    return R * c  # hasil dalam km
```

#### Bangun Weighted Graph

```python
def build_weighted_graph(nodes, edges):
    graph = {node_id: {} for node_id in nodes}

    for edge in edges:
        n_from = nodes[edge["from"]]
        n_to = nodes[edge["to"]]

        jarak = haversine(n_from["lat"], n_from["lon"], n_to["lat"], n_to["lon"])

        graph[edge["from"]][edge["to"]] = {
            "distance": jarak,
            "name": edge["name"]
        }

        if not edge["oneway"]:
            graph[edge["to"]][edge["from"]] = {
                "distance": jarak,
                "name": edge["name"]
            }

    return graph

weighted_graph = build_weighted_graph(nodes, edges)

for node_id, neighbors in weighted_graph.items():
    print(f"\nNode {node_id} ({nodes[node_id]['name']}):")
    for neighbor_id, info in neighbors.items():
        print(f"  -> Node {neighbor_id} via {info['name']}: {info['distance']*1000:.1f} meter")
```

### Poin Penting

- Setiap edge sekarang punya bobot (weight) berupa jarak dalam km.
- Menggunakan `dict of dict` (`{1: {2: {...}}}`) supaya bisa menyimpan info jarak dan nama jalan, bukan sekadar `dict of list`.
- Jarak ini nanti menjadi dasar **reward** di Q-learning.

---

## Step 3: Visualisasi Graph sebagai Peta

### Teori

Visualisasi penting untuk **debugging** (memastikan graph benar) dan untuk **melihat rute hasil Q-learning**. Konvensi:

- Sumbu X = longitude (horizontal, barat-timur)
- Sumbu Y = latitude (vertikal, selatan-utara)
- Panah merah = jalan one-way
- Garis abu-abu = jalan two-way

### Kode

#### Plot Graph

```python
import matplotlib.pyplot as plt

def plot_graph(nodes, weighted_graph):
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))

    drawn_edges = set()
    for node_id, neighbors in weighted_graph.items():
        for neighbor_id, info in neighbors.items():
            edge_key = tuple(sorted([node_id, neighbor_id]))
            if edge_key in drawn_edges:
                continue
            drawn_edges.add(edge_key)

            n1 = nodes[node_id]
            n2 = nodes[neighbor_id]

            is_oneway = neighbor_id not in weighted_graph or node_id not in weighted_graph[neighbor_id]

            if is_oneway:
                ax.annotate("",
                    xy=(n2["lon"], n2["lat"]),
                    xytext=(n1["lon"], n1["lat"]),
                    arrowprops=dict(arrowstyle="->", color="red", lw=2)
                )
            else:
                ax.plot(
                    [n1["lon"], n2["lon"]],
                    [n1["lat"], n2["lat"]],
                    color="gray", linewidth=2
                )

            mid_lon = (n1["lon"] + n2["lon"]) / 2
            mid_lat = (n1["lat"] + n2["lat"]) / 2
            ax.text(mid_lon, mid_lat, f"{info['name']}\n{info['distance']*1000:.0f}m",
                    fontsize=7, ha="center", color="blue",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.7))

    for node_id, data in nodes.items():
        ax.plot(data["lon"], data["lat"], "ko", markersize=12)
        ax.plot(data["lon"], data["lat"], "wo", markersize=8)
        ax.text(data["lon"], data["lat"] + 0.0003, f"{node_id}: {data['name']}",
                fontsize=9, ha="center", fontweight="bold")

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Graph Peta Sederhana")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

plot_graph(nodes, weighted_graph)
```

#### Plot Rute

```python
def plot_route(nodes, weighted_graph, route, title="Rute"):
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))

    drawn_edges = set()
    for node_id, neighbors in weighted_graph.items():
        for neighbor_id, info in neighbors.items():
            edge_key = tuple(sorted([node_id, neighbor_id]))
            if edge_key in drawn_edges:
                continue
            drawn_edges.add(edge_key)

            n1 = nodes[node_id]
            n2 = nodes[neighbor_id]
            ax.plot([n1["lon"], n2["lon"]], [n1["lat"], n2["lat"]],
                    color="lightgray", linewidth=1)

    total_distance = 0
    for i in range(len(route) - 1):
        n1 = nodes[route[i]]
        n2 = nodes[route[i + 1]]
        ax.annotate("",
            xy=(n2["lon"], n2["lat"]),
            xytext=(n1["lon"], n1["lat"]),
            arrowprops=dict(arrowstyle="->", color="green", lw=3)
        )
        total_distance += weighted_graph[route[i]][route[i + 1]]["distance"]

    for node_id, data in nodes.items():
        if node_id == route[0]:
            color = "lime"
            label = f"START\n{node_id}: {data['name']}"
        elif node_id == route[-1]:
            color = "red"
            label = f"GOAL\n{node_id}: {data['name']}"
        else:
            color = "white"
            label = f"{node_id}: {data['name']}"

        ax.plot(data["lon"], data["lat"], "ko", markersize=14)
        ax.plot(data["lon"], data["lat"], "o", color=color, markersize=10)
        ax.text(data["lon"], data["lat"] + 0.0003, label,
                fontsize=9, ha="center", fontweight="bold")

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(f"{title}\nRute: {' -> '.join(map(str, route))} | Total: {total_distance*1000:.0f} meter")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

# Test
plot_route(nodes, weighted_graph, [1, 2, 4, 5], "Rute Manual Test")
```

---

## Step 4: Membangun Environment RL dari Graph

### Teori

Environment RL menyediakan interface standar: `reset()`, `step(action)`, dan mengembalikan `(next_state, reward, done)`. Perbedaan dengan grid:

- **State** = `node_id` (bukan tuple (x,y))
- **Action** = index dari daftar neighbor (jumlahnya berbeda tiap node)
- **Reward** = negatif proporsional jarak + bonus besar di goal

### Kode

```python
class MapEnvironment:
    def __init__(self, nodes, weighted_graph, goal_node):
        self.nodes = nodes
        self.graph = weighted_graph
        self.goal_node = goal_node
        self.current_node = None

        self.neighbors = {}
        for node_id in nodes:
            self.neighbors[node_id] = list(weighted_graph[node_id].keys())

    def reset(self, start_node):
        self.current_node = start_node
        return self.current_node

    def get_actions(self, state=None):
        """return jumlah action yang tersedia di state tertentu"""
        if state is None:
            state = self.current_node
        return len(self.neighbors[state])

    def get_neighbor(self, state, action):
        """return node tujuan dari state dan action index"""
        return self.neighbors[state][action]

    def step(self, action):
        """ambil action, return (next_state, reward, done)"""
        neighbors = self.neighbors[self.current_node]

        if action >= len(neighbors):
            return self.current_node, -10, False

        next_node = neighbors[action]
        distance = self.graph[self.current_node][next_node]["distance"]

        # reward: penalti proporsional jarak
        reward = -distance * 100

        done = (next_node == self.goal_node)
        if done:
            reward += 100  # bonus besar sampai tujuan

        self.current_node = next_node
        return next_node, reward, done
```

### Poin Penting

- `self.neighbors[node_id]` menyimpan daftar neighbor dengan urutan tetap agar action index konsisten selama training.
- `get_neighbor(state, action)` mengonversi action index menjadi node tujuan yang sebenarnya.

---

## Step 5: Implementasi Q-Learning pada Graph Peta

### Teori

**Formula Q-learning:**

```
Q(s, a) = Q(s, a) + α × [reward + γ × max(Q(s', a')) - Q(s, a)]
```

- `α` (learning rate): seberapa cepat belajar
- `γ` (discount factor): seberapa penting reward masa depan
- `max(Q(s', a'))`: nilai Q terbaik dari state berikutnya — hanya dari action yang **tersedia** di state tersebut

**Tantangan Q-table di graph:**

Di grid, setiap state punya jumlah action yang sama (4). Di graph, setiap node punya jumlah neighbor berbeda. Jadi Q-table disimpan sebagai **nested dictionary**: `Q[state][action]`.

**Epsilon-greedy di graph:** random pilih dari `len(neighbors)` action (bukan selalu 4).

**Max steps per episode:** mencegah agent berputar-putar tanpa henti (loop).

### Kode

#### Q-Learning Agent

```python
import random

class QLearningAgent:
    def __init__(self, env, alpha=0.1, gamma=0.9, epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01):
        self.env = env
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

        self.q_table = {}
        for node_id in env.nodes:
            num_actions = env.get_actions(node_id)
            self.q_table[node_id] = {a: 0.0 for a in range(num_actions)}

    def choose_action(self, state):
        num_actions = self.env.get_actions(state)

        if random.random() < self.epsilon:
            return random.randint(0, num_actions - 1)
        else:
            q_values = self.q_table[state]
            max_q = max(q_values.values())
            best_actions = [a for a, q in q_values.items() if q == max_q]
            return random.choice(best_actions)

    def learn(self, state, action, reward, next_state, done):
        current_q = self.q_table[state][action]

        if done:
            target = reward
        else:
            max_next_q = max(self.q_table[next_state].values())
            target = reward + self.gamma * max_next_q

        self.q_table[state][action] = current_q + self.alpha * (target - current_q)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
```

#### Training Loop

```python
def train(agent, env, start_node, episodes=1000, max_steps=50):
    rewards_history = []

    for episode in range(episodes):
        state = env.reset(start_node)
        total_reward = 0

        for step in range(max_steps):
            action = agent.choose_action(state)
            next_state, reward, done = env.step(action)
            agent.learn(state, action, reward, next_state, done)

            total_reward += reward
            state = next_state

            if done:
                break

        agent.decay_epsilon()
        rewards_history.append(total_reward)

        if (episode + 1) % 200 == 0:
            avg_reward = sum(rewards_history[-50:]) / 50
            print(f"Episode {episode+1}/{episodes} | "
                  f"Avg Reward (last 50): {avg_reward:.2f} | "
                  f"Epsilon: {agent.epsilon:.4f}")

    return rewards_history

# Training
env = MapEnvironment(nodes, weighted_graph, goal_node=6)
agent = QLearningAgent(env, alpha=0.1, gamma=0.9, epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01)
rewards_history = train(agent, env, start_node=1, episodes=1000, max_steps=50)
```

#### Visualisasi Learning Curve

```python
def plot_learning_curve(rewards_history):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(rewards_history, alpha=0.3, color="blue", label="Per episode")

    window = 50
    if len(rewards_history) >= window:
        moving_avg = []
        for i in range(len(rewards_history) - window + 1):
            moving_avg.append(sum(rewards_history[i:i+window]) / window)
        ax.plot(range(window - 1, len(rewards_history)), moving_avg,
                color="red", linewidth=2, label=f"Moving avg ({window} eps)")

    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.set_title("Learning Curve")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

plot_learning_curve(rewards_history)
```

#### Ekstrak Rute Terbaik dari Q-Table

```python
def extract_best_route(agent, env, start_node, max_steps=20):
    route = [start_node]
    state = start_node

    for _ in range(max_steps):
        if state == env.goal_node:
            break

        q_values = agent.q_table[state]
        best_action = max(q_values, key=q_values.get)
        next_node = env.get_neighbor(state, best_action)

        if next_node in route:
            print(f"Loop terdeteksi di node {next_node}, berhenti.")
            break

        route.append(next_node)
        state = next_node

    return route

best_route = extract_best_route(agent, env, start_node=1)
print(f"Rute terbaik: {' -> '.join(map(str, best_route))}")

# Visualisasi
plot_route(nodes, weighted_graph, best_route, "Rute Hasil Q-Learning")
```

#### Lihat Isi Q-Table

```python
print("=== Q-TABLE ===\n")
for node_id in sorted(agent.q_table.keys()):
    if node_id == env.goal_node:
        continue
    print(f"Node {node_id} ({nodes[node_id]['name']}):")
    for action, q_value in agent.q_table[node_id].items():
        neighbor = env.get_neighbor(node_id, action)
        print(f"  Action {action} (ke Node {neighbor}): Q = {q_value:.2f}")

    best_action = max(agent.q_table[node_id], key=agent.q_table[node_id].get)
    best_neighbor = env.get_neighbor(node_id, best_action)
    print(f"  >>> Pilihan terbaik: ke Node {best_neighbor}")
    print()
```

---

## Bonus: Sistem Reward (Penjelasan Detail)

### Prinsip Dasar

Agent harus "merasa rugi" setiap kali melangkah, dan semakin jauh jaraknya semakin rugi. Tapi kalau sampai tujuan, dapat bonus besar.

### Tiga Kondisi Reward

#### 1. Setiap langkah normal — penalti proporsional jarak

```python
reward = -distance * 100
```

Contoh:
- Jarak Node 1 → Node 2 = 0.31 km → reward = **-31.0**
- Jarak Node 1 → Node 3 = 0.45 km → reward = **-45.0**

Langkah yang lebih jauh = penalti lebih besar → agent belajar memilih ruas jalan pendek.

#### 2. Sampai di goal — bonus besar

```python
if done:
    reward += 100
```

Contoh: langkah terakhir jaraknya 0.3 km → reward = (-30) + 100 = **+70.0**

Tanpa bonus ini, semua reward negatif dan agent tidak punya motivasi untuk sampai tujuan.

#### 3. Action tidak valid — penalti besar

```python
if action >= len(neighbors):
    return self.current_node, -10, False
```

Safety net, jarang terjadi.

### Kenapa Dikali 100?

Jarak antar node kita sangat kecil (0.2 - 0.5 km). Tanpa pengali, perbedaan reward antar rute terlalu tipis dan agent lambat belajar. Mengalikan 100 memperbesar perbedaan → agent lebih sensitif terhadap pilihan rute.

### Kenapa Tidak Pakai Reward -1 Tetap Seperti di Grid?

Kalau setiap langkah reward-nya sama (-1), agent hanya belajar **meminimalkan jumlah langkah**, bukan meminimalkan jarak. Di peta nyata, rute 3 langkah bisa lebih jauh dari rute 5 langkah kalau ruas jalannya panjang-panjang. Reward proporsional jarak = agent meminimalkan **jarak total**.

### Contoh Perbandingan

```
Rute A: 1 -> 2 -> 4 -> 6
  Langkah 1→2:  reward = -(jarak × 100)
  Langkah 2→4:  reward = -(jarak × 100)
  Langkah 4→6:  reward = -(jarak × 100) + 100 (bonus goal)
  Total reward = jumlah semua reward

Rute B: 1 -> 3 -> 5 -> 6
  (sama formatnya)

Rute dengan total reward LEBIH TINGGI (kurang negatif) = rute LEBIH PENDEK
```

---

## Bonus: Visualisasi Q-Table pada Graph

### Tantangan

Di grid, Q-table berbentuk tabel rapi (setiap state punya 4 action). Di graph, setiap node punya jumlah neighbor berbeda → tabel **tidak rata** (ragged):

```
State    | Action 0       | Action 1       | Action 2
---------|----------------|----------------|----------
Node 1   | ke Node 2: 0.5 | ke Node 3: 1.2 |    —
Node 2   | ke Node 1: 0.3 | ke Node 4: 0.8 | ke Node 3: 0.1
Node 3   | ke Node 1: 0.4 | ke Node 5: 1.5 |    —
```

Kolom kosong (—) = node tersebut punya lebih sedikit neighbor.

### Kode Heatmap Q-Table

```python
def plot_qtable(agent, env, nodes):
    node_ids = sorted([n for n in agent.q_table.keys() if n != env.goal_node])
    max_actions = max(len(agent.q_table[n]) for n in node_ids)

    import math
    grid = []
    y_labels = []
    cell_labels = []

    for node_id in node_ids:
        row = []
        label_row = []
        for a in range(max_actions):
            if a in agent.q_table[node_id]:
                q_val = agent.q_table[node_id][a]
                neighbor = env.get_neighbor(node_id, a)
                row.append(q_val)
                label_row.append(f"ke {neighbor}\n{q_val:.1f}")
            else:
                row.append(float("nan"))
                label_row.append("")
        grid.append(row)
        cell_labels.append(label_row)
        y_labels.append(f"Node {node_id}\n({nodes[node_id]['name']})")

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, row in enumerate(grid):
        for j, val in enumerate(row):
            if math.isnan(val):
                ax.add_patch(plt.Rectangle((j, i), 1, 1,
                    facecolor="lightgray", edgecolor="black", linewidth=1))
                ax.text(j + 0.5, i + 0.5, "—", ha="center", va="center",
                        fontsize=12, color="gray")
            else:
                all_vals = [v for row2 in grid for v in row2 if not math.isnan(v)]
                min_q = min(all_vals)
                max_q = max(all_vals)

                if max_q != min_q:
                    norm = (val - min_q) / (max_q - min_q)
                else:
                    norm = 0.5

                color = plt.cm.RdYlGn(norm)
                ax.add_patch(plt.Rectangle((j, i), 1, 1,
                    facecolor=color, edgecolor="black", linewidth=1))
                ax.text(j + 0.5, i + 0.5, cell_labels[i][j],
                        ha="center", va="center", fontsize=9, fontweight="bold")

    ax.set_xlim(0, max_actions)
    ax.set_ylim(0, len(node_ids))
    ax.set_xticks([i + 0.5 for i in range(max_actions)])
    ax.set_xticklabels([f"Action {i}" for i in range(max_actions)])
    ax.set_yticks([i + 0.5 for i in range(len(node_ids))])
    ax.set_yticklabels(y_labels)
    ax.invert_yaxis()
    ax.set_title("Q-Table Heatmap\nHijau = Q tinggi (terbaik), Merah = Q rendah, Abu = tidak ada action")
    plt.tight_layout()
    plt.show()

plot_qtable(agent, env, nodes)
```

---

## Referensi Perbandingan: Grid vs Graph

| Aspek | Grid Q-Learning | Graph Peta Q-Learning |
|---|---|---|
| **State** | Koordinat (x, y) | Node ID (integer) |
| **Action** | 4 arah tetap (atas/bawah/kiri/kanan) | Neighbor nodes (jumlah bervariasi tiap node) |
| **Cost per langkah** | Selalu 1 (atau tetap) | Jarak haversine (bervariasi) |
| **Jumlah action** | Selalu sama (4) | Tergantung jumlah jalan di persimpangan |
| **Q-table** | Array/matrix 2D rapi | Nested dictionary (ragged) |
| **Reward** | -1 per langkah | -jarak × 100 per langkah |
| **Koordinat** | Grid index | Latitude & Longitude |
| **Jarak** | Manhattan/Euclidean | Haversine (kelengkungan bumi) |

---

## Library yang Digunakan

| Library | Fungsi | Tipe |
|---|---|---|
| `math` | Formula haversine | Standard library |
| `random` | Epsilon-greedy exploration | Standard library |
| `json` / `xml.etree` | Parsing data OSM (nanti) | Standard library |
| `urllib` | Ambil data dari Overpass API (nanti) | Standard library |
| `matplotlib` | Visualisasi graph dan rute | Eksternal |
| `numpy` | Opsional, mempercepat operasi | Eksternal |

---

## Next Steps

- **Step 6:** Implementasi Dijkstra sebagai baseline perbandingan
- **Step 7:** Menggunakan data peta nyata dari OpenStreetMap
- **Step 8:** Skalabilitas — menangani graph yang lebih besar
- **Step 9:** Eksplorasi Deep Q-Network (DQN) untuk graph besar