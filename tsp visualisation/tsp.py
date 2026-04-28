import folium
import math
from itertools import combinations

# -----------------------------
# Real Indian Cities (lat, long)
# -----------------------------
cities = {
    "Nagpur": (21.1458, 79.0882),
    "Mumbai": (19.0760, 72.8777),
    "Delhi": (28.7041, 77.1025),
    "Pune": (18.5204, 73.8567),
    "Hyderabad": (17.3850, 78.4867),
    "Bhopal": (23.2599, 77.4126),
    "Indore": (22.7196, 75.8577),
    "Jaipur": (26.9124, 75.7873)
}

city_names = list(cities.keys())
coords = list(cities.values())
n = len(coords)

# -----------------------------
# Distance
# -----------------------------
def dist(a, b):
    return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)

d = [[dist(coords[i], coords[j]) for j in range(n)] for i in range(n)]

def tour_cost(path):
    return sum(d[path[i]][path[i+1]] for i in range(len(path)-1))

# -----------------------------
# Nearest Neighbor
# -----------------------------
def nearest_neighbor():
    visited = [False]*n
    path = [0]
    visited[0] = True

    for _ in range(n-1):
        last = path[-1]
        next_city = min(
            [j for j in range(n) if not visited[j]],
            key=lambda j: d[last][j]
        )
        path.append(next_city)
        visited[next_city] = True

    path.append(0)
    return path

# -----------------------------
# Held-Karp (Optimal DP)
# -----------------------------
def held_karp():
    dp = {}

    for i in range(1, n):
        dp[(1 << i, i)] = (d[0][i], 0)

    for size in range(2, n):
        for subset in combinations(range(1, n), size):
            bits = sum(1 << i for i in subset)

            for j in subset:
                prev_bits = bits & ~(1 << j)
                res = []

                for k in subset:
                    if k == j:
                        continue
                    res.append((dp[(prev_bits, k)][0] + d[k][j], k))

                dp[(bits, j)] = min(res)

    bits = (1 << n) - 2
    res = []

    for j in range(1, n):
        res.append((dp[(bits, j)][0] + d[j][0], j))

    opt_cost, parent = min(res)

    path = [0]
    last = parent

    for _ in range(n-1):
        path.append(last)
        new_bits = bits & ~(1 << last)
        _, last = dp[(bits, last)]
        bits = new_bits

    path.append(0)
    return path

# -----------------------------
# Beam Search (Approx DP)
# -----------------------------
class State:
    def __init__(self, path, visited, cost, curr):
        self.path = path
        self.visited = visited
        self.cost = cost
        self.curr = curr

def beam_search(beam_width=4):
    beam = [State([0], [False]*n, 0, 0)]
    beam[0].visited[0] = True

    for _ in range(n-1):
        candidates = []

        for state in beam:
            for j in range(n):
                if not state.visited[j]:
                    new_visited = state.visited[:]
                    new_visited[j] = True

                    new_path = state.path + [j]
                    new_cost = state.cost + d[state.curr][j]

                    candidates.append(State(new_path, new_visited, new_cost, j))

        candidates.sort(key=lambda x: x.cost)
        beam = candidates[:beam_width]

    best = min(beam, key=lambda x: x.cost + d[x.curr][0])
    return best.path + [0]

# -----------------------------
# 2-opt optimization
# -----------------------------
def two_opt(path):
    best = path
    improved = True

    while improved:
        improved = False
        for i in range(1, n-1):
            for j in range(i+1, n):
                if j-i == 1:
                    continue

                new_path = best[:]
                new_path[i:j] = best[j-1:i-1:-1]

                if tour_cost(new_path) < tour_cost(best):
                    best = new_path
                    improved = True
    return best

# -----------------------------
# Plot on REAL MAP
# -----------------------------
def plot_map(path, title, color):
    m = folium.Map(location=[22.5, 78.9], zoom_start=5, tiles="CartoDB positron")

    # markers
    for name, (lat, lon) in cities.items():
        folium.Marker(
            [lat, lon],
            popup=name,
            icon=folium.Icon(color="blue", icon="info-sign")
        ).add_to(m)

    # route
    route = [(coords[i][0], coords[i][1]) for i in path]

    folium.PolyLine(
        route,
        color=color,
        weight=6,
        opacity=0.8
    ).add_to(m)

    cost = tour_cost(path)

    # title overlay
    title_html = f"""
        <h3 align="center" style="font-size:16px">
        <b>{title} | Cost: {cost:.2f}</b>
        </h3>
    """
    m.get_root().html.add_child(folium.Element(title_html))

    m.save(f"{title}.html")
    print(f"{title}.html generated!")

# -----------------------------
# RUN ALL
# -----------------------------
nn = nearest_neighbor()
hk = held_karp()
beam = beam_search()
beam_opt = two_opt(beam)

plot_map(nn, "Nearest_Neighbor", "blue")
plot_map(hk, "Held_Karp_Optimal", "red")
plot_map(beam, "Beam_Search", "orange")
plot_map(beam_opt, "Beam_2opt_Final", "green")

print("\nCosts Comparison:")
print("Nearest Neighbor:", tour_cost(nn))
print("Held-Karp (Optimal):", tour_cost(hk))
print("Beam Search:", tour_cost(beam))
print("Beam + 2-opt:", tour_cost(beam_opt))