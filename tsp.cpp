#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <sstream>
#include <iomanip>
#include <string>
#include <ctime>
#include <cstdlib>

using namespace std;

// A city is just an id and a pair of coordinates
struct City {
    int id;
    double x, y;
};

double cityDist(const City& a, const City& b) {
    double dx = a.x - b.x;
    double dy = a.y - b.y;
    return sqrt(dx * dx + dy * dy);
}

// Build a full distance matrix so we don't recompute distances
vector<vector<double>> buildDistMatrix(const vector<City>& cities) {
    int n = cities.size();
    vector<vector<double>> d(n, vector<double>(n, 0.0));
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            d[i][j] = cityDist(cities[i], cities[j]);
    return d;
}

// Total cost of a tour (tour ends where it starts)
double tourCost(const vector<int>& tour, const vector<vector<double>>& d) {
    double cost = 0;
    for (int i = 0; i + 1 < (int)tour.size(); i++)
        cost += d[tour[i]][tour[i + 1]];
    return cost;
}

// TSPLIB file reader
//
// Handles the common EUC_2D format:
//   NAME : xxx
//   TYPE : TSP
//   DIMENSION : n
//   EDGE_WEIGHT_TYPE : EUC_2D
//   NODE_COORD_SECTION
//   1 x1 y1
//   2 x2 y2
//   ...
//   EOF
vector<City> readTSPLIB(const string& filename) {
    vector<City> cities;
    ifstream file(filename);

    if (!file.is_open()) {
        cout << "Cannot open " << filename << endl;
        return cities;
    }

    string line;
    bool readingCoords = false;

    while (getline(file, line)) {
        // skip empty lines
        if (line.empty()) continue;

        // check for the start of coordinate data
        if (line.find("NODE_COORD_SECTION") != string::npos) {
            readingCoords = true;
            continue;
        }

        // stop at EOF marker
        if (line.find("EOF") != string::npos) break;

        if (readingCoords) {
            stringstream ss(line);
            City c;
            ss >> c.id >> c.x >> c.y;
            c.id--;  // convert to 0-indexed internally
            cities.push_back(c);
        }
    }

    file.close();
    cout << "Loaded " << cities.size() << " cities from " << filename << endl;
    return cities;
}

// Generate random cities for testing when no file is available
vector<City> generateRandom(int n) {
    vector<City> cities(n);
    srand(42);  // fixed seed so results are reproducible
    for (int i = 0; i < n; i++) {
        cities[i].id = i;
        cities[i].x = rand() % 1000;
        cities[i].y = rand() % 1000;
    }
    return cities;
}

// Write cities in TSPLIB format so they can be reused
void writeSampleTSP(const string& filename, const vector<City>& cities) {
    ofstream out(filename);
    out << "NAME : sample" << cities.size() << endl;
    out << "TYPE : TSP" << endl;
    out << "DIMENSION : " << cities.size() << endl;
    out << "EDGE_WEIGHT_TYPE : EUC_2D" << endl;
    out << "NODE_COORD_SECTION" << endl;
    for (int i = 0; i < (int)cities.size(); i++)
        out << (i + 1) << " " << cities[i].x << " " << cities[i].y << endl;
    out << "EOF" << endl;
    out.close();
}

// Print a tour, truncating if it has too many cities
void printTour(const vector<int>& tour) {
    int n = tour.size();
    if (n <= 25) {
        for (int i = 0; i < n; i++) {
            if (i > 0) cout << " -> ";
            cout << tour[i];
        }
    } else {
        // show first 8 and last 4
        for (int i = 0; i < 8; i++) {
            if (i > 0) cout << " -> ";
            cout << tour[i];
        }
        cout << " -> ... -> ";
        for (int i = n - 4; i < n; i++) {
            if (i > n - 4) cout << " -> ";
            cout << tour[i];
        }
    }
    cout << endl;
}


// METHOD 1: NEAREST NEIGHBOR HEURISTIC
//
// Start at city 0.  At each step, go to the closest city
// we haven't visited yet.  Very fast, but often gives a
// mediocre tour.
vector<int> nearestNeighbor(const vector<vector<double>>& d, double& cost) {
    int n = d.size();
    vector<bool> visited(n, false);
    vector<int> tour;

    int curr = 0;
    visited[0] = true;
    tour.push_back(0);

    for (int step = 1; step < n; step++) {
        int best = -1;
        double bestDist = 1e18;
        for (int j = 0; j < n; j++) {
            if (!visited[j] && d[curr][j] < bestDist) {
                bestDist = d[curr][j];
                best = j;
            }
        }
        visited[best] = true;
        tour.push_back(best);
        curr = best;
    }

    tour.push_back(0);  // return to start
    cost = tourCost(tour, d);
    return tour;
}


// METHOD 2: HELD-KARP EXACT DP
//
// Classic bitmask DP.  State = (set of visited cities, current city).
// dp[mask][i] = minimum cost to visit exactly the cities in mask,
//               starting from city 0 and ending at city i.
//
// Time:  O(n^2 * 2^n)
// Space: O(n * 2^n)
//
// Only practical for n <= 20 or so.
vector<int> heldKarp(const vector<vector<double>>& d, double& optCost) {
    int n = d.size();
    if (n > 20) {
        cout << "  n=" << n << " is too large for exact DP (limit is 20)" << endl;
        optCost = -1;
        return {};
    }

    int totalMasks = 1 << n;

    // dp[mask][i] = best cost for state (mask, i)
    // parent[mask][i] = which city we came from to reach (mask, i)
    vector<vector<double>> dp(totalMasks, vector<double>(n, 1e18));
    vector<vector<int>> parent(totalMasks, vector<int>(n, -1));

    // base case: we start at city 0, only city 0 is visited
    dp[1][0] = 0.0;

    for (int mask = 1; mask < totalMasks; mask++) {
        for (int u = 0; u < n; u++) {
            // u must be in mask and reachable
            if (!(mask & (1 << u))) continue;
            if (dp[mask][u] >= 1e18) continue;

            // try extending to each unvisited city v
            for (int v = 0; v < n; v++) {
                if (mask & (1 << v)) continue;  // already visited

                int newMask = mask | (1 << v);
                double newCost = dp[mask][u] + d[u][v];

                if (newCost < dp[newMask][v]) {
                    dp[newMask][v] = newCost;
                    parent[newMask][v] = u;
                }
            }
        }
    }

    // find the best last city (then we return to city 0)
    int fullMask = totalMasks - 1;
    optCost = 1e18;
    int lastCity = -1;
    for (int i = 1; i < n; i++) {
        double c = dp[fullMask][i] + d[i][0];
        if (c < optCost) {
            optCost = c;
            lastCity = i;
        }
    }

    // trace back through parent pointers to reconstruct the tour
    vector<int> tour;
    int mask = fullMask;
    int curr = lastCity;
    while (curr != -1) {
        tour.push_back(curr);
        int prev = parent[mask][curr];
        mask ^= (1 << curr);
        curr = prev;
    }
    reverse(tour.begin(), tour.end());
    tour.push_back(tour[0]);  // close the loop

    return tour;
}


// METHOD 3: BEAM SEARCH APPROXIMATE DP
//
// This is the core "approximate dynamic programming" method.
//
// It works exactly like Held-Karp, but instead of keeping ALL
// states at each stage, we only keep the best B states (the
// "beam width").  This makes it tractable for larger n at the
// cost of optimality.
//
// At stage k (meaning k cities have been visited):
//   - We have a set of states, each recording:
//       which cities are visited, current city, cost so far, path
//   - For each state, we try extending to every unvisited city
//   - We collect all these new states, sort by cost, and keep
//     only the best B of them
//
// The larger the beam width, the closer to optimal (but slower).
//
// Time per stage: O(B * n) expansions, O(B*n*log(B*n)) for sorting
// Total time: O(n * B * n * log(B*n))
struct DPState {
    vector<bool> visited;   // which cities have been visited
    int currentCity;        // where we are right now
    double cost;            // total cost of the path so far
    vector<int> path;       // the actual sequence of cities
};

vector<int> beamSearchDP(const vector<vector<double>>& d,
                         int beamWidth, double& bestCost) {
    int n = d.size();

    // start at city 0
    DPState init;
    init.visited.assign(n, false);
    init.visited[0] = true;
    init.currentCity = 0;
    init.cost = 0.0;
    init.path.push_back(0);

    vector<DPState> beam;
    beam.push_back(init);

    // we need n-1 more stages to visit all cities
    for (int stage = 1; stage < n; stage++) {
        vector<DPState> candidates;

        // expand every state in the current beam
        for (int s = 0; s < (int)beam.size(); s++) {
            DPState& cur = beam[s];

            // try adding each unvisited city
            for (int j = 0; j < n; j++) {
                if (cur.visited[j]) continue;

                DPState next;
                next.visited = cur.visited;
                next.visited[j] = true;
                next.currentCity = j;
                next.cost = cur.cost + d[cur.currentCity][j];
                next.path = cur.path;
                next.path.push_back(j);

                candidates.push_back(next);
            }
        }

        // sort candidates by cost (cheaper is better)
        sort(candidates.begin(), candidates.end(),
             [](const DPState& a, const DPState& b) {
                 return a.cost < b.cost;
             });

        // prune: keep only the best beamWidth states
        if ((int)candidates.size() > beamWidth)
            candidates.resize(beamWidth);

        beam = candidates;

        // progress indicator for larger instances
        if (n > 20 && stage % 10 == 0)
            cout << "  stage " << stage << "/" << n - 1
                 << ", beam size " << beam.size() << endl;
    }

    // all cities visited, find the best complete tour
    // (add the return edge to city 0)
    bestCost = 1e18;
    vector<int> bestTour;
    for (int s = 0; s < (int)beam.size(); s++) {
        double total = beam[s].cost + d[beam[s].currentCity][0];
        if (total < bestCost) {
            bestCost = total;
            bestTour = beam[s].path;
        }
    }
    bestTour.push_back(0);  // close the loop

    return bestTour;
}


// METHOD 4: 2-OPT LOCAL SEARCH
//
// Takes an existing tour and tries to improve it by reversing
// segments.  For every pair of edges (i-1,i) and (j,j+1),
// check if removing them and reconnecting in the other way
// gives a shorter tour.  If yes, reverse the segment between
// i and j.  Repeat until no more improvements are found.
//
// This is used as a post-processing step on top of any method.
vector<int> twoOpt(vector<int> tour, const vector<vector<double>>& d,
                   double& cost) {
    // tour has n+1 entries: [city0, city1, ..., cityN-1, city0]
    int n = (int)tour.size() - 1;
    bool improved = true;
    int passes = 0;

    while (improved) {
        improved = false;
        passes++;

        for (int i = 1; i < n - 1; i++) {
            for (int j = i + 1; j < n; j++) {
                // current edges: (tour[i-1], tour[i]) and (tour[j], tour[j+1])
                // proposed edges: (tour[i-1], tour[j]) and (tour[i], tour[j+1])
                double oldDist = d[tour[i - 1]][tour[i]] + d[tour[j]][tour[j + 1]];
                double newDist = d[tour[i - 1]][tour[j]] + d[tour[i]][tour[j + 1]];

                if (newDist < oldDist - 1e-10) {
                    // reversing the segment [i..j] gives a better tour
                    reverse(tour.begin() + i, tour.begin() + j + 1);
                    improved = true;
                }
            }
        }
    }

    cost = tourCost(tour, d);
    cout << "  2-opt finished after " << passes << " passes" << endl;
    return tour;
}


// MAIN
int main() {
    cout << "Traveling Salesman Problem" << endl;
    cout << "Approximate Dynamic Programming Solver" << endl;
    cout << string(50, '-') << endl;

    // let the user pick a data source
    int source;
    cout << "\nData source:" << endl;
    cout << "  1  Generate random cities" << endl;
    cout << "  2  Read from TSPLIB file" << endl;
    cout << "Choice: ";
    cin >> source;

    vector<City> cities;

    if (source == 2) {
        string filename;
        cout << "Filename: ";
        cin >> filename;
        cities = readTSPLIB(filename);
        if (cities.empty()) {
            cout << "Could not load file, falling back to random." << endl;
            source = 1;
        }
    }

    if (source == 1) {
        int n;
        cout << "How many cities? (try 10-50): ";
        cin >> n;
        if (n < 3) {
            cout << "Need at least 3, using 10." << endl;
            n = 10;
        }
        cities = generateRandom(n);
        writeSampleTSP("sample.tsp", cities);
        cout << "Generated " << n << " random cities (saved to sample.tsp)" << endl;
    }

    int n = cities.size();
    cout << "\nWorking with " << n << " cities\n" << endl;

    // show a few cities
    int show = min(n, 8);
    for (int i = 0; i < show; i++)
        cout << "  City " << setw(3) << i
             << ": (" << cities[i].x << ", " << cities[i].y << ")" << endl;
    if (n > 8)
        cout << "  ... and " << n - 8 << " more" << endl;

    // build distance matrix
    vector<vector<double>> d = buildDistMatrix(cities);

    // we will store results here for the final summary
    struct Result {
        string method;
        double cost;
        double seconds;
    };
    vector<Result> results;

    cout << "\n" << string(50, '-') << endl;

    // ----- 1. Nearest Neighbor -----
    {
        cout << "\n[1] Nearest Neighbor" << endl;
        double cost;
        clock_t t0 = clock();
        vector<int> tour = nearestNeighbor(d, cost);
        double elapsed = (double)(clock() - t0) / CLOCKS_PER_SEC;

        cout << "  Cost: " << fixed << setprecision(2) << cost << endl;
        cout << "  Time: " << elapsed << " sec" << endl;
        cout << "  Tour: ";
        printTour(tour);

        results.push_back({"Nearest Neighbor", cost, elapsed});

        // improve with 2-opt
        cout << "\n[2] Nearest Neighbor + 2-opt" << endl;
        double cost2;
        t0 = clock();
        vector<int> tour2 = twoOpt(tour, d, cost2);
        double elapsed2 = (double)(clock() - t0) / CLOCKS_PER_SEC;

        cout << "  Cost: " << fixed << setprecision(2) << cost2 << endl;
        cout << "  Time: " << elapsed2 << " sec" << endl;
        cout << "  Tour: ";
        printTour(tour2);

        results.push_back({"NN + 2-opt", cost2, elapsed2});
    }

    // ----- 2. Held-Karp exact DP -----
    {
        cout << "\n[3] Held-Karp Exact DP" << endl;
        if (n <= 20) {
            double cost;
            clock_t t0 = clock();
            vector<int> tour = heldKarp(d, cost);
            double elapsed = (double)(clock() - t0) / CLOCKS_PER_SEC;

            cout << "  Cost: " << fixed << setprecision(2) << cost
                 << " (this is optimal)" << endl;
            cout << "  Time: " << elapsed << " sec" << endl;
            cout << "  Tour: ";
            printTour(tour);

            results.push_back({"Held-Karp (optimal)", cost, elapsed});
        } else {
            cout << "  Skipped: n=" << n << " is too large (limit 20)" << endl;
        }
    }

    // ----- 3. Beam Search Approximate DP -----
    {
        // pick a beam width based on problem size
        int beamWidth;
        if (n <= 15)      beamWidth = 2000;
        else if (n <= 25)  beamWidth = 1000;
        else if (n <= 40)  beamWidth = 500;
        else               beamWidth = 200;

        cout << "\n[4] Beam Search Approximate DP (beam=" << beamWidth << ")" << endl;
        double cost;
        clock_t t0 = clock();
        vector<int> tour = beamSearchDP(d, beamWidth, cost);
        double elapsed = (double)(clock() - t0) / CLOCKS_PER_SEC;

        cout << "  Cost: " << fixed << setprecision(2) << cost << endl;
        cout << "  Time: " << elapsed << " sec" << endl;
        cout << "  Tour: ";
        printTour(tour);

        results.push_back({"Beam Search ADP", cost, elapsed});

        // improve with 2-opt
        cout << "\n[5] Beam Search + 2-opt" << endl;
        double cost2;
        t0 = clock();
        vector<int> tour2 = twoOpt(tour, d, cost2);
        double elapsed2 = (double)(clock() - t0) / CLOCKS_PER_SEC;

        cout << "  Cost: " << fixed << setprecision(2) << cost2 << endl;
        cout << "  Time: " << elapsed2 << " sec" << endl;
        cout << "  Tour: ";
        printTour(tour2);

        results.push_back({"Beam Search + 2-opt", cost2, elapsed2});
    }

    // ----- Summary table -----
    cout << "\n" << string(55, '=') << endl;
    cout << "SUMMARY" << endl;
    cout << string(55, '=') << endl;
    cout << left << setw(25) << "Method"
         << right << setw(15) << "Cost"
         << setw(15) << "Time (s)" << endl;
    cout << string(55, '-') << endl;

    for (int i = 0; i < (int)results.size(); i++) {
        cout << left << setw(25) << results[i].method
             << right << setw(15) << fixed << setprecision(2) << results[i].cost
             << setw(15) << setprecision(4) << results[i].seconds << endl;
    }
    cout << string(55, '-') << endl;

    // show how beam search compares to nearest neighbor
    if (results.size() >= 2) {
        double nnCost = results[0].cost;
        double bsCost = results[results.size() - 1].cost;
        double improvement = 100.0 * (nnCost - bsCost) / nnCost;
        cout << "\nBest result is " << fixed << setprecision(1)
             << improvement << "% better than Nearest Neighbor" << endl;
    }

    return 0;
}