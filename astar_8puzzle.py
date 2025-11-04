import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import heapq
import itertools
import time
import tracemalloc

'''
A* Algoritam za 8-Puzzle — Analiza i Poređenje Heuristika

Opis programa:
Ovaj program implementira i poredi tri heurističke funkcije u okviru A* algoritma 
za rešavanje klasičnog problema slagalice 8-puzzle. Cilj algoritma je da pronađe 
najkraći niz poteza koji vodi od početne konfiguracije do ciljnog stanja table.

Implementirane heuristike

1. Misplaced Tiles (pogrešno postavljene pločice)
   - Broji koliko pločica nije na svom cilju.  
   - Jednostavna, ali najmanje informisana heuristika.  

2. Manhattan Distance (Manhattan rastojanje)
   - Sabira rastojanja svake pločice od njenog ciljnog položaja po redovima i kolonama.  
   - Daje bolju procenu od prethodne heuristike.  

3. Linear Conflict (linearni konflikt)
   - Nadograđuje Manhattan rastojanje dodavanjem kazne za pločice koje su 
     u istoj vrsti ili koloni, ali se međusobno blokiraju.  
   - Najpreciznija, ali i najskuplja heuristika po vremenu izvođenja.

Funkcionalne celine programa:

1. Pomoćne funkcije:
   - `find_blank(state)`: pronalazi koordinate praznog polja (0).  
   - `possible_moves(state)`: generiše sva moguća sledeća stanja pomeranjem praznog polja.  
   - `is_solvable(state)`: proverava da li je data početna konfiguracija rešiva 
     putem izračunavanja broja inverzija.  

2. A* algoritam (`astar(start, heuristic)`):
   - Implementacija A* pretrage sa praćenjem metrika (vreme, memorija, broj čvorova).  
   - Koristi prioritetni red (heapq) sa tiebreaker brojačem (`itertools.count()`) 
     kako bi se obezbedilo determinističko sortiranje čvorova sa istom vrednošću funkcije f.  
   - Za svaki heuristički pristup meri:
       • broj poteza do rešenja,  
       • broj proširenih čvorova,  
       • broj generisanih čvorova,  
       • maksimalnu veličinu reda,  
       • ukupno vreme izvršavanja,  
       • vršnu upotrebu memorije (KB).  

3. Vizuelizacija rezultata:
   - Interaktivni prikaz rešenja po koracima (strelice ← i → za navigaciju).  
   - Tabelarni prikaz metrika za svaku heuristiku.  
   - Dijagrami (stubičasti grafikoni) koji prikazuju efikasnost heuristika 
     prema broju čvorova, vremenu i potrošnji memorije.

Uputstvo za upotrebu:
1. U promenljivoj `start` definiše se početno stanje slagalice.  
2. Pokretanjem programa automatski se proverava da li je slagalica rešiva.  
3. Ako jeste, A* algoritam se pokreće sa sve tri heuristike, a rezultati se 
   prikazuju kroz tabele, grafikone i animirane prikaze.

Tehničke napomene:
• Program je implementiran za standardnu 3x3 (8-puzzle) slagalicu.  
• Zahteva sledeće Python biblioteke: `numpy`, `matplotlib`, `heapq`, `itertools`, `time`, `tracemalloc`.  
• Koristi TkAgg backend za interaktivne prozore.  
• Rezultati vizuelizacije se prikazuju u posebnim pop-up prozorima.  

Autor: Mila Deušić
Datum: 10/12/2025
'''

# Use TkAgg for pop-up windows
matplotlib.use('TkAgg')

# Puzzle configuration
GOAL = np.array([[1, 2, 3],
                 [4, 5, 6],
                 [7, 8, 0]])

start = np.array([[2, 3, 1],
                  [4, 5, 6],
                  [7, 8, 0]])

# Puzzle utilities

# Manhattan sumira vertikalne i horizontalne poteze potrebne da svaka plocica stigne na svoje pravo mesto.
def manhattan(state):
    dist = 0
    for i in range(1, 9):
        x1, y1 = np.where(state == i)
        x2, y2 = np.where(GOAL == i)
        dist += abs(x1[0]-x2[0]) + abs(y1[0]-y2[0])
    return dist

# Misplaced broji plocice koje nisu na svom pravom mestu
def misplaced_tiles(state):
    return np.sum((state != GOAL) & (state != 0))

# Racuna heuristiku Linear Conflict- prosirenu verziju Manhattan distance.
# Dodaje kaznu (2 poteza) za svaki konfliktnu plocicu koja je u istoj vrsti ili koloni
def linear_conflict(state):
    dist = manhattan(state)
    conflict = 0
    # Row conflicts
    for i in range(3):
        row = state[i, :]
        goal_row = GOAL[i, :]
        for x in range(3):
            if row[x] != 0 and row[x] in goal_row:
                for y in range(x + 1, 3):
                    if row[y] != 0 and row[y] in goal_row:
                        goal_x = np.where(GOAL == row[x])[1][0]
                        goal_y = np.where(GOAL == row[y])[1][0]
                        if goal_x > goal_y:
                            conflict += 2
    # Column conflicts
    for j in range(3):
        col = state[:, j]
        goal_col = GOAL[:, j]
        for x in range(3):
            if col[x] != 0 and col[x] in goal_col:
                for y in range(x + 1, 3):
                    if col[y] != 0 and col[y] in goal_col:
                        goal_x = np.where(GOAL == col[x])[0][0]
                        goal_y = np.where(GOAL == col[y])[0][0]
                        if goal_x > goal_y:
                            conflict += 2
    return dist + conflict

def find_blank(state):
    x, y = np.where(state == 0)
    return int(x[0]), int(y[0])

# possible_moves pronalzi sve moguce slece poteze
# ima 4 poteza: levo, desno, gore, i dole-> predstavljene kao par (i,j)
# Potez mora biti proveren da je validan-> nije prelazio granice table
# Uradi swap sa prazno mesto-> new_state[x, y] je trenutna pozicija prazne mesta
# Dodaj novo stanje do listu poteza
def possible_moves(state):
    x, y = find_blank(state)
    moves = []
    for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
        nx, ny = x + dx, y + dy
        if 0 <= nx < 3 and 0 <= ny < 3:
            new_state = state.copy()
            new_state[x, y], new_state[nx, ny] = new_state[nx, ny], new_state[x, y] # swap
            moves.append(new_state)
    return moves

# Ne moze svaka konfiguracija 8-puzzle da se resi. Imas neke pocetne stanje koje nemaju resenja.
# Moze da se proveri ako 8-puzzle ima resenje kroz brojenje inverzije.
# Inverzija je par plocice koji nisu uredjene ili na pravom mestom.
# Za svaki par (i,j) gleda se dal je i>j? ako jeste, onda se broji kao inverzija.
# Ako je suma inverzija parna, onda ima resenje. U suprotnom, nema resenje.
def is_solvable(state):
    flat = state.flatten()
    flat = flat[flat != 0] # skida nulu
    inversions = sum(flat[i] > flat[j] for i in range(len(flat)) for j in range(i + 1, len(flat)))
    return inversions % 2 == 0

# A* with metrics tracking
def astar(start, heuristic):
    # brojac da resi nodes kada imaju iste f vrednosti. (Tiebreaker index). Heap sortira po slecom elementu ako je predhotni poredjenje nereseno.
    counter = itertools.count()
    pq = []
    heapq.heappush(pq, (heuristic(start), next(counter), 0, start, []))
    visited = set()

    nodes_expanded = 0
    nodes_generated = 0
    max_queue_size = 1

    start_time = time.perf_counter()
    tracemalloc.start()

    while pq:
        max_queue_size = max(max_queue_size, len(pq))
        # f-> prioritet (manje je bolje)
        # counter-> tiebreaker index
        # g-> cuva cumulative trosak (da ne mora od pocetka da se racuna)
        # path-> cuva se kompletan u svakom elementu (lose za memoriju)
        f, _, g, state, path = heapq.heappop(pq)
        state_tuple = tuple(state.flatten())
        if state_tuple in visited:
            continue
        visited.add(state_tuple)
        nodes_expanded += 1

        # trenutno stanje je cilj
        if np.array_equal(state, GOAL):
            elapsed = time.perf_counter() - start_time
            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return path + [state], nodes_expanded, nodes_generated, max_queue_size, elapsed, peak / 1024

        # prosirenje suseda
        for move in possible_moves(state):
            nodes_generated += 1
            move_tuple = tuple(move.flatten())
            if move_tuple not in visited:
                # new node na heap: f, counter, stvarni trosak, move stanje, prosirena putanja.
                heapq.heappush(pq, (g + 1 + heuristic(move), next(counter), g + 1, move, path + [state]))

    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return [], nodes_expanded, nodes_generated, max_queue_size, 0, peak / 1024

# Visualization
def visualize_solution(path, title):
    fig, ax = plt.subplots()
    ax.set_title(f"{title} — Use ← / → arrows")
    im = ax.imshow(path[0], cmap="PuRd", vmin=0, vmax=8)
    ax.set_xticks([]); ax.set_yticks([])
    texts = [[ax.text(j, i, "" if path[0][i, j] == 0 else str(path[0][i, j]),
                      ha="center", va="center", fontsize=20, color="black")
              for j in range(3)] for i in range(3)]

    current_step = 0
    def update(step):
        state = path[step]
        im.set_data(state)
        for i in range(3):
            for j in range(3):
                val = state[i, j]
                texts[i][j].set_text("" if val == 0 else str(val))
        ax.set_title(f"{title} — Step {step+1}/{len(path)}")
        fig.canvas.draw_idle()

    def on_key(event):
        nonlocal current_step
        if event.key == "right" and current_step < len(path)-1:
            current_step += 1
            update(current_step)
        elif event.key == "left" and current_step > 0:
            current_step -= 1
            update(current_step)

    fig.canvas.mpl_connect("key_press_event", on_key)
    update(current_step)
    plt.show(block=False)

# Run all heuristics
heuristics = {
    "Manhattan": manhattan,
    "Misplaced Tiles": misplaced_tiles,
    "Linear Conflict": linear_conflict
}

if not is_solvable(start):
    print("Puzzle is not solvable.")
else:
    print("Puzzle is solvable. Running A* with all heuristics...\n")

    results = {}
    metrics = []

    for name, h in heuristics.items():
        print(f"--- {name} Heuristic ---")
        path, expanded, generated, max_q, elapsed, mem_kb = astar(start, h)
        results[name] = path
        metrics.append([name, len(path)-1, expanded, generated, max_q, round(elapsed, 4), round(mem_kb, 2)])
        print(f"Solution length: {len(path)-1}")
        print(f"Nodes expanded: {expanded}")
        print(f"Nodes generated: {generated}")
        print(f"Max queue size: {max_q}")
        print(f"Time elapsed: {elapsed:.4f}s")
        print(f"Peak memory: {mem_kb:.2f} KB\n")

    # Table
    fig1, ax1 = plt.subplots(figsize=(9, 2.5))
    ax1.axis('off')
    table_data = [["Heuristic", "Moves", "Expanded", "Generated", "Max Queue", "Time (s)", "Memory (KB)"]] + metrics
    table = ax1.table(cellText=table_data, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.4)
    ax1.set_title("A* 8-Puzzle Heuristic Comparison (Table)", fontweight="bold")
    plt.show(block=False)

    # Bar chart
    fig2, axs = plt.subplots(1, 4, figsize=(16, 4))
    fig2.suptitle("A* Heuristic Efficiency Comparison", fontweight="bold")

    names = [m[0] for m in metrics]
    expanded = [m[2] for m in metrics]
    generated = [m[3] for m in metrics]
    times = [m[5] for m in metrics]
    mem = [m[6] for m in metrics]

    # Use distinct colors from colormap
    colors = ["#b122dd", "#f50a64", "#4a15ea", "#7b2cbf", "#5a189a"][:len(names)]

    axs[0].bar(names, expanded, color=colors)
    axs[0].set_title("Nodes Expanded")

    axs[1].bar(names, generated, color=colors)
    axs[1].set_title("Nodes Generated")

    axs[2].bar(names, times, color=colors)
    axs[2].set_title("Execution Time (s)")

    axs[3].bar(names, mem, color=colors)
    axs[3].set_title("Peak Memory (KB)")

    for ax in axs:
        ax.set_ylabel("Value")
        ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.show(block=False)

    # Puzzle animations (all heuristics)
    for name, path in results.items():
        print(f"Visualizing solution for {name} heuristic...")
        visualize_solution(path, name)

    # Keep all figures open until manually closed
    plt.show(block=True)
