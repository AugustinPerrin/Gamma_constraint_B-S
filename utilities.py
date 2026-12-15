import numpy as np 
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.linalg import solve_banded
from matplotlib.lines import Line2D #pour plot le strike sur le plan des regions contraintes

import warnings



#===================================================================


#BASICS


#===================================================================

# fonction du payoff pour le put 
def payoff_put(x, K):
    #fonctions verctorielles
    a = K - x
    return a.clip(0)

# fonction du payoff cas 2 : 
def payoff_tent(x, K) : 
    a = K - 2*np.abs(x - K)
    return a.clip(0)


def mat_D(s):
    #matrice D à utiliser dans le deuxieme terme du minmum
    N = s.size
    h = s[1] - s[0]
    D = 1 / (h*h) * np.diag(s).dot(
        np.eye(N, k=-1) - 2. * np.eye(N) + np.eye(N, k=1))
    return D


def F_q1(u, s, G, Gamma, K):
    #u = inconnue de F fonction min
    #s = grid d'espace
    D = mat_D(s)
    F1 = u - G
    F2 = Gamma - D @ u               
    res = np.minimum(F1, F2)
    #conditions aux bord de la grille 
    res[0]  = u[0] - K            
    res[-1] = u[-1]                    
    return res

def gradF_q1(u, s, G, Gamma):
    N = u.size
    D = mat_D(s)
    obst = (u - G) <= (Gamma - D @ u)     # True : branche obstacle
    J = np.where(obst[:, None], np.eye(N), -D)   # ligne i = e_i ou -D_i
    J[0, :]  = np.eye(N)[0]
    J[-1, :] = np.eye(N)[-1]
    return J

#===================================================================


# SOLVER


#===================================================================


def solve_gamma_hat(payoff, K, Gamma, bar_x, N, tol=1e-8, itmax=None):
    if itmax is None : 
        itmax = 2*N
    """Plus petite fonction Gamma-concave majorant le payoff.
    Retourne la grille s, le payoff G, la solution u et le nb d'itérations."""
    s = np.linspace(0, bar_x, N)
    G = payoff(s, K)
    D = mat_D(s)
    I = np.eye(N)
    u = G.copy()

    for it in range(itmax):
        F1 = u - G
        F2 = Gamma - D @ u
        Fu = np.minimum(F1, F2)
        Fu[0]  = u[0]  - G[0]           # conditions aux bords : u = G
        Fu[-1] = u[-1] - G[-1]

        if np.linalg.norm(Fu, np.inf) < tol:
            break

        obst = F1 <= F2                 # True : branche obstacle
        Jac = np.where(obst[:, None], I, -D)
        Jac[0]  = I[0]
        Jac[-1] = I[-1]
        u = u - np.linalg.solve(Jac, Fu)
    else:
        print("Attention : pas de convergence en", itmax, "itérations")

    #on ajoute obst pour savoir sur quelle bande de S quelles contraintes sont actives
    obst = (u - G) <= (Gamma - D @ u)
    return s, G, u, it, obst


#===================================================================


# Plotting


#===================================================================

def plot_gamma_concave_payoff(payoff_func, K, gamma_list, bar_x, N, xlim=None, payoff_label=None, title=None, filename=None):
    """ Trace le payoff et ĝ pour chaque valeur de gamma de gamma_list. """

    plt.figure(figsize=(9, 5))

    for gamma in gamma_list:
        x_discr, payoff, sol, _, _ = solve_gamma_hat(payoff_func, K, gamma, bar_x, N, tol=1e-8, itmax=(N+3))
        plt.plot(x_discr, sol, label=rf"$\hat g$, $\Gamma$ = {gamma}")

    plt.plot(x_discr, payoff, "--", label=payoff_label or "payoff $g$", color="black")

    plt.axvline(K, color="gray", lw=0.5, label=f"K={K}")
    if xlim is not None:
        plt.xlim(xlim)

    if title is not None:
        plt.title(title)
    plt.xlabel("s")
    plt.ylabel("valeur")
    plt.legend()
    plt.grid(alpha=0.3)
    if filename is not None:
        plt.savefig(filename)
    plt.show()


def plot_gamma_hat(payoff, K, Gammas, bar_x, N, xlim=None, payoff_label=None):
    """Trace le payoff et ĝ pour chaque valeur de Gamma de la liste Gammas."""
    plt.figure(figsize=(9, 5))

    first = True
    for Gam in Gammas:
        s, G, u, nit, _  = solve_gamma_hat(payoff, K, Gam, bar_x, N)
        if first:                                   # le payoff ne se trace qu'une fois
            plt.plot(s, G, "k--", label=payoff_label or "payoff $g$")
            first = False
        plt.plot(s, u, label=rf"$\hat g$, $\Gamma$ = {Gam}")

    plt.axvline(K, color="gray", lw=0.5, label="K")
    if xlim is not None:
        plt.xlim(xlim)
    plt.xlabel("s")
    plt.ylabel("valeur")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()


#===================================================================


# QUESTION 2 


#===================================================================



def compute_mat_D1(s):
    """Dérivée première centrée (grille uniforme). Lignes de bord laissées à 0."""
    N, ds = len(s), s[1] - s[0]
    D1 = np.zeros((N, N))
    i = np.arange(1, N - 1)
    D1[i, i - 1] = -1 / (2 * ds)
    D1[i, i + 1] = 1 / (2 * ds)
    return D1


def compute_mat_D2(s):
    """Dérivée seconde centrée (grille uniforme). Lignes de bord laissées à 0."""
    N, ds = len(s), s[1] - s[0]
    D2 = np.zeros((N, N))
    i = np.arange(1, N - 1)
    D2[i, i - 1] = 1 / ds**2
    D2[i, i] = -2 / ds**2
    D2[i, i + 1] = 1 / ds**2
    return D2


def compute_mat_gamma(s, D2=None):
    """Opérateur s * v_ss (Gamma de la contrainte)."""
    D2 = compute_mat_D2(s) if D2 is None else D2
    return np.diag(s) @ D2


def compute_mat_L(s, t, r, sigma, D1, D2):
    """Opérateur spatial de Black-Scholes : L v = -1/2 sigma^2 s^2 v_ss - r s v_s + r v."""
    N = len(s)
    sig = sigma(t, s) if callable(sigma) else sigma * np.ones(N)
    return -0.5 * np.diag(sig**2 * s**2) @ D2 - r * np.diag(s) @ D1 + r * np.eye(N)


def compute_mat_A(L, dt):
    """Matrice du schéma implicite : F1(v) = A v - v_old/dt, avec A = I/dt + L."""
    return np.eye(L.shape[0]) / dt + L


def apply_boundary_conditions(F, Jac, v, g_hat, t, T, r):
    """Impose les CL dans le résidu F et le jacobien Jac (modifiés en place).
    Gauche : Dirichlet v(t,0) = g_hat(0) e^{-r(T-t)} ; droite : v_ss = 0."""
    N = len(v)
    F[0] = v[0] - g_hat[0] * np.exp(-r * (T - t))
    Jac[0] = 0.0; Jac[0, 0] = 1.0
    F[-1] = v[-1] - 2 * v[-2] + v[-3]
    Jac[-1] = 0.0; Jac[-1, -3:] = [1, -2, 1]
    return F, Jac


def newton_step_gamma(v_old, A, SD2, Gamma, dt, g_hat, t, T, r, tol=1e-8, itmax=50):
    """Newton semi-lisse pour un pas de temps : min(F1, F2) = 0."""
    v = v_old.copy()
    for it in range(itmax):
        F1 = A @ v - v_old / dt
        F2 = Gamma - SD2 @ v
        F = np.minimum(F1, F2)
        Jac = np.where((F1 <= F2)[:, None], A, -SD2)
        F, Jac = apply_boundary_conditions(F, Jac, v, g_hat, t, T, r)
        if np.linalg.norm(F, np.inf) < tol:
            return v, it
        v = v - np.linalg.solve(Jac, F)
    print(f"Attention : pas de convergence en {itmax} itérations (t={t:.4f})")
    return v, itmax


def solve_gamma_pde(payoff, K, Gamma, T, r, sigma, bar_x, N, M, tol=1e-8, itmax=50):
    """Résout min{-v_t - 1/2 sigma^2 s^2 v_ss - r s v_s + r v, Gamma - s v_ss} = 0,
    v(T,s) = g_hat(s). Retourne s, V (M+1, N), g_hat, masque contrainte active à t=0."""
    s, G, g_hat, _, _ = solve_gamma_hat(payoff, K, Gamma, bar_x, N, tol=tol)
    dt = T / M

    # matrices indépendantes du temps
    D1, D2 = compute_mat_D1(s), compute_mat_D2(s)
    SD2 = compute_mat_gamma(s, D2)

    V = np.empty((M + 1, N))
    V[M] = g_hat
    v_old = g_hat.copy()

    for n in range(M - 1, -1, -1):
        t = n * dt
        L = compute_mat_L(s, t, r, sigma, D1, D2)   # dépend de t si sigma(t, s)
        A = compute_mat_A(L, dt)
        v_old, _ = newton_step_gamma(v_old, A, SD2, Gamma, dt, g_hat, t, T, r, tol, itmax)
        V[n] = v_old

    gamma_active = (Gamma - SD2 @ V[0]) < 1e-6
    gamma_active[[0, -1]] = False
    return s, V, g_hat, gamma_active



def plot_actif_ghat(s, obst, K=None, ax=None, offset=0.0, height=0.6, show_legend=True):
    """Bande des contraintes actives.
    offset/height permettent d'empiler plusieurs Gamma dans la meme figure."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 1.5))
        fig.tight_layout()
    ax.fill_between(s, offset, offset + height, where=obst,  color="tab:blue",
                    alpha=0.6, label=r"$\hat g = g$")
    ax.fill_between(s, offset, offset + height, where=~obst, color="tab:orange",
                    alpha=0.6, label=r"$s\,\hat g'' = \Gamma$")
    if K is not None:
        ax.axvline(K, color="k", lw=0.5, label=r"$s = K$")
    ax.set_yticks([]); ax.set_xlabel("s")
    if show_legend:
        ax.legend(ncol=3, loc="upper right", fontsize=12)

#===================================================================


#QUESTION 4 : Approche de leland

#===================================================================


from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch


#===================================================================
# LELAND : MATRICES
#===================================================================

def mat_A_leland(sigma, r, x, Le, theta):
    """Opérateur -1/2 sigma^2 (1+Le*theta) s^2 v_ss - r s v_s + r v  (theta = +1 ou -1)."""
    N = x.size
    h = x[1] - x[0]
    coef = (1.0 + Le * theta) * np.power(sigma * x, 2)
    A1 = - 1 / (2.*h*h) * np.diag(coef).dot(np.eye(N, k=-1) - 2.*np.eye(N) + np.eye(N, k=1))
    A2 = - 1 / h * np.diag(r*x).dot(-np.eye(N) + np.eye(N, k=1))
    A3 = r * np.eye(N)
    return A1 + A2 + A3

#===================================================================
# LELAND : SOLVER (Howard sur les 3 branches)
#===================================================================

"""def step_howard(v_next, v0, A_plus, A_minus, D, Gamma, left, right, itmax=100):
    #Un pas de temps : résout min(A_plus v - v_next, A_minus v - v_next, Gamma - D v) = 0.
    #A_plus, A_minus sont déjà I + k*A_theta. Retourne v et le vecteur des branches actives c.
    N = v_next.size
    I = np.eye(N)
    v = v0.copy()
    c = None
    for it in range(itmax):
        R = np.vstack([A_plus @ v - v_next,
                       A_minus @ v - v_next,
                       Gamma - D @ v])
        c_new = np.argmin(R, axis=0)            # 0 : sigma_+, 1 : sigma_-, 2 : Gamma
        if c is not None and np.array_equal(c_new, c):
            break
        c = c_new
        Jac = np.where((c == 0)[:, None], A_plus,
              np.where((c == 1)[:, None], A_minus, -D))
        rhs = np.where(c == 2, -Gamma, v_next)
        Jac[0], Jac[-1] = I[0], I[-1]           # conditions aux bords
        rhs[0], rhs[-1] = left, right
        v = np.linalg.solve(Jac, rhs)
    return v, c"""



def step_howard(v_next, v0, A_plus, A_minus, D, Gamma,
                left, right, itmax=None):
    
    N = v_next.size
    v = v0.copy()
    c = None
    if itmax is None: 
        itmax = 3*N

    # Extraction des trois diagonales de chaque matrice
    matrices = [A_plus, A_minus, -D]

    diagonals = []
    for M in matrices:
        diagonals.append((
            np.diag(M, -1),  # sous-diagonale
            np.diag(M),      # diagonale principale
            np.diag(M, 1)    # sur-diagonale
        ))

    for it in range(itmax):

        R_plus = A_plus @ v - v_next
        R_minus = A_minus @ v - v_next
        R_gamma = Gamma - D @ v

        c_new = np.argmin(
            np.column_stack([R_plus, R_minus, R_gamma]),
            axis=1
        )

        if c is not None and np.array_equal(c_new, c):
            return v, c, it

        c = c_new

        # Construction directe de la matrice tridiagonale
        lower = np.zeros(N - 1)
        diag = np.zeros(N)
        upper = np.zeros(N - 1)

        for j in range(3):
            mask = (c == j)
            low_j, diag_j, up_j = diagonals[j]

            diag[mask] = diag_j[mask]

            # Les sous/sur-diagonales sont indexées par ligne
            if j == 0:
                pass

        # Sélection des coefficients ligne par ligne
        diag = np.choose(c, [
            diagonals[0][1],
            diagonals[1][1],
            diagonals[2][1]
        ])

        upper = np.choose(c[:-1], [
            diagonals[0][2],
            diagonals[1][2],
            diagonals[2][2]
        ])

        lower = np.choose(c[1:], [
            diagonals[0][0],
            diagonals[1][0],
            diagonals[2][0]
        ])

        # Conditions aux bords : lignes identité
        diag[0] = 1.
        diag[-1] = 1.
        upper[0] = 0.
        lower[-1] = 0.

        rhs = np.where(c == 2, -Gamma, v_next).copy()
        rhs[0] = left
        rhs[-1] = right

        # Format demandé par solve_banded
        ab = np.zeros((3, N))
        ab[0, 1:] = upper
        ab[1, :] = diag
        ab[2, :-1] = lower

        v = solve_banded((1, 1), ab, rhs)

    warnings.warn("Howard : pas de convergence"); return v, c, itmax






def solve_leland(payoff, K, Gamma, Le, sigma, r, T, bar_x, N, J):
    """Résout (5.1) avec terme de Leland. Retourne s, g_hat, v(t=0), et C[m, i] (branche active)."""
    assert Le < 1, "Il faut Le < 1"
    s, G, g_hat, _, _ = solve_gamma_hat(payoff, K, Gamma, bar_x, N)   # condition terminale
    k = T / J
    D = mat_D(s)
    I = np.eye(N)
    A_plus  = I + k * mat_A_leland(sigma, r, s, Le, +1)
    A_minus = I + k * mat_A_leland(sigma, r, s, Le, -1)

    v = g_hat.copy()
    C = np.zeros((J + 1, N), dtype=int)

    n_iter = np.zeros(J + 1, dtype=int)     #pour stocker les convergences
    for m in range(1, J + 1):                    # on remonte de T vers 0 : t = T - m*k
        disc = np.exp(-r * m * k)                # bords : valeurs terminales actualisées
        v, c, n_iter[m] = step_howard(v, v, A_plus, A_minus, D, Gamma, g_hat[0]*disc, g_hat[-1]*disc)
        c[0], c[-1] = c[1], c[-2]                # noeuds de bord : pas de branche réelle
        C[m] = c
    C[0] = C[1]
    return s, g_hat, v, C, n_iter

#===================================================================
# LELAND : PLOT
#===================================================================
def plot_regions(C, s, T, K=None, path = None):
    """Affiche les régions actives et éventuellement le strike K."""

    J = C.shape[0] - 1
    t = np.linspace(0, T, J + 1)

    cmap = ListedColormap(["tab:blue", "tab:green", "tab:red"])

    plt.figure(figsize=(9, 5))
    plt.pcolormesh(
        s, t, C[::-1],
        cmap=cmap,
        vmin=-0.5,
        vmax=2.5,
        shading="auto"
    )

    # Affichage du strike uniquement si K est renseigné
    if K is not None:
        plt.axvline(
            x=K,
            color="black",
            linestyle="--",
            linewidth=1.5,
            label=f"Strike K = {K}"
        )

    plt.xlabel("s")
    plt.ylabel("t")

    handles = [
        Patch(color="tab:blue", label=r"$\sigma_+$"),
        Patch(color="tab:green", label=r"$\sigma_-$"),
        Patch(color="tab:red", label=r"Contrainte $\Gamma$")
    ]

    if K is not None:
        handles.append(
            Line2D([0], [0], color="black", linestyle="--",
                   linewidth=1.5, label=f"Strike K = {K}")
        )

    plt.legend(handles=handles, loc="upper right")
    plt.title("Régions actives - Modèle de Leland")
    if path is not None : 
        plt.savefig(path)
    plt.show()



#===================================================================
# Q3 : comparaison entre Put classique et Put avec contrainte gamma
#===================================================================

def bs_put(S, tau, K, r, sigma):
    """
        Prix du put europeen Black-Scholes, forme fermee, vectorise.
        tau = maturite restante T - t. Gerre S = 0 et tau = 0.
    """

    S, tau = np.broadcast_arrays(np.asarray(S, float), np.asarray(tau, float))
    sq = sigma * np.sqrt(np.maximum(tau, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * tau) / sq
        d2 = d1 - sq
    ok = (tau > 0) & (S > 0)
    prix = np.where(ok,
        K * np.exp(-r * tau) * norm.cdf(-d2) - S * norm.cdf(-d1),
        np.where(tau > 0,
        K * np.exp(-r * tau), # S = 0
        np.maximum(K - S, 0.0))) # tau = 0 : payoff
    return prix

def bs_put_delta(S, tau, K, r, sigma):
    """Delta du put europeen, forme fermee, vectorise."""
    S, tau = np.broadcast_arrays(np.asarray(S, float), np.asarray(tau, float))
    sq = sigma * np.sqrt(np.maximum(tau, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * tau) / sq
    ok = (tau > 0) & (S > 0)
    delta = np.where(ok, norm.cdf(d1) - 1.0,
        np.where(S < K, -1.0, 0.0)) # conventions tau = 0
    return delta

def hedge_pnl(price, delta, ts, S_path, payoff, K, r, terminal=None, initial=None):
    """
        P&L actualise du vendeur delta-couvert a chaque date ts.

        price(t, S), delta(t, S) : donctions (formule fermee BS ou interpolation
        du PDE contraint). La richesse W est initiee avec la prime du modele
        (ou avec `initial` si fourni). Par defaut, l'obligation finale est le
        payoff g ; passer `terminal=S -> valeur` pour comparer a autre chose.
    """
    M = len(ts) - 1
    dt = ts[1] - ts[0]
    disc = np.exp(-r * ts)
    W = float(price(0.0, S_path[0])) if initial is None else float(initial)
    pnl = np.empty(M + 1)
    pnl[0] = 0.0
    for m in range(M):
        d = float(delta(ts[m], S_path[m]))
        cash = W - d * S_path[m]
        W = cash * np.exp(r * dt) + d * S_path[m + 1]
        pnl[m + 1] = (W - float(price(ts[m + 1], S_path[m + 1]))) * disc[m + 1]
    pay_T = payoff(S_path[M], K) if terminal is None else float(terminal(S_path[M]))
    pnl[M] = (W - pay_T) * disc[M]
    return pnl

def grid_delta(v, s):
    """Delta sur la grille : derivee centree, recopie aux bords.
    v = tranche V[m] des prix a une date donnee, s = grille spatiale."""
    d = np.empty_like(v)
    d[1:-1] = (v[2:] - v[:-2]) / (s[2:] - s[:-2])
    d[0], d[-1] = d[1], d[-2]
    return d