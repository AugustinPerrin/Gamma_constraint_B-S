import numpy as np
import matplotlib.pyplot as plt
import scipy.stats

# ===================================================================


# BASICS


# ===================================================================


# fonction du payoff pour le put
def g_put(x, K):
    # fonctions verctorielles
    a = K - x
    return a.clip(0)


# fonction du payoff cas 2 :
def g_2(x, K):
    a = K - 2 * np.abs(x - K)
    return a.clip(0)


def mat_D(s):
    # matrice D à utiliser dans le deuxieme terme du minmum
    N = s.size
    h = s[1] - s[0]
    D = 1 / (h * h) * np.diag(s).dot(np.eye(N, k=-1) - 2.0 * np.eye(N) + np.eye(N, k=1))
    return D


def F_q1(u, s, G, Gamma, K):
    # u = inconnue de F fonction min
    # s = grid d'espace
    D = mat_D(s)
    F1 = u - G
    F2 = Gamma - D @ u
    res = np.minimum(F1, F2)
    # conditions aux bord de la grille
    res[0] = u[0] - K
    res[-1] = u[-1]
    return res


def gradF_q1(u, s, G, Gamma):
    N = u.size
    D = mat_D(s)
    obst = (u - G) <= (Gamma - D @ u)  # True : branche obstacle
    J = np.where(obst[:, None], np.eye(N), -D)  # ligne i = e_i ou -D_i
    J[0, :] = np.eye(N)[0]
    J[-1, :] = np.eye(N)[-1]
    return J


# ===================================================================


# SOLVER


# ===================================================================


def solve_gamma_hat(payoff, K, Gamma, bar_x, N, tol=1e-8, itmax=100):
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
        Fu[0] = u[0] - G[0]  # conditions aux bords : u = G
        Fu[-1] = u[-1] - G[-1]

        if np.linalg.norm(Fu, np.inf) < tol:
            break

        obst = F1 <= F2  # True : branche obstacle
        Jac = np.where(obst[:, None], I, -D)
        Jac[0] = I[0]
        Jac[-1] = I[-1]
        u = u - np.linalg.solve(Jac, Fu)
    else:
        print("Attention : pas de convergence en", itmax, "itérations")

    # on ajoute obst pour savoir sur quelle bande de S quelles contraintes sont actives
    obst = (u - G) <= (Gamma - D @ u)
    return s, G, u, it, obst


# ===================================================================


# TO PLOT


# ===================================================================
def gamma_convexity_violations(u, s, Gamma, tol=5e-2):
    """Renvoie les points intérieurs où s * u'' dépasse Gamma de plus que tol."""
    D = mat_D(s)
    violations = (D @ u)[1:-1] > Gamma + tol
    return s[1:-1][violations]


def plot_gamma_hat(payoff, K, Gammas, bar_x, N, xlim=None, payoff_label=None):
    """Trace le payoff et ĝ pour chaque valeur de Gamma de la liste Gammas."""
    plt.figure(figsize=(9, 5))

    first = True
    for Gam in Gammas:
        s, G, u, nit, _ = solve_gamma_hat(payoff, K, Gam, bar_x, N)
        violations = gamma_convexity_violations(u, s, Gam)
        if violations.size == 0:
            print(f"Gamma = {Gam} : contrainte gamma vérifiée")
        else:
            print(
                f"Gamma = {Gam} : contrainte gamma non vérifiée "
                f"aux points s = {violations.tolist()}"
            )
        if first:  # le payoff ne se trace qu'une fois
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


def g_hat_put_analytique(s, K: float, Gamma: float):
    """Calcule la solution analytique g_hat(s) pour un put européen g(s) = max(K - s, 0)
    sous contrainte s * d^2v/ds^2 <= gamma
    """
    if Gamma <= 0:
        raise ValueError("gamma doit être strictement positif.")

    s_arr = np.asarray(s, dtype=np.float64)

    if np.any(s_arr <= 0):
        raise ValueError("s doit être strictement positif (s > 0).")

    # Seuils s1 et s2 (Section 7 du papier, avec gamma à la place de L)
    denom = Gamma * (np.exp(1.0 / Gamma) - 1.0)
    s1 = K / denom
    s2 = s1 * np.exp(1.0 / Gamma)

    # Branche hors [s1, s2] : payoff classique du put
    res = np.maximum(K - s_arr, 0.0)

    # Branche sur [s1, s2] : raccordement avec l'enveloppe concave de h(s) = (K-s)+ - gamma*s*ln(s)
    mask = (s_arr >= s1) & (s_arr <= s2)
    if np.any(mask):
        sm = s_arr[mask]
        res[mask] = (K - sm) + Gamma * (sm * np.log(sm / s1) + s1 - sm)

    # Retourne un float si l'entrée était scalaire, sinon un ndarray
    if np.ndim(s) == 0:
        return float(res)
    return res


def comparison_g_hat_put(K, Gammas, bar_x, N, tol=1e-8, itmax=100):
    """Compare les solutions numériques du put aux solutions analytiques."""
    plt.figure(figsize=(9, 5))

    results = []
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, Gamma in enumerate(Gammas):
        s, _, u, _, _ = solve_gamma_hat(g_put, K, Gamma, bar_x, N, tol=tol, itmax=itmax)

        u_analytique = np.empty_like(u)
        u_analytique[0] = K  # limite analytique en s = 0
        u_analytique[1:] = g_hat_put_analytique(s[1:], K, Gamma)

        ecart = np.abs(u - u_analytique)
        i_max = np.argmax(ecart)
        ecart_max = ecart[i_max]
        print(
            f"Gamma = {Gamma} : écart absolu maximal = {ecart_max:.6e} "
            f"au point s = {s[i_max]:.6g}"
        )

        color = colors[i % len(colors)]
        plt.plot(s, u, color=color, label=rf"Numérique, $\Gamma={Gamma}$")
        plt.plot(
            s,
            u_analytique,
            "--",
            color=color,
            label=rf"Analytique, $\Gamma={Gamma}$",
        )
        results.append((s, u, u_analytique, ecart_max))

    plt.xlabel("s")
    plt.ylabel("valeur")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()

    return results


#
# ===================================================================


# QUESTION 2


# ===================================================================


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
    Jac[0] = 0.0
    Jac[0, 0] = 1.0
    F[-1] = v[-1] - 2 * v[-2] + v[-3]
    Jac[-1] = 0.0
    Jac[-1, -3:] = [1, -2, 1]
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
        L = compute_mat_L(s, t, r, sigma, D1, D2)  # dépend de t si sigma(t, s)
        A = compute_mat_A(L, dt)
        v_old, _ = newton_step_gamma(
            v_old, A, SD2, Gamma, dt, g_hat, t, T, r, tol, itmax
        )
        V[n] = v_old

    gamma_active = (Gamma - SD2 @ V[0]) < 1e-6
    gamma_active[[0, -1]] = False
    return s, V, g_hat, gamma_active


def plot_gamma_pde(
    payoff, K, Gamma, T, r, sigma, bar_x, N, M, xlim=None, tol=1e-8, itmax=50
):
    """Trace le payoff et la solution PDE à quelques dates entre 0 et T."""
    s, V, _, _ = solve_gamma_pde(
        payoff, K, Gamma, T, r, sigma, bar_x, N, M, tol=tol, itmax=itmax
    )
    time_indices = np.unique(np.linspace(0, M, min(5, M + 1), dtype=int))
    times = np.linspace(0, T, M + 1)

    plt.figure(figsize=(9, 5))
    plt.plot(s, payoff(s, K), "k--", label="payoff $g$")
    for i in time_indices:
        if i == M:
            label = rf"$v(T,s)=\hat g(s)$"
        else:
            label = rf"$v(t,s),\ t={times[i]:.3g}$"
        plt.plot(s, V[i], label=label)

    plt.axvline(K, color="gray", lw=0.5, label="K")
    if xlim is not None:
        plt.xlim(xlim)
    plt.xlabel("s")
    plt.ylabel("valeur")
    plt.title(rf"Solution Black-Scholes avec contrainte $\Gamma={Gamma}$")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()


def plot_actif_ghat(s, obst, K=None):
    plt.figure(figsize=(9, 1.5))
    plt.fill_between(
        s, 0, 1, where=obst, color="tab:blue", alpha=0.5, label=r"$\hat g = g$"
    )
    plt.fill_between(
        s,
        0,
        1,
        where=~obst,
        color="tab:orange",
        alpha=0.5,
        label=r"$s\hat g'' = \Gamma$",
    )
    if K is not None:
        plt.axvline(K, color="k", lw=0.5)
    plt.yticks([])
    plt.xlabel("s")
    plt.legend(ncol=2)
    plt.show()


# ===================================================================


# QUESTION 3 : Comparaison option européenne sans contrainte


# ===================================================================


def mat_A_prime(sigma, r, x):

    N = x.size
    h = x[1]  # -x[0]

    A1 = (
        -1
        / (2.0 * h * h)
        * np.diag(np.power(sigma * x, 2)).dot(
            np.eye(N, k=-1) - 2.0 * np.eye(N) + np.eye(N, k=1)
        )
    )
    A2 = -1 / h * np.diag(r * x).dot(-np.eye(N) + np.eye(N, k=1))
    A3 = r * np.eye(N)

    return A1 + A2 + A3


def solve_euler_implicite(g, K, T, r, sigma, bar_x, N, J):

    k = T / J
    A_prime = mat_A_prime(sigma, r, bar_x)
    B = np.eye(N) + k * A_prime

    s = np.linspace(0, bar_x, N)
    U0 = g(s, K)
    Uij = []
    Uj = U0
    for j in range(J):
        erreur = []
        t = j * K
        Uj = np.linalg.solve(B, Uj)
        Uij.append(Uj)

    return Uij


def bs_call(s, K_tilde: float, tau: float, r: float, sigma: float):
    if tau <= 0:
        return np.maximum(s - K_tilde, 0.0)
    d1 = (np.log(s / K_tilde) + (r + 0.5 * sigma**2) * tau) / (sigma * np.sqrt(tau))
    d2 = d1 - sigma * np.sqrt(tau)
    return s * scipy.stats.norm.cdf(d1) - K_tilde * np.exp(
        -r * tau
    ) * scipy.stats.norm.cdf(d2)


def bs_put(s, K: float, tau: float, r: float, sigma: float):
    s_arr = np.asarray(s, dtype=np.float64)

    if tau <= 0.0:
        res = np.maximum(K - s_arr, 0.0)
    else:
        sqrt_tau = np.sqrt(tau)
        d1 = (np.log(s_arr / K) + (r + 0.5 * sigma**2) * tau) / (sigma * sqrt_tau)
        d2 = d1 - sigma * sqrt_tau
        res = K * np.exp(-r * tau) * scipy.stats.norm.cdf(
            -d2
        ) - s_arr * scipy.stats.norm.cdf(-d1)

    if np.ndim(s) == 0:
        return float(res)
    return res


def bs_g2_analytique(s, K: float, tau: float, r: float, sigma: float):
    """Prix Black-Scholes sans contrainte pour g_2(s) = max(K - 2*|s - K|, 0)."""
    return (
        2.0 * bs_call(s, 0.5 * K, tau, r, sigma)
        - 4.0 * bs_call(s, K, tau, r, sigma)
        + 2.0 * bs_call(s, 1.5 * K, tau, r, sigma)
    )


# ===================================================================


# QUESTION 4 : Approche de leland

# ===================================================================


from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# ===================================================================
# LELAND : MATRICES
# ===================================================================


def mat_A_leland(sigma, r, x, Le, theta):
    """Opérateur -1/2 sigma^2 (1+Le*theta) s^2 v_ss - r s v_s + r v  (theta = +1 ou -1)."""
    N = x.size
    h = x[1] - x[0]
    coef = (1.0 + Le * theta) * np.power(sigma * x, 2)
    A1 = (
        -1
        / (2.0 * h * h)
        * np.diag(coef).dot(np.eye(N, k=-1) - 2.0 * np.eye(N) + np.eye(N, k=1))
    )
    A2 = -1 / h * np.diag(r * x).dot(-np.eye(N) + np.eye(N, k=1))
    A3 = r * np.eye(N)
    return A1 + A2 + A3


# ===================================================================
# LELAND : SOLVER (Howard sur les 3 branches)
# ===================================================================


def step_howard(v_next, v0, A_plus, A_minus, D, Gamma, left, right, itmax=100):
    """Un pas de temps : résout min(A_plus v - v_next, A_minus v - v_next, Gamma - D v) = 0.
    A_plus, A_minus sont déjà I + k*A_theta. Retourne v et le vecteur des branches actives c.
    """
    N = v_next.size
    I = np.eye(N)
    v = v0.copy()
    c = None
    for it in range(itmax):
        R = np.vstack([A_plus @ v - v_next, A_minus @ v - v_next, Gamma - D @ v])
        c_new = np.argmin(R, axis=0)  # 0 : sigma_+, 1 : sigma_-, 2 : Gamma
        if c is not None and np.array_equal(c_new, c):
            break
        c = c_new
        Jac = np.where(
            (c == 0)[:, None], A_plus, np.where((c == 1)[:, None], A_minus, -D)
        )
        rhs = np.where(c == 2, -Gamma, v_next)
        Jac[0], Jac[-1] = I[0], I[-1]  # conditions aux bords
        rhs[0], rhs[-1] = left, right
        v = np.linalg.solve(Jac, rhs)
    return v, c


def solve_leland(payoff, K, Gamma, Le, sigma, r, T, bar_x, N, J):
    """Résout (5.1) avec terme de Leland. Retourne s, g_hat, v(t=0), et C[m, i] (branche active)."""
    assert Le < 1, "Il faut Le < 1"
    s, G, g_hat, _, _ = solve_gamma_hat(
        payoff, K, Gamma, bar_x, N
    )  # condition terminale
    k = T / J
    D = mat_D(s)
    I = np.eye(N)
    A_plus = I + k * mat_A_leland(sigma, r, s, Le, +1)
    A_minus = I + k * mat_A_leland(sigma, r, s, Le, -1)

    v = g_hat.copy()
    C = np.zeros((J + 1, N), dtype=int)
    for m in range(1, J + 1):  # on remonte de T vers 0 : t = T - m*k
        disc = np.exp(-r * m * k)  # bords : valeurs terminales actualisées
        v, c = step_howard(
            v, v, A_plus, A_minus, D, Gamma, g_hat[0] * disc, g_hat[-1] * disc
        )
        c[0], c[-1] = c[1], c[-2]  # noeuds de bord : pas de branche réelle
        C[m] = c
    C[0] = C[1]
    return s, g_hat, v, C


# ===================================================================
# LELAND : PLOT
# ===================================================================


def plot_regions(C, s, T):
    """C[m, i] de solve_leland ; la ligne m correspond à t = T - m*k."""
    J = C.shape[0] - 1
    t = np.linspace(0, T, J + 1)
    cmap = ListedColormap(["tab:blue", "tab:green", "tab:red"])
    plt.figure(figsize=(9, 5))
    plt.pcolormesh(s, t, C[::-1], cmap=cmap, vmin=-0.5, vmax=2.5, shading="auto")
    plt.xlabel("s")
    plt.ylabel("t")
    plt.legend(
        handles=[
            Patch(color="tab:blue", label=r"$\sigma_+$"),
            Patch(color="tab:green", label=r"$\sigma_-$"),
            Patch(color="tab:red", label=r"contrainte $\Gamma$"),
        ],
        loc="upper right",
    )
    plt.show()
