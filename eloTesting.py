
import math
from statistics import mean, pstdev

# Constants
Q = math.log(10) / 400.0  # Not used in Glicko-2 formulas below but kept for reference
TAU = 0.5                 # system constant (tuneable, typical 0.3-1.2)
EPSILON = 1e-6
SCALE = 173.7178          # conversion factor between Glicko-2 internal and human scale

# Alpha coefficients (tune these)
ALPHA_W = 0.08   # influence of weight (z-score multiplier)
ALPHA_H = 0.06   # influence of height (z-score multiplier)

# Indonesian population approx (adults)
IDN_MEAN_WEIGHT_KG = 63.6   # rata-rata berat Indonesia :contentReference[oaicite:0]{index=0}
IDN_STD_WEIGHT_KG  = 10.0   # asumsi sebaran berat (perkiraan wajar)
IDN_MEAN_HEIGHT_CM = 166.0  # rata-rata tinggi Indonesia ~1.66 m :contentReference[oaicite:1]{index=1}
IDN_STD_HEIGHT_CM  = 7.0    # asumsi sebaran tinggi (perkiraan wajar)

# Helpers: convert rating/RD to internal mu,phi
def to_internal(R, RD):
    mu = (R - 1500.0) / SCALE
    phi = RD / SCALE
    return mu, phi

def to_human(mu, phi):
    R = mu * SCALE + 1500.0
    RD = phi * SCALE
    return R, RD

def g(phi):
    return 1.0 / math.sqrt(1.0 + (3.0 * phi * phi) / (math.pi * math.pi))

def E(mu_i_adj, mu_j_adj, phi_j):
    return 1.0 / (1.0 + math.exp(-g(phi_j) * (mu_i_adj - mu_j_adj)))

def biometric_bias(weight, height, weight_mean, weight_std, height_mean, height_std,
                    alpha_w=ALPHA_W, alpha_h=ALPHA_H):
    # if std is zero (all same), avoid division by zero
    z_w = (weight - weight_mean) / (weight_std if weight_std > 0 else 1.0)
    z_h = (height - height_mean) / (height_std if height_std > 0 else 1.0)
    return alpha_w * z_w + alpha_h * z_h

# Main update function for a single player over one rating period.
# opponents: list of dicts with keys: 'R', 'RD', 'score', 'weight', 'height', 'w_mean','w_std','h_mean','h_std'
def glicko2_update(
    player_R, player_RD, player_sigma, player_weight, player_height,
    opponents,
    tau=TAU,
    alpha_w=ALPHA_W,
    alpha_h=ALPHA_H,
    k_factor=3.0,        # pengali besarnya perubahan rating
    clamp_min=1.0,       # minimum perubahan rating (jika tidak nol)
    clamp_max=50.0,      # maksimum perubahan rating
    debug=False          # kalau True, print alasan perubahan rating
    ):
    """
    opponents: list of { 'R':, 'RD':, 'score':, 'weight':, 'height':, 'w_mean':, 'w_std':, 'h_mean':, 'h_std': }
    score = 1 (win), 0 (loss), 0.5 (draw)
    Returns: (new_R, new_RD, new_sigma)
    """
    # Convert player to internal
    mu, phi = to_internal(player_R, player_RD)

    # compute player's bias (use the population stats passed for player's features)
    # if you prefer global population stats, pass them in for player's w_mean/w_std etc.
    # Here we assume you pass same population stats for opponents too (or global ones).
    # For opponent bias, we'll compute their own biases similarly.
    # If you want no bias applied to opponents, set their mean/std to None and treat accordingly.
    # For now assume stats exist.
    # compute player bias
    # (if no stats provided, you must compute them externally)
    # NOTE: for simplicity we assume weight/height stats are consistent across opponents entries (pass same values).
    # Use the first opponent's stats as global if needed:
    if len(opponents) > 0:
        # get population stats from the first opponent entry if present
        global_w_mean = opponents[0].get('w_mean')
        global_w_std  = opponents[0].get('w_std')
        global_h_mean = opponents[0].get('h_mean')
        global_h_std  = opponents[0].get('h_std')
    else:
        global_w_mean = None

    if global_w_mean is None:
        raise ValueError("You must provide population means/stds for weight/height in opponent entries.")

    b_i = biometric_bias(player_weight, player_height,
                         global_w_mean, global_w_std, global_h_mean, global_h_std,
                         alpha_w=alpha_w, alpha_h=alpha_h)
    mu_i_adj = mu + b_i

    # If no opponents -> rating period with no games: only RD increases due to volatility
    if len(opponents) == 0:
        # phi_star = sqrt(phi^2 + sigma^2)
        phi_star = math.sqrt(phi * phi + player_sigma * player_sigma)
        new_mu = mu
        new_phi = phi_star
        new_sigma = player_sigma
        return to_human(new_mu, new_phi) + (new_sigma,)

    # Precompute sums
    v_inv = 0.0
    sum_term = 0.0
    E_list = []
    g_list = []
    for opp in opponents:
        mu_j, phi_j = to_internal(opp['R'], opp['RD'])
        # compute opponent bias using same population stats - this means both player's and opponent's biometric offsets are used
        b_j = biometric_bias(opp['weight'], opp['height'],
                             opp['w_mean'], opp['w_std'], opp['h_mean'], opp['h_std'],
                             alpha_w=alpha_w, alpha_h=alpha_h)
        mu_j_adj = mu_j + b_j

        gj = g(phi_j)
        Ej = E(mu_i_adj, mu_j_adj, phi_j)
        g_list.append(gj)
        E_list.append(Ej)
        v_inv += (gj * gj) * Ej * (1.0 - Ej)
        sum_term += gj * (opp['score'] - Ej)

    if v_inv == 0:
        # numeric guard
        v = float('inf')
    else:
        v = 1.0 / v_inv

    Delta = v * sum_term

    # --- volatility update (iterative) ---
    a = math.log(player_sigma * player_sigma)
    # initial bracket
    A = a
    # choose B
    if Delta * Delta > (phi * phi + v):
        B = math.log(Delta * Delta - phi * phi - v)
    else:
        k = 1
        while True:
            B = a - k * abs(tau)
            # compute f(B) and break if sign differs from f(A)
            # but we will compute f later in root-finding loop
            # ensure we don't loop forever
            if k > 100:
                break
            k += 1

    def f(x):
        ex = math.exp(x)
        num = ex * (Delta * Delta - phi * phi - v - ex)
        den = 2.0 * (phi * phi + v + ex) * (phi * phi + v + ex)
        return (num / den) - ((x - a) / (tau * tau))

    # Use the algorithm from the paper to find root of f(x)=0
    fA = f(A)
    fB = f(B)
    # Ensure we have bracket with opposite signs; if not widen B
    iter_count = 0
    while fA * fB > 0 and iter_count < 100:
        # widen the bracket
        if fA < 0:
            B = B + 2 ** iter_count
        else:
            B = B - 2 ** iter_count
        fB = f(B)
        iter_count += 1

    # now use the Illinois-ish or Brent-ish style iteration (the paper uses a modified Newton)
    # We'll use a safe iterative step (binary-like + Newton) for stability
    # Start at A
    x = A
    fx = fA
    for _ in range(100):
        # midpoint
        C = x - fx * (x - B) / (fx - fB) if (fx - fB) != 0 else (x + B) / 2.0
        fC = f(C)
        # shrink bracket
        if fC * fB < 0:
            x = C
            fx = fC
            A = x
            fA = fx
        else:
            B = C
            fB = fC
        if abs(fx) < EPSILON:
            break
    x_opt = x
    new_sigma = math.exp(x_opt / 2.0)

    # --- end volatility update ---

    # update phi*
    phi_star = math.sqrt(phi * phi + new_sigma * new_sigma)
    # new phi
    new_phi = 1.0 / math.sqrt((1.0 / (phi_star * phi_star)) + (1.0 / v))
    # new mu
    # new mu
    new_mu = mu + (new_phi * new_phi) * sum_term

    # back to human scale (base, sebelum scaling & clamp)
    base_R, base_RD = to_human(new_mu, new_phi)

    # hitung delta rating asli dari Glicko-2
    raw_delta_R = base_R - player_R

    # terapkan faktor pengali biar efek rating per game lebih besar
    delta_R = raw_delta_R * k_factor

    # clamp supaya delta selalu di antara [-clamp_max, -clamp_min] U [clamp_min, clamp_max]
    if delta_R > 0:
        if delta_R < clamp_min:
            delta_R = clamp_min
        elif delta_R > clamp_max:
            delta_R = clamp_max
    elif delta_R < 0:
        if delta_R > -clamp_min:
            delta_R = -clamp_min
        elif delta_R < -clamp_max:
            delta_R = -clamp_max
    # kalau delta_R == 0, biarkan 0

    final_R = player_R + delta_R
    final_RD = base_RD  # RD tetap pakai hasil Glicko-2

    # optional debug: jelaskan kenapa perubahan segini
    if debug and len(opponents) > 0:
        print("\n[DEBUG] Rating change explanation")
        print(f"K_factor       : {k_factor}")
        print(f"  Old rating     : {player_R:.4f}")
        print(f"  Base new rating: {base_R:.4f}")
        print(f"  Raw delta      : {raw_delta_R:.4f}")
        print(f"  After k_factor : {raw_delta_R * k_factor:.4f}")
        print(f"  Final delta    : {delta_R:.4f}")
        print(f"  Final rating   : {final_R:.4f}")
        # jelaskan lawan satu per satu
        for idx, opp in enumerate(opponents):
            mu_j, phi_j = to_internal(opp['R'], opp['RD'])
            b_j = biometric_bias(
                opp['weight'], opp['height'],
                opp['w_mean'], opp['w_std'],
                opp['h_mean'], opp['h_std'],
                alpha_w=alpha_w, alpha_h=alpha_h
            )
            mu_j_adj = mu_j + b_j
            gj = g(phi_j)
            Ej = E(mu_i_adj, mu_j_adj, phi_j)
            print(f"  Opponent {idx+1}:")
            print(f"    opp_R    = {opp['R']}, opp_RD = {opp['RD']}")
            print(f"    expected = {Ej:.4f}, actual = {opp['score']:.4f}, diff = {opp['score'] - Ej:.4f}")

    return final_R, final_RD, new_sigma

# Helper function to input player data
# Helper function to input player data
def input_player(prefix="Player"):
    print(f"\n--- Input data for {prefix} ---")
    R = float(input("Rating (R): "))
    RD = float(input("Rating Deviation (RD): "))
    score = float(input("Score vs opponent (1=win, 0=loss, 0.5=draw): "))
    weight = float(input("Weight (kg): "))
    height = float(input("Height (cm): "))
    
    # Use Indonesian population defaults
    w_mean = IDN_MEAN_WEIGHT_KG
    w_std  = IDN_STD_WEIGHT_KG
    h_mean = IDN_MEAN_HEIGHT_CM
    h_std  = IDN_STD_HEIGHT_CM
    
    return {
        'R': R,
        'RD': RD,
        'score': score,
        'weight': weight,
        'height': height,
        'w_mean': w_mean,
        'w_std': w_std,
        'h_mean': h_mean,
        'h_std': h_std
    }

# Input dua pemain
player1 = input_player("Player 1")
player2 = input_player("Player 2")

# Misal sigma awal keduanya
sigma1 = 0.06
sigma2 = 0.06

# Bangun opponent untuk Player 1
opp_for_p1 = {
    'R': player2['R'],
    'RD': player2['RD'],
    'score': player1['score'],   # SCORE DARI SUDUT PANDANG PLAYER 1
    'weight': player2['weight'],
    'height': player2['height'],
    'w_mean': player2['w_mean'],
    'w_std': player2['w_std'],
    'h_mean': player2['h_mean'],
    'h_std': player2['h_std'],
}

new_R1, new_RD1, new_sigma1 = glicko2_update(
    player_R=player1['R'],
    player_RD=player1['RD'],
    player_sigma=sigma1,
    player_weight=player1['weight'],
    player_height=player1['height'],
    opponents=[opp_for_p1],
    k_factor=40.0,       # bisa kamu naikkan kalau masih kurang besar
    clamp_min=1.0,
    clamp_max=50.0,
    debug=True          # biar kelihatan alasan perubahan rating
)

print(f"Updated Player 1: \nRank : {new_R1:,.6f} \nRD : {new_RD1:,.6f} \nSigma{new_sigma1:,.6f}")

# Kalau mau update Player 2 juga di periode yang sama:
opp_for_p2 = {
    'R': player1['R'],
    'RD': player1['RD'],
    'score': player2['score'],   # SCORE DARI SUDUT PANDANG PLAYER 2
    'weight': player1['weight'],
    'height': player1['height'],
    'w_mean': player1['w_mean'],
    'w_std': player1['w_std'],
    'h_mean': player1['h_mean'],
    'h_std': player1['h_std'],
}

new_R2, new_RD2, new_sigma2 = glicko2_update(
    player_R=player2['R'],
    player_RD=player2['RD'],
    player_sigma=sigma2,
    player_weight=player2['weight'],
    player_height=player2['height'],
    opponents=[opp_for_p2],
    k_factor=40.0,       # bisa kamu naikkan kalau masih kurang besar
    clamp_min=1.0,
    clamp_max=50.0,
    debug=True          # biar kelihatan alasan perubahan rating
)

print(f"Updated Player 2: \nRank : {new_R2:,.6f} \nRD : {new_RD2:,.6f} \nSigma{new_sigma2:,.6f}")

