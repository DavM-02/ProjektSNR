"""
Moduł regulatora rozmytego Mamdaniego oraz symulatora dynamiki wysokości drona (Quadrotora).
Oparty na pracy:
N. M. Raharja, E. Firmansyah, A. I. Cahyadi, Iswanto,
"Hovering Control of Quadrotor Based on Fuzzy Logic", IJPEDS, Vol. 8, No. 1, pp. 492-504, 2017.
"""

from __future__ import annotations

import math
from typing import Dict, Any, Tuple

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# Stałe fizyczne drona z Tabeli 1 (str. 11 artykułu - model A.R. Drone 2 w symulatorze Corke'a)
G_ACCEL: float = 9.81            # Przyspieszenie ziemskie [m/s^2]
DEFAULT_MASS: float = 4.34       # Masa drona M [kg]
THRUST_CONST_B: float = 1.2953e-5  # Stała siły ciągu b [kg*m]

# Siatki przestrzeni rozważań (Universe of Discourse) zgodne z Rys. 5 i Rys. 7
E_UNIV = np.linspace(-1.0, 1.0, 401)
DE_UNIV = np.linspace(-1.0, 1.0, 401)
SPEED_UNIV = np.linspace(-1000.0, 1000.0, 1001)

# Rozszerzone siatki do wizualizacji (styl MATLAB mfedit z 10% marginesem bocznym)
E_PLOT_UNIV = np.linspace(-1.1, 1.1, 441)
SPEED_PLOT_UNIV = np.linspace(-1100.0, 1100.0, 1101)

# Baza 9 reguł Mamdaniego (Macierz FAM 3x3 z Rysunku 8, str. 9):
# Klucz: (stan_uchybu_e, stan_zmiany_uchybu_de) -> stan_wyjscia_SPEED
# Konwencja znaków dla wysokości h [m] nad ziemią:
#   e  = h - Sp_z  (NS: za nisko, Z: na zadanej wysokości, PS: za wysoko)
#   de = dh/dt     (NS: opada [w układzie NED dz/dt > 0], Z: wisi, PS: wznosi się [w NED dz/dt < 0])
FAM_RULES: Dict[Tuple[str, str], str] = {
    ("NS", "NS"): "PS",  # Za nisko i opada -> Zwiększ ciąg (P)
    ("NS", "Z"):  "PS",  # Za nisko i stoi -> Zwiększ ciąg (P)
    ("NS", "PS"): "Z",   # Za nisko, ale już szybko się wznosi -> Zero korekty (brak przeregulowania!)
    ("Z",  "NS"): "PS",  # Na wysokości, ale opada -> Zwiększ ciąg (P)
    ("Z",  "Z"):  "Z",   # Na wysokości i stoi -> Zero korekty (stabilny zawis)
    ("Z",  "PS"): "NS",  # Na wysokości, ale ucieka w górę -> Zmniejsz ciąg (N)
    ("PS", "NS"): "Z",   # Za wysoko, ale już opada -> Zero korekty (Z)
    ("PS", "Z"):  "NS",  # Za wysoko i stoi -> Zmniejsz ciąg (N)
    ("PS", "PS"): "NS",  # Za wysoko i nadal wznosi się -> Zmniejsz ciąg (N)
}

RULE_DESCRIPTIONS: Dict[Tuple[str, str], str] = {
    ("NS", "NS"): "Za nisko i opada → Zwiększ obroty (PS)",
    ("NS", "Z"):  "Za nisko, brak ruchu → Zwiększ obroty (PS)",
    ("NS", "PS"): "Za nisko, lecz wznosi się → Hamuj rozpęd (Z)",
    ("Z",  "NS"): "Na pułapie, lecz opada → Podtrzymaj ciąg (PS)",
    ("Z",  "Z"):  "Idealny zawis → Utrzymaj obroty bazowe (Z)",
    ("Z",  "PS"): "Na pułapie, lecz leci w górę → Zmniejsz ciąg (NS)",
    ("PS", "NS"): "Za wysoko, lecz już opada → Pozwól opaść (Z)",
    ("PS", "Z"):  "Za wysoko, brak ruchu → Zmniejsz obroty (NS)",
    ("PS", "PS"): "Za wysoko i wznosi się → Mocno zmniejsz (NS)",
}


def build_skfuzzy_system() -> ctrl.ControlSystem:
    """Buduje formalny obiekt systemu Mamdaniego w bibliotece scikit-fuzzy."""
    error = ctrl.Antecedent(E_UNIV, "error")
    derror = ctrl.Antecedent(DE_UNIV, "derror")
    speed = ctrl.Consequent(SPEED_UNIV, "speed", defuzzify_method="centroid")

    # Funkcje przynależności wejść (Rysunek 5A i 5B: trapez lewy, trójkąt środkowy, trapez prawy)
    error["NS"] = fuzz.trapmf(error.universe, [-1.2, -1.0, -1.0, 0.0])
    error["Z"] = fuzz.trimf(error.universe, [-1.0, 0.0, 1.0])
    error["PS"] = fuzz.trapmf(error.universe, [0.0, 1.0, 1.0, 1.2])

    derror["NS"] = fuzz.trapmf(derror.universe, [-1.2, -1.0, -1.0, 0.0])
    derror["Z"] = fuzz.trimf(derror.universe, [-1.0, 0.0, 1.0])
    derror["PS"] = fuzz.trapmf(derror.universe, [0.0, 1.0, 1.0, 1.2])

    # Funkcje przynależności wyjścia SPEED (Rysunek 7: zakres [-1000, 1000])
    speed["NS"] = fuzz.trapmf(speed.universe, [-1200.0, -1000.0, -1000.0, 0.0])
    speed["Z"] = fuzz.trimf(speed.universe, [-1000.0, 0.0, 1000.0])
    speed["PS"] = fuzz.trapmf(speed.universe, [0.0, 1000.0, 1000.0, 1200.0])

    rules = [
        ctrl.Rule(error[e_lbl] & derror[de_lbl], speed[out_lbl])
        for (e_lbl, de_lbl), out_lbl in FAM_RULES.items()
    ]
    return ctrl.ControlSystem(rules)


def scalar_memberships(val: float, limit: float = 1.0) -> Dict[str, float]:
    """Oblicza stopnie przynależności {NS, Z, PS} dla pojedynczej wartości wejściowej."""
    x = float(np.clip(val, -limit, limit))
    u = x / limit
    mu_ns = max(0.0, -u) if u < 0.0 else 0.0
    mu_z = max(0.0, 1.0 - abs(u))
    mu_ps = max(0.0, u) if u > 0.0 else 0.0
    return {"NS": mu_ns, "Z": mu_z, "PS": mu_ps}


def get_plot_mfs(universe: np.ndarray, limit: float) -> Dict[str, np.ndarray]:
    """Zwraca krzywe funkcji przynależności NS, Z, PS na podanej siatce (np. z marginesem MATLABa)."""
    ext = limit * 1.5
    return {
        "NS": fuzz.trapmf(universe, [-ext, -limit, -limit, 0.0]),
        "Z": fuzz.trimf(universe, [-limit, 0.0, limit]),
        "PS": fuzz.trapmf(universe, [0.0, limit, limit, ext]),
    }


# Prekalkulowane funkcje przynależności wyjścia na siatce całkowania [-1000, 1000]
_OUT_MFS_DEFUZZ = get_plot_mfs(SPEED_UNIV, 1000.0)
_OUT_MFS_PLOT = get_plot_mfs(SPEED_PLOT_UNIV, 1000.0)


def evaluate_mamdani_detailed(e_val: float, de_val: float) -> Dict[str, Any]:
    """
    Wykonuje pełne wnioskowanie Mamdaniego krok po kroku (Fuzyfikacja -> MIN -> MAX -> Centroid)
    i zwraca wszystkie dane pośrednie do wizualizacji w aplikacji Dash.
    """
    e_clamped = float(np.clip(e_val, -1.0, 1.0))
    de_clamped = float(np.clip(de_val, -1.0, 1.0))

    mu_e = scalar_memberships(e_clamped, 1.0)
    mu_de = scalar_memberships(de_clamped, 1.0)

    # Krok 2: Ewaluacja 9 reguł operatorem MIN (AND)
    rule_firings: Dict[Tuple[str, str], float] = {}
    agg_strengths: Dict[str, float] = {"NS": 0.0, "Z": 0.0, "PS": 0.0}

    for (e_lbl, de_lbl), out_lbl in FAM_RULES.items():
        strength = min(mu_e[e_lbl], mu_de[de_lbl])
        rule_firings[(e_lbl, de_lbl)] = strength
        # Krok 3: Agregacja konkluzji operatorem MAX
        if strength > agg_strengths[out_lbl]:
            agg_strengths[out_lbl] = strength

    # Przycięte zbiory wyjściowe na siatce defuzyfikacji [-1000, 1000]
    clip_ns_defuzz = np.minimum(agg_strengths["NS"], _OUT_MFS_DEFUZZ["NS"])
    clip_z_defuzz = np.minimum(agg_strengths["Z"], _OUT_MFS_DEFUZZ["Z"])
    clip_ps_defuzz = np.minimum(agg_strengths["PS"], _OUT_MFS_DEFUZZ["PS"])
    agg_curve_defuzz = np.maximum(
        clip_ns_defuzz, np.maximum(clip_z_defuzz, clip_ps_defuzz)
    )

    # Krok 4: Wyostrzanie metodą środka ciężkości (Centroid / COG z biblioteki scikit-fuzzy)
    if np.sum(agg_curve_defuzz) > 1e-12:
        centroid_speed = float(fuzz.defuzz(SPEED_UNIV, agg_curve_defuzz, "centroid"))
    else:
        centroid_speed = 0.0

    # Przycięte i zagregowane krzywe na rozszerzonej siatce [-1100, 1100] (do wykresu w stylu MATLABa)
    clip_ns_plot = np.minimum(agg_strengths["NS"], _OUT_MFS_PLOT["NS"])
    clip_z_plot = np.minimum(agg_strengths["Z"], _OUT_MFS_PLOT["Z"])
    clip_ps_plot = np.minimum(agg_strengths["PS"], _OUT_MFS_PLOT["PS"])
    agg_curve_plot = np.maximum(clip_ns_plot, np.maximum(clip_z_plot, clip_ps_plot))

    return {
        "e_raw": e_val,
        "de_raw": de_val,
        "e_clamped": e_clamped,
        "de_clamped": de_clamped,
        "mu_e": mu_e,
        "mu_de": mu_de,
        "rule_firings": rule_firings,
        "agg_strengths": agg_strengths,
        "agg_curve_plot": agg_curve_plot,
        "clip_plot": {"NS": clip_ns_plot, "Z": clip_z_plot, "PS": clip_ps_plot},
        "centroid_speed": centroid_speed,
    }


def _build_fast_lut(grid_size: int = 101) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tworzy dokładną tablicę LUT 2D powierzchni sterowania Mamdaniego (wektorowo w <10 ms)."""
    e_axis = np.linspace(-1.0, 1.0, grid_size)
    de_axis = np.linspace(-1.0, 1.0, grid_size)
    y_grid = np.linspace(-1000.0, 1000.0, 401)
    mfs_y = get_plot_mfs(y_grid, 1000.0)

    ee, dede = np.meshgrid(e_axis, de_axis, indexing="ij")
    mu_e_ns = np.clip(-ee, 0.0, 1.0)
    mu_e_z = np.clip(1.0 - np.abs(ee), 0.0, 1.0)
    mu_e_ps = np.clip(ee, 0.0, 1.0)

    mu_de_ns = np.clip(-dede, 0.0, 1.0)
    mu_de_z = np.clip(1.0 - np.abs(dede), 0.0, 1.0)
    mu_de_ps = np.clip(dede, 0.0, 1.0)

    # Agregacja MAX z implikacji MIN dla 9 reguł z Rysunku 8:
    a_ps = np.maximum.reduce([
        np.minimum(mu_e_ns, mu_de_ns),
        np.minimum(mu_e_ns, mu_de_z),
        np.minimum(mu_e_z, mu_de_ns),
    ])
    a_z = np.maximum.reduce([
        np.minimum(mu_e_ns, mu_de_ps),
        np.minimum(mu_e_z, mu_de_z),
        np.minimum(mu_e_ps, mu_de_ns),
    ])
    a_ns = np.maximum.reduce([
        np.minimum(mu_e_z, mu_de_ps),
        np.minimum(mu_e_ps, mu_de_z),
        np.minimum(mu_e_ps, mu_de_ps),
    ])

    agg_3d = np.maximum(
        np.minimum(a_ns[:, :, None], mfs_y["NS"][None, None, :]),
        np.maximum(
            np.minimum(a_z[:, :, None], mfs_y["Z"][None, None, :]),
            np.minimum(a_ps[:, :, None], mfs_y["PS"][None, None, :]),
        ),
    )

    # Całkowanie trapezowe środka ciężkości (kompatybilne zarówno z NumPy 1.x jak i NumPy 2.x)
    trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    num = trapz_fn(agg_3d * y_grid[None, None, :], y_grid, axis=2)
    den = trapz_fn(agg_3d, y_grid, axis=2)
    surface = np.where(den > 1e-12, num / den, 0.0)
    return e_axis, de_axis, surface


LUT_E_AXIS, LUT_DE_AXIS, LUT_SURFACE = _build_fast_lut(101)


def fast_mamdani_eval(e_val: float, de_val: float) -> float:
    """Błyskawiczna interpolacja dwuliniowa z dokładnej powierzchni Mamdaniego."""
    ec = max(-1.0, min(1.0, e_val))
    dec = max(-1.0, min(1.0, de_val))

    n = len(LUT_E_AXIS) - 1
    fi = (ec + 1.0) * 0.5 * n
    fj = (dec + 1.0) * 0.5 * n

    i0 = min(int(fi), n - 1)
    j0 = min(int(fj), n - 1)
    di = fi - i0
    dj = fj - j0

    s00 = LUT_SURFACE[i0, j0]
    s10 = LUT_SURFACE[i0 + 1, j0]
    s01 = LUT_SURFACE[i0, j0 + 1]
    s11 = LUT_SURFACE[i0 + 1, j0 + 1]

    return float(
        (1.0 - di) * (1.0 - dj) * s00
        + di * (1.0 - dj) * s10
        + (1.0 - di) * dj * s01
        + di * dj * s11
    )


def compute_hover_omega(mass: float = DEFAULT_MASS, b_const: float = THRUST_CONST_B) -> float:
    """Oblicza prędkość obrotową silników w zawisie z równania równowagi (37): omega = sqrt(m*g / (4*b))."""
    return math.sqrt((mass * G_ACCEL) / (4.0 * b_const))


def simulate_altitude_closed_loop(
    setpoint_z: float = 1.0,
    initial_z: float = 0.0,
    mass: float = DEFAULT_MASS,
    sim_time: float = 30.0,
    dt: float = 0.02,
    wind_enabled: bool = False,
    wind_start: float = 15.0,
    wind_duration: float = 3.0,
    wind_accel: float = 8.85,
    kp_gain: float = 2.0,
    kd_gain: float = 1.8,
    ku_gain: float = 3.8,
) -> Dict[str, Any]:
    """
    Symuluje zamknięty układ regulacji wysokości drona z regulatorem Mamdaniego (Rysunek 4, 13A i 14A).

    Równanie ruchu pionowego (równania 6 i 36 w artykule dla kątów roll=pitch=0):
        dh/dt = v_z
        dv_z/dt = (4 * b * omega^2) / m - g - c_damp * v_z + a_wind(t)
    gdzie omega = max(0, omega_hover + ku_gain * delta_omega_mamdani).
    """
    omega_hover = compute_hover_omega(mass, THRUST_CONST_B)
    steps = int(round(sim_time / dt)) + 1
    t_arr = np.linspace(0.0, sim_time, steps)

    h_arr = np.zeros(steps)
    v_arr = np.zeros(steps)
    e_arr = np.zeros(steps)
    de_arr = np.zeros(steps)
    domega_arr = np.zeros(steps)
    omega_arr = np.zeros(steps)
    wind_arr = np.zeros(steps)

    h = float(initial_z)
    v = 0.0
    aero_damp = 0.65  # Tłumienie aerodynamiczne wirników w ruchu pionowym

    def wind_disturbance(t_now: float) -> float:
        if not wind_enabled:
            return 0.0
        if wind_start <= t_now <= (wind_start + wind_duration):
            return float(wind_accel)
        return 0.0

    def controller_output(h_cur: float, v_cur: float) -> Tuple[float, float, float]:
        err = h_cur - setpoint_z
        derr = v_cur
        # Przeskalowanie do znormalizowanego przedziału [-1, 1] wejść rozmytych
        scale_ref = max(abs(setpoint_z - initial_z), 0.5)
        e_in = float(np.clip((kp_gain * err) / scale_ref, -1.0, 1.0))
        de_in = float(np.clip((kd_gain * derr) / scale_ref, -1.0, 1.0))
        d_omega = fast_mamdani_eval(e_in, de_in)
        return err, derr, d_omega

    def accel_fn(h_cur: float, v_cur: float, t_now: float) -> float:
        _, _, d_omega = controller_output(h_cur, v_cur)
        omega_tot = max(0.0, omega_hover + ku_gain * d_omega)
        thrust = 4.0 * THRUST_CONST_B * (omega_tot ** 2)
        w_acc = wind_disturbance(t_now)
        acc = (thrust / mass) - G_ACCEL - aero_damp * v_cur + w_acc
        # Ograniczenie podłoża (dron nie spada poniżej ziemi h = 0, gdy stoi na starcie)
        if h_cur <= 0.0 and acc < 0.0 and v_cur <= 0.0:
            return 0.0
        return acc

    for k, t_now in enumerate(t_arr):
        err, derr, d_omega = controller_output(h, v)
        h_arr[k] = h
        v_arr[k] = v
        e_arr[k] = err
        de_arr[k] = derr
        domega_arr[k] = d_omega
        omega_arr[k] = max(0.0, omega_hover + ku_gain * d_omega)
        wind_arr[k] = wind_disturbance(t_now)

        if k < steps - 1:
            # Całkowanie Runge-Kutta 4. rzędu (RK4)
            k1_h = v
            k1_v = accel_fn(h, v, t_now)

            k2_h = v + 0.5 * dt * k1_v
            k2_v = accel_fn(h + 0.5 * dt * k1_h, v + 0.5 * dt * k1_v, t_now + 0.5 * dt)

            k3_h = v + 0.5 * dt * k2_v
            k3_v = accel_fn(h + 0.5 * dt * k2_h, v + 0.5 * dt * k2_v, t_now + 0.5 * dt)

            k4_h = v + dt * k3_v
            k4_v = accel_fn(h + dt * k3_h, v + dt * k3_v, t_now + dt)

            h = h + (dt / 6.0) * (k1_h + 2.0 * k2_h + 2.0 * k3_h + k4_h)
            v = v + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
            if h < 0.0:
                h = 0.0
                if v < 0.0:
                    v = 0.0

    # Obliczenie wskaźników jakości sterowania (przed wystąpieniem podmuchu wiatru, tj. faza startu)
    pre_wind_mask = t_arr < (wind_start if wind_enabled else sim_time + 1.0)
    t_pre = t_arr[pre_wind_mask]
    h_pre = h_arr[pre_wind_mask]

    step_span = setpoint_z - initial_z
    rise_time = None
    settling_time = None
    overshoot_pct = 0.0

    if abs(step_span) > 1e-6 and len(t_pre) > 2:
        norm_progress = (h_pre - initial_z) / step_span
        # Czas narastania (10% -> 90%)
        idx_10 = np.where(norm_progress >= 0.10)[0]
        idx_90 = np.where(norm_progress >= 0.90)[0]
        if len(idx_10) > 0 and len(idx_90) > 0:
            rise_time = float(t_pre[idx_90[0]] - t_pre[idx_10[0]])

        # Przeregulowanie [%]
        max_prog = float(np.max(norm_progress))
        if max_prog > 1.0:
            overshoot_pct = max(0.0, (max_prog - 1.0) * 100.0)

        # Czas ustalania w paśmie +/- 2%
        outside_band = np.where(np.abs(norm_progress - 1.0) > 0.02)[0]
        if len(outside_band) == 0:
            settling_time = 0.0
        elif outside_band[-1] < len(t_pre) - 1:
            settling_time = float(t_pre[outside_band[-1] + 1])

    max_height_wind = float(np.max(h_arr))

    return {
        "t": t_arr,
        "h": h_arr,
        "v": v_arr,
        "e": e_arr,
        "de": de_arr,
        "domega": domega_arr,
        "omega": omega_arr,
        "wind": wind_arr,
        "setpoint_z": setpoint_z,
        "omega_hover": omega_hover,
        "rise_time": rise_time,
        "settling_time": settling_time,
        "overshoot_pct": overshoot_pct,
        "max_height": max_height_wind,
    }
