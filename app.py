"""
Aplikacja webowa Dash: Sterowanie wysokością drona (Quadrotora) w oparciu o logikę rozmytą Mamdaniego.
Na podstawie pracy:
N. M. Raharja, E. Firmansyah, A. I. Cahyadi, Iswanto,
"Hovering Control of Quadrotor Based on Fuzzy Logic", IJPEDS, Vol. 8, No. 1, pp. 492-504, 2017.
"""

from __future__ import annotations

import os
import socket
import threading
import webbrowser

from dash import Dash, Input, Output, callback, ctx, dcc, html
import numpy as np
import plotly.graph_objects as go

import mamdani_altitude as ma

app = Dash(
    __name__,
    title="Sterowanie wysokością drona – Regulator Mamdaniego",
    suppress_callback_exceptions=True,
)
server = app.server

# Kolory spójne z wygenerowanymi wcześniej wykresami do prezentacji:
COLOR_NS = "#ef4444"       # Czerwony dla NS (Negative Small)
COLOR_Z = "#e2e8f0"        # Jasny/kontrastowy dla Z na ciemnym wykresie (lub ciemny na białym)
COLOR_PS = "#22c55e"       # Zielony dla PS (Positive Small)
COLOR_ACCENT = "#38bdf8"   # Błękitny akcent
COLOR_AMBER = "#f59e0b"    # Pomarańczowy (zakłócenie / centroid)

PLOT_LAYOUT_BASE = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#131c2e",
    font=dict(family="Segoe UI, system-ui, sans-serif", color="#e2e8f0", size=12),
    margin=dict(l=55, r=25, t=46, b=48),
)


def make_altitude_figure(sim: dict, wind_enabled: bool) -> go.Figure:
    """Tworzy główny wykres wysokości drona h(t) vs wartość zadana Sp_z vs wiatr (Rys. 13A i 14A)."""
    fig = go.Figure()

    # Wartość zadana Sp_z (niebieska linia przerywana, jak na Rys. 13A/14A)
    fig.add_trace(
        go.Scatter(
            x=sim["t"],
            y=np.full_like(sim["t"], sim["setpoint_z"]),
            mode="lines",
            name="Wartość zadana (Set Point)",
            line=dict(color="#60a5fa", width=2.2, dash="dash"),
        )
    )

    # Zakłócenie wiatrem (przeskalowane wizualnie do wykresu wysokości jak fioletowy prostokąt na Rys. 14A)
    if wind_enabled and np.max(np.abs(sim["wind"])) > 0:
        wind_vis = (sim["wind"] / max(np.max(np.abs(sim["wind"])), 1e-6)) * (0.5 * sim["setpoint_z"])
        fig.add_trace(
            go.Scatter(
                x=sim["t"],
                y=wind_vis,
                mode="lines",
                fill="tozeroy",
                fillcolor="rgba(217, 70, 239, 0.16)",
                name="Podmuch wiatru (Disturbance)",
                line=dict(color="#d946ef", width=2.0),
            )
        )

    # Rzeczywista wysokość drona h(t)
    fig.add_trace(
        go.Scatter(
            x=sim["t"],
            y=sim["h"],
            mode="lines",
            name="Wysokość drona z(t) [m]",
            line=dict(color="#ef4444", width=3.0),
        )
    )

    y_top = max(sim["max_height"] * 1.15, sim["setpoint_z"] * 1.35, 1.5)
    fig.update_layout(
        **PLOT_LAYOUT_BASE,
        title="Odpowiedź czasowa układu regulacji wysokości (odpowiednik Rys. 13A / 14A)",
        xaxis=dict(title="Czas t [s]", gridcolor="#24324a", zerolinecolor="#334155"),
        yaxis=dict(
            title="Wysokość z [m]",
            range=[-0.05, y_top],
            gridcolor="#24324a",
            zerolinecolor="#334155",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        height=390,
    )
    return fig


def make_errors_figure(sim: dict) -> go.Figure:
    """Wykres uchybu wysokości e(t) oraz prędkości zmiany uchybu de/dt(t)."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sim["t"],
            y=sim["e"],
            mode="lines",
            name="Uchyb wysokości e(t) [m]",
            line=dict(color="#38bdf8", width=2.4),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sim["t"],
            y=sim["de"],
            mode="lines",
            name="Zmiana uchybu de/dt [m/s]",
            line=dict(color="#f59e0b", width=2.2),
        )
    )
    fig.update_layout(
        **PLOT_LAYOUT_BASE,
        title="Wejścia regulatora: Uchyb e(t) oraz Prędkość pionowa de/dt",
        xaxis=dict(title="Czas t [s]", gridcolor="#24324a"),
        yaxis=dict(title="Wartość [m  |  m/s]", gridcolor="#24324a", zerolinecolor="#475569"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        height=310,
    )
    return fig


def make_motor_speed_figure(sim: dict) -> go.Figure:
    """Wykres prędkości obrotowej silników omega(t) oraz prędkości zawisu omega_hover."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sim["t"],
            y=np.full_like(sim["t"], sim["omega_hover"]),
            mode="lines",
            name="Obroty zawisu ω_hover",
            line=dict(color="#94a3b8", width=1.8, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sim["t"],
            y=sim["omega"],
            mode="lines",
            name="Obroty silników ω(t) [rad/s]",
            line=dict(color="#22c55e", width=2.5),
        )
    )
    fig.update_layout(
        **PLOT_LAYOUT_BASE,
        title="Sygnał sterujący: Prędkość obrotowa silników ω(t)",
        xaxis=dict(title="Czas t [s]", gridcolor="#24324a"),
        yaxis=dict(title="Prędkość obrotowa [rad/s]", gridcolor="#24324a"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        height=310,
    )
    return fig


def make_input_mf_figure(
    val: float, mu_dict: dict, title: str, x_label: str
) -> go.Figure:
    """Tworzy wykres funkcji przynależności wejścia w zakresie [-1, 1] (Rys. 5A / 5B)."""
    mfs = ma.get_plot_mfs(ma.E_PLOT_UNIV, 1.0)
    fig = go.Figure()

    specs = [
        ("NS", mfs["NS"], COLOR_NS),
        ("Z", mfs["Z"], "#ffffff"),
        ("PS", mfs["PS"], COLOR_PS),
    ]
    for name, curve, col in specs:
        fig.add_trace(
            go.Scatter(
                x=ma.E_PLOT_UNIV,
                y=curve,
                mode="lines",
                name=f"{name} (μ={mu_dict[name]:.2f})",
                line=dict(color=col, width=2.8),
            )
        )
        # Punkt przecięcia aktualnego wejścia z funkcją przynależności
        if mu_dict[name] > 0.001:
            fig.add_trace(
                go.Scatter(
                    x=[val],
                    y=[mu_dict[name]],
                    mode="markers",
                    showlegend=False,
                    marker=dict(size=10, color=col, line=dict(width=2, color="#0f172a")),
                    hovertemplate=f"{name}: μ = {mu_dict[name]:.3f}<extra></extra>",
                )
            )

    # Pionowa linia aktualnego pomiaru
    fig.add_vline(
        x=val,
        line_width=2,
        line_dash="dash",
        line_color=COLOR_ACCENT,
        annotation_text=f"{val:+.2f}",
        annotation_position="top",
    )

    fig.update_layout(
        **PLOT_LAYOUT_BASE,
        title=title,
        xaxis=dict(
            title=x_label,
            range=[-1.1, 1.1],
            tickvals=[-1.0, -0.5, 0.0, 0.5, 1.0],
            gridcolor="#24324a",
        ),
        yaxis=dict(title="Stopień przynależności μ", range=[-0.05, 1.18], gridcolor="#24324a"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        height=300,
    )
    return fig


def make_output_mf_figure(det: dict) -> go.Figure:
    """
    Tworzy wykres zmiennej wyjściowej SPEED [-1000, 1000] (Rysunek 7):
    NS czerwona, Z biała/kontrastowa, PS zielona + obwiednia agregacji MAX + linia Centroid (COG).
    """
    mfs = ma.get_plot_mfs(ma.SPEED_PLOT_UNIV, 1000.0)
    agg = det["agg_curve_plot"]
    cog = det["centroid_speed"]

    fig = go.Figure()

    # Wypełniony obszar zagregowanego wyjścia Mamdaniego (MAX-MIN)
    fig.add_trace(
        go.Scatter(
            x=ma.SPEED_PLOT_UNIV,
            y=agg,
            mode="lines",
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.28)",
            name="Zagregowane wyjście (MAX-MIN)",
            line=dict(color=COLOR_ACCENT, width=2.2),
        )
    )

    # Bazowe funkcje przynależności NS, Z, PS
    fig.add_trace(
        go.Scatter(
            x=ma.SPEED_PLOT_UNIV,
            y=mfs["NS"],
            mode="lines",
            name=f"NS (przycięcie={det['agg_strengths']['NS']:.2f})",
            line=dict(color=COLOR_NS, width=2.8),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ma.SPEED_PLOT_UNIV,
            y=mfs["Z"],
            mode="lines",
            name=f"Z (przycięcie={det['agg_strengths']['Z']:.2f})",
            line=dict(color="#ffffff", width=2.6),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ma.SPEED_PLOT_UNIV,
            y=mfs["PS"],
            mode="lines",
            name=f"PS (przycięcie={det['agg_strengths']['PS']:.2f})",
            line=dict(color=COLOR_PS, width=2.8),
        )
    )

    # Pionowa linia Środka Ciężkości (Centroid / COG)
    fig.add_vline(
        x=cog,
        line_width=3,
        line_color=COLOR_AMBER,
        annotation_text=f"Centroid (COG) = {cog:+.1f}",
        annotation_position="top",
        annotation_font=dict(color=COLOR_AMBER, size=13),
    )

    fig.update_layout(
        **PLOT_LAYOUT_BASE,
        title='Wyostrzanie wyjścia Mamdaniego – Zmienna wyjściowa "SPEED" (Rysunek 7)',
        xaxis=dict(
            title="Zmienna wyjściowa SPEED [rad/s]",
            range=[-1100, 1100],
            tickvals=list(range(-1000, 1001, 200)),
            gridcolor="#24324a",
        ),
        yaxis=dict(title="Stopień przynależności μ", range=[-0.05, 1.18], gridcolor="#24324a"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        height=360,
    )
    return fig


def make_surface_3d_figure(e_cur: float, de_cur: float, cog_cur: float) -> go.Figure:
    """Tworzy interaktywną powierzchnię sterowania 3D regulatora Mamdaniego."""
    fig = go.Figure(
        data=[
            go.Surface(
                x=ma.LUT_E_AXIS,
                y=ma.LUT_DE_AXIS,
                z=ma.LUT_SURFACE.T,
                colorscale="RdYlGn",
                colorbar=dict(title="SPEED [rad/s]"),
                opacity=0.92,
                hovertemplate="e = %{x:.2f}<br>de/dt = %{y:.2f}<br>SPEED = %{z:.1f}<extra></extra>",
            ),
            go.Scatter3d(
                x=[e_cur],
                y=[de_cur],
                z=[cog_cur],
                mode="markers",
                name="Aktualny punkt pracy",
                marker=dict(size=8, color="#38bdf8", line=dict(width=2, color="#ffffff")),
            ),
        ]
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Segoe UI, system-ui, sans-serif", color="#e2e8f0"),
        title="Trójwymiarowa powierzchnia sterowania Mamdaniego: Δω = f(e, de/dt)",
        scene=dict(
            xaxis_title="Uchyb wysokości e",
            yaxis_title="Zmiana uchybu de/dt",
            zaxis_title="Wyjście SPEED [rad/s]",
            bgcolor="#131c2e",
            camera=dict(eye=dict(x=1.55, y=-1.55, z=1.15)),
        ),
        margin=dict(l=10, r=10, t=50, b=10),
        height=560,
    )
    return fig


def build_fam_html_table(det: dict) -> html.Table:
    """Buduje interaktywną tabelę HTML 9 reguł Mamdaniego (Macierz FAM 3x3 z Rysunku 8)."""
    firings = det["rule_firings"]
    mu_e = det["mu_e"]
    mu_de = det["mu_de"]

    out_colors = {
        "NS": ("rgba(239, 68, 68, 0.25)", "#fca5a5"),
        "Z": ("rgba(148, 163, 184, 0.22)", "#f8fafc"),
        "PS": ("rgba(34, 197, 94, 0.25)", "#86efac"),
    }

    header = html.Tr(
        [
            html.Th("Uchyb e \\ Zmiana de/dt"),
            html.Th(f"NS (opada) [μ={mu_de['NS']:.2f}]"),
            html.Th(f"Z (stoi) [μ={mu_de['Z']:.2f}]"),
            html.Th(f"PS (wznosi się) [μ={mu_de['PS']:.2f}]"),
        ]
    )

    rows = [header]
    row_labels = [
        ("NS", "NS (za nisko)"),
        ("Z", "Z (w punkcie)"),
        ("PS", "PS (za wysoko)"),
    ]

    for e_key, e_desc in row_labels:
        cells = [html.Th(f"{e_desc} [μ={mu_e[e_key]:.2f}]")]
        for de_key in ["NS", "Z", "PS"]:
            out_lbl = ma.FAM_RULES[(e_key, de_key)]
            strength = firings[(e_key, de_key)]
            bg_col, txt_col = out_colors[out_lbl]

            is_active = strength > 1e-4
            style = {
                "backgroundColor": bg_col if is_active else "#131c2e",
                "color": txt_col if is_active else "#64748b",
                "transition": "all 0.15s ease",
            }
            cells.append(
                html.Td(
                    [
                        html.Div(f"Wyjście: {out_lbl}", style={"fontSize": "0.95rem"}),
                        html.Div(
                            f"Zapłon MIN = {strength:.2f}",
                            style={"fontSize": "0.76rem", "opacity": "0.9"},
                        ),
                    ],
                    className="fam-cell-active" if is_active else "",
                    style=style,
                    title=ma.RULE_DESCRIPTIONS[(e_key, de_key)],
                )
            )
        rows.append(html.Tr(cells))

    return html.Table(rows, className="fam-table")


# ==================== GŁÓWNY LAYOUT APLIKACJI DASH ====================
app.layout = html.Div(
    className="app-container",
    children=[
        # Nagłówek
        html.Header(
            className="app-header",
            children=[
                html.Div(
                    [
                        html.H1(
                            "Sterowanie wysokością drona (Quadrotora) – Logika rozmyta Mamdaniego",
                            className="header-title",
                        ),
                        html.P(
                            "Interaktywna symulacja układu Altitude Control na podstawie pracy N. M. Raharja et al. (IJPEDS, 2017)",
                            className="header-subtitle",
                        ),
                    ]
                ),
                html.Div("Model Mamdaniego MISO (3×3 = 9 reguł)", className="header-badge"),
            ],
        ),
        # Zakładki
        dcc.Tabs(
            id="main-tabs",
            value="tab-sim",
            className="custom-tabs",
            children=[
                # ZAKŁADKA 1: SYMULACJA ZAWISU DRONA
                dcc.Tab(
                    label="1. Symulacja lotu i zawisu drona (Rys. 13A / 14A)",
                    value="tab-sim",
                    className="custom-tab",
                    selected_className="custom-tab--selected",
                    children=[
                        # Wiersz kart KPI
                        html.Div(id="kpi-container", className="kpi-grid"),
                        # Główna siatka: Panel sterowania + Wykresy
                        html.Div(
                            className="main-grid",
                            children=[
                                # Lewy panel parametrów
                                html.Div(
                                    children=[
                                        html.Div(
                                            className="panel-card",
                                            children=[
                                                html.H3(
                                                    "Scenariusze z artykułu",
                                                    className="panel-title",
                                                ),
                                                html.Div(
                                                    className="btn-row",
                                                    children=[
                                                        html.Button(
                                                            "Rys. 13A: Bez wiatru",
                                                            id="btn-preset-nowind",
                                                            n_clicks=0,
                                                            className="preset-btn",
                                                        ),
                                                        html.Button(
                                                            "Rys. 14A: Podmuch w 15 s",
                                                            id="btn-preset-wind",
                                                            n_clicks=0,
                                                            className="preset-btn",
                                                        ),
                                                    ],
                                                ),
                                            ],
                                        ),
                                        html.Div(
                                            className="panel-card",
                                            children=[
                                                html.H3(
                                                    "Parametry drona i zawisu",
                                                    className="panel-title",
                                                ),
                                                html.Div(
                                                    className="control-group",
                                                    children=[
                                                        html.Div(
                                                            [
                                                                html.Span("Zadana wysokość Sp_z:"),
                                                                html.Span(id="lbl-spz", className="control-val"),
                                                            ],
                                                            className="control-label",
                                                        ),
                                                        dcc.Slider(
                                                            id="slider-spz",
                                                            min=0.5,
                                                            max=3.0,
                                                            step=0.1,
                                                            value=1.0,
                                                            marks={0.5: "0.5m", 1.0: "1.0m", 2.0: "2.0m", 3.0: "3.0m"},
                                                        ),
                                                    ],
                                                ),
                                                html.Div(
                                                    className="control-group",
                                                    children=[
                                                        html.Div(
                                                            [
                                                                html.Span("Wysokość startowa h_0:"),
                                                                html.Span(id="lbl-h0", className="control-val"),
                                                            ],
                                                            className="control-label",
                                                        ),
                                                        dcc.Slider(
                                                            id="slider-h0",
                                                            min=0.0,
                                                            max=2.0,
                                                            step=0.1,
                                                            value=0.0,
                                                            marks={0.0: "0m", 0.5: "0.5m", 1.0: "1m", 2.0: "2m"},
                                                        ),
                                                    ],
                                                ),
                                                html.Div(
                                                    className="control-group",
                                                    children=[
                                                        html.Div(
                                                            [
                                                                html.Span("Masa drona M (Tabela 1):"),
                                                                html.Span(id="lbl-mass", className="control-val"),
                                                            ],
                                                            className="control-label",
                                                        ),
                                                        dcc.Slider(
                                                            id="slider-mass",
                                                            min=2.0,
                                                            max=6.0,
                                                            step=0.02,
                                                            value=4.34,
                                                            marks={2.0: "2kg", 4.0: "4kg", 4.34: "4.34kg", 6.0: "6kg"},
                                                        ),
                                                    ],
                                                ),
                                                html.Div(
                                                    className="control-group",
                                                    children=[
                                                        html.Div(
                                                            [
                                                                html.Span("Czas symulacji T_sim:"),
                                                                html.Span(id="lbl-tsim", className="control-val"),
                                                            ],
                                                            className="control-label",
                                                        ),
                                                        dcc.Slider(
                                                            id="slider-tsim",
                                                            min=10,
                                                            max=40,
                                                            step=5,
                                                            value=30,
                                                            marks={10: "10s", 20: "20s", 30: "30s", 40: "40s"},
                                                        ),
                                                    ],
                                                ),
                                            ],
                                        ),
                                        html.Div(
                                            className="panel-card",
                                            children=[
                                                html.H3(
                                                    "Zakłócenie wiatrem pionowym",
                                                    className="panel-title",
                                                ),
                                                dcc.Checklist(
                                                    id="check-wind",
                                                    options=[
                                                        {
                                                            "label": " Włącz pionowy podmuch wiatru",
                                                            "value": "ON",
                                                        }
                                                    ],
                                                    value=["ON"],
                                                    style={"marginBottom": "14px", "fontWeight": "600"},
                                                ),
                                                html.Div(
                                                    className="control-group",
                                                    children=[
                                                        html.Div(
                                                            [
                                                                html.Span("Początek podmuchu:"),
                                                                html.Span(id="lbl-wstart", className="control-val"),
                                                            ],
                                                            className="control-label",
                                                        ),
                                                        dcc.Slider(
                                                            id="slider-wstart",
                                                            min=5.0,
                                                            max=25.0,
                                                            step=1.0,
                                                            value=15.0,
                                                            marks={5: "5s", 15: "15s", 25: "25s"},
                                                        ),
                                                    ],
                                                ),
                                                html.Div(
                                                    className="control-group",
                                                    children=[
                                                        html.Div(
                                                            [
                                                                html.Span("Czas trwania podmuchu:"),
                                                                html.Span(id="lbl-wdur", className="control-val"),
                                                            ],
                                                            className="control-label",
                                                        ),
                                                        dcc.Slider(
                                                            id="slider-wdur",
                                                            min=1.0,
                                                            max=8.0,
                                                            step=0.5,
                                                            value=3.0,
                                                            marks={1: "1s", 3: "3s", 5: "5s", 8: "8s"},
                                                        ),
                                                    ],
                                                ),
                                                html.Div(
                                                    className="control-group",
                                                    children=[
                                                        html.Div(
                                                            [
                                                                html.Span("Siła podmuchu (przyspieszenie):"),
                                                                html.Span(id="lbl-wacc", className="control-val"),
                                                            ],
                                                            className="control-label",
                                                        ),
                                                        dcc.Slider(
                                                            id="slider-wacc",
                                                            min=-8.0,
                                                            max=12.0,
                                                            step=0.15,
                                                            value=8.85,
                                                            marks={-8: "-8", 0: "0", 8.85: "+8.85", 12: "+12"},
                                                        ),
                                                    ],
                                                ),
                                            ],
                                        ),
                                    ]
                                ),
                                # Prawa kolumna z wykresami czasowymi
                                html.Div(
                                    children=[
                                        html.Div(
                                            className="panel-card",
                                            children=[dcc.Graph(id="graph-altitude")],
                                        ),
                                        html.Div(
                                            className="two-col-charts",
                                            children=[
                                                html.Div(
                                                    className="panel-card",
                                                    children=[dcc.Graph(id="graph-errors")],
                                                ),
                                                html.Div(
                                                    className="panel-card",
                                                    children=[dcc.Graph(id="graph-motors")],
                                                ),
                                            ],
                                        ),
                                    ]
                                ),
                            ],
                        ),
                    ],
                ),
                # ZAKŁADKA 2: WNIOSKOWANIE MAMDANIEGO KROK PO KROKU
                dcc.Tab(
                    label="2. Inspektor wnioskowania Mamdaniego (3 zbiory + 9 reguł)",
                    value="tab-mamdani",
                    className="custom-tab",
                    selected_className="custom-tab--selected",
                    children=[
                        html.Div(
                            className="main-grid",
                            children=[
                                # Lewy panel: Suwaki wejść rozmytych
                                html.Div(
                                    children=[
                                        html.Div(
                                            className="panel-card",
                                            children=[
                                                html.H3(
                                                    "Typowe stany lotu (Presety)",
                                                    className="panel-title",
                                                ),
                                                html.Div(
                                                    className="btn-row",
                                                    children=[
                                                        html.Button(
                                                            "Start z ziemi (e=-1, de=0)",
                                                            id="btn-insp-takeoff",
                                                            n_clicks=0,
                                                            className="preset-btn",
                                                        ),
                                                        html.Button(
                                                            "Hamowanie przed 1m (e=-0.4, de=+0.7)",
                                                            id="btn-insp-brake",
                                                            n_clicks=0,
                                                            className="preset-btn",
                                                        ),
                                                        html.Button(
                                                            "Idealny zawis (e=0, de=0)",
                                                            id="btn-insp-hover",
                                                            n_clicks=0,
                                                            className="preset-btn",
                                                        ),
                                                        html.Button(
                                                            "Podmuch w górę (e=+0.4, de=+0.5)",
                                                            id="btn-insp-gust",
                                                            n_clicks=0,
                                                            className="preset-btn",
                                                        ),
                                                    ],
                                                ),
                                            ],
                                        ),
                                        html.Div(
                                            className="panel-card",
                                            children=[
                                                html.H3(
                                                    "Wejścia regulatora Mamdaniego",
                                                    className="panel-title",
                                                ),
                                                html.Div(
                                                    className="control-group",
                                                    children=[
                                                        html.Div(
                                                            [
                                                                html.Span("Uchyb wysokości e [-1, 1]:"),
                                                                html.Span(id="lbl-insp-e", className="control-val"),
                                                            ],
                                                            className="control-label",
                                                        ),
                                                        dcc.Slider(
                                                            id="slider-insp-e",
                                                            min=-1.0,
                                                            max=1.0,
                                                            step=0.02,
                                                            value=-0.40,
                                                            marks={-1: "-1 (NS)", -0.5: "-0.5", 0: "0 (Z)", 0.5: "0.5", 1: "+1 (PS)"},
                                                        ),
                                                    ],
                                                ),
                                                html.Div(
                                                    className="control-group",
                                                    children=[
                                                        html.Div(
                                                            [
                                                                html.Span("Zmiana uchybu de/dt [-1, 1]:"),
                                                                html.Span(id="lbl-insp-de", className="control-val"),
                                                            ],
                                                            className="control-label",
                                                        ),
                                                        dcc.Slider(
                                                            id="slider-insp-de",
                                                            min=-1.0,
                                                            max=1.0,
                                                            step=0.02,
                                                            value=0.20,
                                                            marks={-1: "-1 (NS)", -0.5: "-0.5", 0: "0 (Z)", 0.5: "0.5", 1: "+1 (PS)"},
                                                        ),
                                                    ],
                                                ),
                                                html.Div(id="insp-summary-box"),
                                            ],
                                        ),
                                        html.Div(
                                            className="panel-card",
                                            children=[
                                                html.H3(
                                                    "Baza 9 reguł (Macierz FAM 3×3 – Rys. 8)",
                                                    className="panel-title",
                                                ),
                                                html.Div(id="fam-table-container"),
                                            ],
                                        ),
                                    ]
                                ),
                                # Prawa kolumna: Wykresy rozmywania i wyostrzania
                                html.Div(
                                    children=[
                                        html.Div(
                                            className="two-col-charts",
                                            children=[
                                                html.Div(
                                                    className="panel-card",
                                                    children=[dcc.Graph(id="graph-mf-e")],
                                                ),
                                                html.Div(
                                                    className="panel-card",
                                                    children=[dcc.Graph(id="graph-mf-de")],
                                                ),
                                            ],
                                        ),
                                        html.Div(
                                            className="panel-card",
                                            children=[dcc.Graph(id="graph-mf-out")],
                                        ),
                                    ]
                                ),
                            ],
                        )
                    ],
                ),
                # ZAKŁADKA 3: POWIERZCHNIA STEROWANIA 3D
                dcc.Tab(
                    label="3. Powierzchnia sterowania 3D (Control Surface)",
                    value="tab-3d",
                    className="custom-tab",
                    selected_className="custom-tab--selected",
                    children=[
                        html.Div(
                            className="panel-card",
                            children=[
                                html.P(
                                    "Wykres przedstawia nieliniową powierzchnię decyzyjną regulatora Mamdaniego wyznaczoną metodą środka ciężkości (Centroid) dla wszystkich par (e, de/dt). Niebieski znacznik pokazuje aktualny punkt pracy ustawiony w zakładce Inspektora.",
                                    style={"color": "#94a3b8", "marginTop": "0"},
                                ),
                                dcc.Graph(id="graph-surface-3d"),
                            ],
                        )
                    ],
                ),
            ],
        ),
    ],
)


# ==================== CALLBACKI ====================


@callback(
    Output("check-wind", "value"),
    Output("slider-spz", "value"),
    Output("slider-h0", "value"),
    Output("slider-mass", "value"),
    Output("slider-wstart", "value"),
    Output("slider-wdur", "value"),
    Output("slider-wacc", "value"),
    Input("btn-preset-nowind", "n_clicks"),
    Input("btn-preset-wind", "n_clicks"),
    prevent_initial_call=True,
)
def apply_simulation_preset(n_nowind: int, n_wind: int):
    trig = ctx.triggered_id
    if trig == "btn-preset-nowind":
        return [], 1.0, 0.0, 4.34, 15.0, 3.0, 8.85
    return ["ON"], 1.0, 0.0, 4.34, 15.0, 3.0, 8.85


@callback(
    Output("lbl-spz", "children"),
    Output("lbl-h0", "children"),
    Output("lbl-mass", "children"),
    Output("lbl-tsim", "children"),
    Output("lbl-wstart", "children"),
    Output("lbl-wdur", "children"),
    Output("lbl-wacc", "children"),
    Output("kpi-container", "children"),
    Output("graph-altitude", "figure"),
    Output("graph-errors", "figure"),
    Output("graph-motors", "figure"),
    Input("slider-spz", "value"),
    Input("slider-h0", "value"),
    Input("slider-mass", "value"),
    Input("slider-tsim", "value"),
    Input("check-wind", "value"),
    Input("slider-wstart", "value"),
    Input("slider-wdur", "value"),
    Input("slider-wacc", "value"),
)
def update_closed_loop_simulation(
    sp_z: float,
    h0: float,
    mass: float,
    t_sim: float,
    wind_chk: list,
    w_start: float,
    w_dur: float,
    w_acc: float,
):
    wind_on = "ON" in (wind_chk or [])
    sim = ma.simulate_altitude_closed_loop(
        setpoint_z=float(sp_z),
        initial_z=float(h0),
        mass=float(mass),
        sim_time=float(t_sim),
        wind_enabled=wind_on,
        wind_start=float(w_start),
        wind_duration=float(w_dur),
        wind_accel=float(w_acc),
    )

    tr_str = f"{sim['rise_time']:.2f} s" if sim["rise_time"] is not None else "—"
    ts_str = f"{sim['settling_time']:.2f} s" if sim["settling_time"] is not None else "—"
    ov_str = f"{sim['overshoot_pct']:.2f} %"

    kpis = [
        html.Div(
            className="kpi-card",
            children=[
                html.Div("Zadana wysokość (Sp_z)", className="kpi-label"),
                html.Div(f"{sp_z:.2f} m", className="kpi-value", style={"color": "#60a5fa"}),
                html.Div(f"Start z wysokości h_0 = {h0:.2f} m", className="kpi-sub"),
            ],
        ),
        html.Div(
            className="kpi-card",
            children=[
                html.Div("Czas narastania (Rise Time)", className="kpi-label"),
                html.Div(tr_str, className="kpi-value", style={"color": "#38bdf8"}),
                html.Div("Przedział 10% → 90% skoku (art.: 1.61 s)", className="kpi-sub"),
            ],
        ),
        html.Div(
            className="kpi-card",
            children=[
                html.Div("Czas ustalania (Settling ±2%)", className="kpi-label"),
                html.Div(ts_str, className="kpi-value", style={"color": "#22c55e"}),
                html.Div("Wejście w pasmo ±2% wartości zadanej", className="kpi-sub"),
            ],
        ),
        html.Div(
            className="kpi-card",
            children=[
                html.Div("Przeregulowanie (Overshoot)", className="kpi-label"),
                html.Div(ov_str, className="kpi-value", style={"color": "#22c55e"}),
                html.Div("Brak przeregulowania podczas startu", className="kpi-sub"),
            ],
        ),
        html.Div(
            className="kpi-card",
            children=[
                html.Div("Obroty zawisu (ω_hover)", className="kpi-label"),
                html.Div(
                    f"{sim['omega_hover']:.1f} rad/s",
                    className="kpi-value",
                    style={"color": "#f59e0b"},
                ),
                html.Div(f"Dla masy M = {mass:.2f} kg (4 wirniki)", className="kpi-sub"),
            ],
        ),
    ]

    fig_alt = make_altitude_figure(sim, wind_on)
    fig_err = make_errors_figure(sim)
    fig_mot = make_motor_speed_figure(sim)

    return (
        f"{sp_z:.1f} m",
        f"{h0:.1f} m",
        f"{mass:.2f} kg",
        f"{t_sim} s",
        f"{w_start:.0f} s",
        f"{w_dur:.1f} s",
        f"{w_acc:+.1f} m/s²",
        kpis,
        fig_alt,
        fig_err,
        fig_mot,
    )


@callback(
    Output("slider-insp-e", "value"),
    Output("slider-insp-de", "value"),
    Input("btn-insp-takeoff", "n_clicks"),
    Input("btn-insp-brake", "n_clicks"),
    Input("btn-insp-hover", "n_clicks"),
    Input("btn-insp-gust", "n_clicks"),
    prevent_initial_call=True,
)
def apply_inspector_preset(n1: int, n2: int, n3: int, n4: int):
    trig = ctx.triggered_id
    if trig == "btn-insp-takeoff":
        return -1.0, 0.0
    if trig == "btn-insp-brake":
        return -0.40, 0.70
    if trig == "btn-insp-hover":
        return 0.0, 0.0
    if trig == "btn-insp-gust":
        return 0.40, 0.50
    return -0.40, 0.20


@callback(
    Output("lbl-insp-e", "children"),
    Output("lbl-insp-de", "children"),
    Output("insp-summary-box", "children"),
    Output("fam-table-container", "children"),
    Output("graph-mf-e", "figure"),
    Output("graph-mf-de", "figure"),
    Output("graph-mf-out", "figure"),
    Output("graph-surface-3d", "figure"),
    Input("slider-insp-e", "value"),
    Input("slider-insp-de", "value"),
)
def update_mamdani_inspector(e_val: float, de_val: float):
    det = ma.evaluate_mamdani_detailed(float(e_val), float(de_val))
    cog = det["centroid_speed"]

    if cog > 15.0:
        action_txt = "ZWIĘKSZ CIĄG (Wznoszenie / Hamowanie opadania)"
        action_col = "#22c55e"
    elif cog < -15.0:
        action_txt = "ZMNIEJSZ CIĄG (Opadanie / Hamowanie wznoszenia)"
        action_col = "#ef4444"
    else:
        action_txt = "UTRZYMAJ OBROTY ZAWISU (Stan równowagi)"
        action_col = "#38bdf8"

    summary_box = html.Div(
        style={
            "backgroundColor": "#131c2e",
            "border": f"1px solid {action_col}",
            "borderRadius": "8px",
            "padding": "12px 14px",
            "marginTop": "10px",
        },
        children=[
            html.Div(
                "Wynik wyostrzania (Środek Ciężkości / Centroid):",
                style={"fontSize": "0.8rem", "color": "#94a3b8"},
            ),
            html.Div(
                f"SPEED = {cog:+.2f} rad/s",
                style={"fontSize": "1.35rem", "fontWeight": "700", "color": COLOR_AMBER},
            ),
            html.Div(
                action_txt,
                style={"fontSize": "0.84rem", "fontWeight": "600", "color": action_col, "marginTop": "4px"},
            ),
        ],
    )

    fam_table = build_fam_html_table(det)
    fig_e = make_input_mf_figure(
        det["e_clamped"], det["mu_e"], 'Wejście 1: Uchyb wysokości "ERROR" (Rys. 5A)', "Uchyb e"
    )
    fig_de = make_input_mf_figure(
        det["de_clamped"], det["mu_de"], 'Wejście 2: Zmiana uchybu "DERROR" (Rys. 5B)', "Zmiana uchybu de/dt"
    )
    fig_out = make_output_mf_figure(det)
    fig_3d = make_surface_3d_figure(det["e_clamped"], det["de_clamped"], cog)

    return (
        f"{e_val:+.2f}",
        f"{de_val:+.2f}",
        summary_box,
        fam_table,
        fig_e,
        fig_de,
        fig_out,
        fig_3d,
    )


def _get_local_lan_ip() -> str:
    """Wykrywa lokalny adres IP komputera w sieci LAN/Wi-Fi."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.settimeout(0.5)
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8050"))
    auto_open = os.environ.get("AUTO_OPEN_BROWSER", "0") == "1"

    lan_ip = _get_local_lan_ip()
    print("=" * 64)
    print(" Aplikacja Dash: Sterowanie wysokoscia drona (Model Mamdaniego)")
    print("=" * 64)
    print(f" -> Na tym komputerze otworz:     http://127.0.0.1:{port}")
    if lan_ip != "127.0.0.1":
        print(f" -> Z innych komputerow w sieci:  http://{lan_ip}:{port}")
    print(" (Aby zatrzymac serwer, nacisnij Ctrl+C)")
    print("=" * 64)

    if auto_open:
        threading.Timer(1.2, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()

    # Kompatybilność zarówno z Dash 3.x/4.x (app.run), jak i starszym Dash 2.x (app.run_server)
    run_method = getattr(app, "run", None) or getattr(app, "run_server")
    run_method(debug=False, host=host, port=port)

