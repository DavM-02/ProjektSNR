# Sterowanie wysokością drona (Quadrotora) – Regulator rozmyty Mamdaniego (Dash)

Interaktywna aplikacja webowa w języku **Python (Dash + Plotly + scikit-fuzzy)** realizująca układ stabilizacji wysokości (*Altitude Control*) drona czterowirnikowego w oparciu o wnioskowanie rozmyte typu **Mamdaniego**, zgodnie z pracą naukową:

> N. M. Raharja, E. Firmansyah, A. I. Cahyadi, Iswanto, *"Hovering Control of Quadrotor Based on Fuzzy Logic"*, International Journal of Power Electronics and Drive System (IJPEDS), Vol. 8, No. 1, pp. 492–504, 2017.

---

## Uruchomienie na dowolnym komputerze z systemem Windows

1. Upewnij się, że na komputerze zainstalowany jest **Python 3.9 lub nowszy** ([python.org/downloads](https://www.python.org/downloads/)) – skrypt znajdzie go automatycznie, nawet jeśli nie został dodany do zmiennej środowiskowej `PATH`.
2. Kliknij dwukrotnie plik **`uruchom_aplikacje.bat`**.
3. Przy pierwszym uruchomieniu skrypt sam utworzy lokalne środowisko `.venv`, zainstaluje wymagane biblioteki z `requirements.txt` i otworzy aplikację w przeglądarce pod adresem **http://127.0.0.1:8050**.

*(Przy przenoszeniu projektu na inny komputer nie trzeba kopiować folderu `.venv` – zostanie on utworzony automatycznie na docelowym komputerze, a w razie skopiowania starego `.venv` skrypt sam go przebuduje).*

---

## Funkcjonalności aplikacji

1. **Symulacja układu zamkniętego (Rys. 4, 13A, 14A z artykułu):**
   - Nieliniowy model ruchu pionowego drona (równania 6, 25, 36, 37) całkowany metodą Runge-Kutty 4. rzędu (RK4).
   - Regulacja zadanej wysokości zawisu $Sp_z$, wysokości początkowej $h_0$, masy drona $M$ oraz zakłóceń wiatrowych.
   - Automatyczne wyliczanie wskaźników jakości regulacji: **czas narastania (*Rise Time*)**, **czas ustalania (*Settling Time*)**, **przeregulowanie (*Overshoot*)** oraz prędkość bazowa zawisu $\omega_{\text{hover}}$.

2. **Inspektor wnioskowania Mamdaniego krok po kroku (Rys. 5, 7, 8 z artykułu):**
   - Suwaki uchybu wysokości $e \in [-1, 1]$ oraz pochodnej uchybu $\dot{e} \in [-1, 1]$.
   - Podgląd rozmywania na trzech zbiorach rozmytych: `NS` (czerwony trapez), `Z` (biały trójkąt), `PS` (zielony trapez).
   - Interaktywna tabela **9 reguł (macierz FAM $3 \times 3$)** podświetlająca aktywne reguły i ich stopnie zapłonu (`MIN`).
   - Wykres zmiennej wyjściowej `SPEED` $[-1000, 1000]$ z obwiednią agregacji (`MAX`) i wyliczonym środkiem ciężkości (*Centroid / COG*).

3. **Powierzchnia sterowania 3D:**
   - Trójwymiarowa wizualizacja nieliniowej charakterystyki regulatora $\Delta\omega = f(e, \dot{e})$ z zaznaczonym aktualnym punktem pracy.
