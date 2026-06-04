import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scienceplots

class ThermalKalmanFilter:
    def __init__(self, dt, tau, alpha, beta, Q, R, initial_temp):
        # Parametry modelu fizycznego
        self.F = 1.0 - (dt / tau)
        self.B = (dt * alpha) / tau
        self.C = (dt * beta) / tau
        self.H = 1.0
        
        # Wariancje szumów
        self.Q = Q  # Jak bardzo nie ufamy naszemu modelowi tau/alpha/beta
        self.R = R  # Jak bardzo nie ufamy czujnikowi temperatury
        
        # Inicjalizacja wektora stanu
        self.x = initial_temp
        self.P = 1.0  # Początkowa niepewność (wariancja błędu)
        
    def predict(self, u):
        """Krok 1: Przewidywanie stanu na podstawie dynamiki i tętna"""
        # Predykcja stanu
        self.x = self.F * self.x + self.B * u + self.C
        # Predykcja niepewności
        self.P = self.F * self.P * self.F + self.Q
        return self.x
        
    def update(self, z):
        """Krok 2: Korekcja na podstawie pomiaru z czujnika"""
        # Innowacja pomiaru (odchyłka między przewidywaniem a odczytem)
        y = z - (self.H * self.x)
        
        # Wariancja innowacji
        S = self.H * self.P * self.H + self.R
        
        # Wzmocnienie Kalmana (Kalman Gain)
        K = (self.P * self.H) / S
        
        # Aktualizacja stanu
        self.x = self.x + K * y
        
        # Aktualizacja niepewności
        self.P = (1.0 - K * self.H) * self.P
        return self.x

# ==========================================
# UŻYCIE NA DANYCH
# ==========================================
for n in range(4):

    # Założenie: Wczytujesz plik wygenerowany w poprzednim kroku
    df = pd.read_csv(f'../processed_data/model_input_data{n:02d}.csv')

    # Obliczenie fizycznego kroku czasu 'dt' ze zresamplowanych danych
    dt = df['ts'].iloc[1] - df['ts'].iloc[0]

    # --- HIPOTETYCZNE PARAMETRY FIZYCZNE ---
    # W prawdziwym projekcie te parametry tau, alpha, beta musisz "wyuczyć" 
    # (znaleźć np. algorytmem najmniejszych kwadratów - LSQ) dla konkretnego pacjenta.
    tau_sekundy = 20.0 * 60.0  # Bezwładność 20 minut
    alpha = 0.015              # Przyrost st. C na 1 uderzenie BPM
    beta = 35.0                # Temperatura bazowa
    Q_var = 1e-4               # Szum modelu
    R_var = 0.05               # Szum sensora (dość wysoki)

    kf = ThermalKalmanFilter(
        dt=dt, tau=tau_sekundy, alpha=alpha, beta=beta, 
        Q=Q_var, R=R_var, initial_temp=df['temp'].iloc[0]
    )

    # Kontenery na wyniki
    estimates = []

    # Przejście przez szereg czasowy
    for i in range(len(df)):
        u_k = df['hr'].iloc[i]   # Wejście: Tętno
        z_k = df['temp'].iloc[i] # Obserwacja: Temperatura
        
        # 1. Oblicz predykcję z modelu
        kf.predict(u=u_k)
        
        # 2. Skoryguj odczytem z czujnika
        est_x = kf.update(z=z_k)
        estimates.append(est_x)

    df['temp_estymowana'] = estimates

    # ==== ZAPIS DO DANYCH DO CSV =====

    out_file = f'../results/results_{n:02d}.csv'
    df.dropna().reset_index(drop=True).to_csv(out_file, index=False)

    # ==========================================
    # WIZUALIZACJA
    # ==========================================
    plt.style.use(['science', 'ieee', 'std-colors', 'grid'])
    plt.rcParams['figure.dpi'] = 100
    fig, axs = plt.subplots(2, 1, figsize=(8,4), constrained_layout=True)

    ax = axs[0]
    ax.plot(df['ts'], df['hr'], color='C1')
    ax.set_xlabel('czas [min]')
    ax.set_ylabel('HR [BPM]')
    ax.set_title('HR w czasie')
    ax = axs[1]
    ax.scatter(df['ts'], df['temp'], marker='^', s=7, alpha=0.5,label='Pomiar zaszumiony (Czujnik)', color='C2')
    ax.plot(df['ts'], df['temp_estymowana'], label='Estymata Kalmana', color='C4')
    ax.set_xlabel('czas [min]')
    ax.set_ylabel('temperatura [°C]')
    ax.set_title('Estymatacja filtru Kalmana i rzeczywiste pomiary temperatury')
    ax.legend()
    plt.savefig(f'../plots/kalman_plot_{n:02d}.png', dpi=300, bbox_inches='tight')