import re
from datetime import datetime
import numpy as np
import pandas as pd
from pathlib import Path
import argparse
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, convolve, find_peaks, medfilt
from scipy.interpolate import interp1d
import scienceplots

def calculate_time_offset(temp_path, ecg_path):
    """
    Odporna na błędy funkcja wyciągająca daty. 
    Ignoruje śmieci w nazwach i podwójne roczniki (np. 2025-2025 lub wstawki w środku).
    """
    def parse_date(filename):
        name = Path(filename).name
        # Wyciągamy wszystkie sekwencje cyfr z nazwy pliku
        parts = re.findall(r'\d+', name)
        
        valid_parts = []
        year_found = False
        for p in parts:
            # Zatrzymujemy tylko pierwszy napotkany rok (4 cyfry), odrzucając duplikaty
            if len(p) == 4 and not year_found:
                valid_parts.append(p)
                year_found = True
            # Zatrzymujemy bloki 1- lub 2-cyfrowe (dodając wiodące zero, np. '1' -> '01')
            elif len(p) <= 2:
                valid_parts.append(p.zfill(2))
                
        if len(valid_parts) < 6:
            raise ValueError(f"Nie udało się zrekonstruować 6-członowej daty dla: {name}")
            
        # Składamy 6 pierwszych dopasowań (ignorując końcówki takie jak '+1' na 7. pozycji)
        dt_str = f"{valid_parts[0]}-{valid_parts[1]}-{valid_parts[2]} {valid_parts[3]}:{valid_parts[4]}:{valid_parts[5]}"
        return datetime.strptime(dt_str, "%Y-%m-%d %H:%M:%S")

    temp_dt = parse_date(temp_path)
    ecg_dt = parse_date(ecg_path)
    
    return (ecg_dt - temp_dt).total_seconds()

def apply_bandpass_filter(ecg_sig, fs=500, lowcut=0.5, highcut=45.0, order=3):
    sos = butter(order, [lowcut, highcut], btype='bandpass', fs=fs, output='sos')
    filtered_signal = sosfiltfilt(sos, ecg_sig)
    return filtered_signal

def ecg_differentiate(ecg_signal):
    ker = np.array([1, 2, 0, -2, -1])/8
    return convolve(ecg_signal, ker, mode='same')

def moving_window_integration(ecg_squared, fs=500.0, window_duration=150.0):
    window_size = int((window_duration / 1000.0) * fs)
    if window_size <= 0: window_size = 1
    ker = np.ones(window_size) / window_size
    integrated_signal = np.convolve(ecg_squared, ker, mode='same')
    return integrated_signal

def peak_finding(integrated_ecg):
    fs = 500
    dist = int(230 * fs / 1000)     
    noise_floor = np.percentile(integrated_ecg, 50)     
    peak_level = np.percentile(integrated_ecg, 95)
    prominence_thr = 0.5 * (peak_level - noise_floor)

    peaks, _ = find_peaks(integrated_ecg, distance=dist, prominence=prominence_thr)
    return peaks / fs, prominence_thr

def get_hr(peaks, time_offset=0.0):
    """Konwersja pików na HR, przyjmuje przesunięcie czasowe w sekundach"""
    rr_intervals = np.diff(peaks)
    HR = 60 / rr_intervals
    t_hr = peaks[1:] + time_offset 

    valid_mask = (HR >= 40) & (HR <= 200)
    HR_valid = HR[valid_mask]
    t_hr_valid = t_hr[valid_mask]

    hr_filtered = medfilt(HR_valid, kernel_size=5)

    return t_hr_valid, hr_filtered

def resample_hr(t_hr, hr_signal, target_time_sec):
    hr_interpolator = interp1d(t_hr, hr_signal, kind='linear', bounds_error=False, fill_value=np.nan)
    hr_resampled = hr_interpolator(target_time_sec)
    return hr_resampled

def main(idx):
    ecg_paths = [
        '/home/sosna/sosna_docs/programming_projects/temp_ecg_correlation/raw_data/GS_2025-11-05-9-27-30/2025-2025-11-05-09-27-25.csv',
        '/home/sosna/sosna_docs/programming_projects/temp_ecg_correlation/raw_data/JM-2025-11-06-9-44-23/EKG-2025-11-06-09-44-06.csv',
        '/home/sosna/sosna_docs/programming_projects/temp_ecg_correlation/raw_data/MB_2025-10-31-9-40-21/EKG_2025-10-31-09-40-04.csv',
        '/home/sosna/sosna_docs/programming_projects/temp_ecg_correlation/raw_data/PP_2025-10-30-9-28-27/EKG_2025-10-30-2025-09-28-10.csv'
    ]
    temp_paths = [
        '/home/sosna/sosna_docs/programming_projects/temp_ecg_correlation/raw_data/GS_2025-11-05-9-27-30/2025-11-05_09-05-29+1_WYQKBC_temperature_GS.csv',
        '/home/sosna/sosna_docs/programming_projects/temp_ecg_correlation/raw_data/JM-2025-11-06-9-44-23/2025-11-06_08-42-29+1_WYQKBC_temperature.csv',
        '/home/sosna/sosna_docs/programming_projects/temp_ecg_correlation/raw_data/MB_2025-10-31-9-40-21/2025-10-31_08-51-05+1_WYQKBC_temperature_MB.csv',
        '/home/sosna/sosna_docs/programming_projects/temp_ecg_correlation/raw_data/PP_2025-10-30-9-28-27/2025-10-30_08-42-19+1_WYQKBC_temperature_PP.csv'
    ]
    
    ecg_path = ecg_paths[idx]
    temp_path = temp_paths[idx]

    # --- AUTOMATYCZNE OBLICZANIE PRZESUNIĘCIA ---
    offset = calculate_time_offset(temp_path, ecg_path)
    print(f"Obliczony offset czasowy: {offset} s")

    # ===== PRZYGOTOWNANIE DANYCH EKG ======
    df_ecg = pd.read_csv(ecg_path, usecols=['II'])
    df_ecg['ts'] = df_ecg.index / 500
    ecg = df_ecg['II'].to_numpy()

    # ===== PRZYGOTOWANIE DANYCH TEMPERATURY ======
    df_temp = pd.read_csv(temp_path, usecols=['time', 'temperature'])
    df_temp['time'] = df_temp['time'].str.replace(r'\+(\d)$', r'+0\1:00', regex=True)
    df_temp['time'] = pd.to_datetime(df_temp['time'], format='ISO8601')
    t0 = df_temp['time'].iloc[0]
    df_temp['ts'] = (df_temp['time'] - t0).dt.total_seconds()
    df_temp = df_temp.drop(columns=['time']).set_index('ts')

    # ====== PREPROCESSING (Algorytm Pan-Tompkinsa) + plot =====
    plt.style.use(['science', 'ieee', 'std-colors', 'grid'])
    plt.rcParams['figure.dpi'] = 100
    # plt.style.use('seaborn-v0_8-whitegrid')

    fig, axs = plt.subplots(2, 3, figsize=(8,5), constrained_layout=True)
    axs = axs.flatten()
    
    window = 5          
    end_point = window * 500
    ts = np.linspace(0, window, len(ecg[:end_point]))

    ecg_filtered = apply_bandpass_filter(ecg)
    ax = axs[0]
    ax.plot(ts, ecg_filtered[:end_point], color='C0', lw=0.5)
    ax.set_title('Filtr Butterwortha')
    ax.set_xlabel('czas [s]')
    ax.set_ylabel('amplituda [a.u.]')

    ecg_diff = ecg_differentiate(ecg_filtered)
    ax = axs[1]
    ax.plot(ts, ecg_diff[:end_point], color='C0', lw=0.5)
    ax.set_title('Sygnał zróżniczkowany')
    ax.set_xlabel('czas [s]')
    ax.set_ylabel('szybkość zmian [a.u./s]')

    ecg_squared = ecg_diff**2
    ax = axs[2]
    ax.plot(ts, ecg_squared[:end_point], color='C0', lw=0.5)
    ax.set_title('Sygnał skwadracony')
    ax.set_xlabel('czas [s]')
    ax.set_ylabel('moc chwilowa [a.u.]')

    ecg_integrated = moving_window_integration(ecg_squared)
    r_peaks, prominence_thr = peak_finding(ecg_integrated)
    ax = axs[3]
    ax.axhline(prominence_thr, linestyle='--', color='C3', label='Próg detekcji', lw=0.5)
    ax.plot(ts, ecg_integrated[:end_point], color='C0', lw=0.5, label='EKG')
    ax.set_title('Sygnał scałkowany')
    ax.set_xlabel('czas [s]')
    ax.set_ylabel('energia sygnału [a.u.]')
    ax.legend(loc='upper left')
    
    # ======== EKSTRAKCJA HR ===========
    t_hr, hr_data = get_hr(r_peaks, time_offset=offset)

    mask = (t_hr >= offset) & (t_hr < offset + window)
    ax = axs[4]
    ax.plot(t_hr[mask] - offset, hr_data[mask], color='C1', lw=1.2) 
    ax.set_title(f'HR (pierwsze {window}s EKG)')
    ax.set_xlabel('czas [s]')
    ax.set_ylabel('HR [BPM]')

    # ====== SYNCHRONICAZJA HR Z TEMP ======
    target_time = df_temp.index.to_numpy()
    hr_synchronized = resample_hr(t_hr, hr_data, target_time)

    # ===== WYNIKOWA DATAFRAME =====
    df_final = pd.DataFrame({
        'ts': target_time/60,
        'temp': df_temp['temperature'].to_numpy(),
        'hr': hr_synchronized
    })

    df_final = df_final.dropna().reset_index(drop=True)

    # Obliczenie rzeczywistego kroku próbkowania w sekundach (mediana chroni przed lukami)
    # df_final['ts'] jest w minutach, więc mnożymy przez 60
    dt_sec = np.median(np.diff(df_final['ts'])) * 60.0
    
    # Dynamiczne wyznaczenie okna (zabezpieczenie max(1, ...), żeby nie mieć okna 0)
    window_hr_rows = max(1, int(60 / dt_sec))   # Cel: okno 60-sekundowe
    window_temp_rows = max(1, int(300 / dt_sec)) # Cel: okno 5-minutowe (300s)

    df_final['hr'] = df_final['hr'].rolling(window=window_hr_rows, center=True, min_periods=1).mean()
    df_final['temp'] = df_final['temp'].rolling(window=window_temp_rows, center=True, min_periods=1).mean()

    
    
    ax = axs[5]
    ax.plot(df_final['ts'], df_final['hr'], label='HR', color='C1', lw=1.2)
    ax2 = ax.twinx()
    ax2.plot(df_final['ts'], df_final['temp'], label='temp', color='C2', lw=1.2)
    ax.legend(loc='upper left')
    ax2.legend(loc='lower right')
    ax.set_xlabel('czas [min]')
    ax.set_ylabel('HR [BPM]')
    ax2.set_ylabel(r'temperatura [$^\circ$C]')
    ax.set_title('HR i temperatura od czasu')
    # plt.tight_layout()


    script_dir = Path(__file__).parent.resolve()

    # ====  ZAPIS WYKRESÓW ====
    plots_dir = script_dir.parent / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)
    plot_file = plots_dir / f'preprocessing_plot_{idx:02d}.png'

    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"\n✅ Wykres zapisano w: {plot_file}")
    
    plt.show()

    # ===== ZAPIS DANYCH DO CSV =====
    out_dir = script_dir.parent / 'processed_data'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f'model_input_data{idx:02d}.csv'

    # Wyrzucenie pustych wierszy z przed startu EKG przed zapisem
    df_final.dropna().reset_index(drop=True).to_csv(out_file, index=False)
    
    print(f"\n✅ Preprocessing zakończony sukcesem!")
    print(f"✅ Zsynchronizowany plik zapisano w: {out_file}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Wyznaczanie HR z EKG i synchronizacja do temperatury')
    parser.add_argument('idx', type=int, help='indeks folderu z plikami: \n0 - GS, \n1 - JM, \n2 - MB, \n3 - PP')
    args = parser.parse_args()
    main(args.idx)