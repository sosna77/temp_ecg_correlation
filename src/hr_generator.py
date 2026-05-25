import re
from datetime import datetime
import numpy as np
import pandas as pd
from pathlib import Path
import argparse
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, convolve, find_peaks, medfilt
from scipy.interpolate import interp1d

def calculate_time_offset(temp_path, ecg_path):
    """
    Automatycznie wyciąga daty z nazw plików i oblicza różnicę w sekundach.
    """
    temp_name = Path(temp_path).name
    ecg_name = Path(ecg_path).name
    
    # Szuka: YYYY-MM-DD_HH-MM-SS
    temp_match = re.search(r'(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})', temp_name)
    # Szuka: YYYY-MM-DD-HH-MM-SS bezpośrednio przed rozszerzeniem .csv
    ecg_match = re.search(r'(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})\.csv', ecg_name)
    
    if not temp_match or not ecg_match:
        raise ValueError(f"Nie udało się sparsować dat z nazw plików:\nTemp: {temp_name}\nEKG: {ecg_name}")
        
    temp_dt = datetime.strptime(temp_match.group(1), "%Y-%m-%d_%H-%M-%S")
    ecg_dt = datetime.strptime(ecg_match.group(1), "%Y-%m-%d-%H-%M-%S")
    
    # Różnica czasu w sekundach (EKG start - Temp start)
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
    return peaks / fs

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
        '/home/sosna/sosna_docs/programming_projects/temp_ecg_correlation/raw_data/MB_2025-10-31-9-40-21/EKG-2025-11-06-09-44-06.csv',
        '/home/sosna/sosna_docs/programming_projects/temp_ecg_correlation/raw_data/PP_2025-10-30-9-28-27/EKG_2025-10-30-2025-09-28-10.csv'
    ]
    temp_paths = [
        '/home/sosna/sosna_docs/programming_projects/temp_ecg_correlation/raw_data/GS_2025-11-05-9-27-30/2025-11-05_09-05-29+1_WYQKBC_temperature_GS.csv',
        '/home/sosna/sosna_docs/programming_projects/temp_ecg_correlation/raw_data/JM-2025-11-06-9-44-23/2025-11-06_08-42-29+1_WYQKBC_temperature.csv',
        '/home/sosna/sosna_docs/programming_projects/temp_ecg_correlation/raw_data/MB_2025-10-31-9-40-21/2025-10-31_08-51-05+1_WYQKBC_temperature_MB.csv',
        '/home/sosna/sosna_docs/programming_projects/temp_ecg_correlation/raw_data/PP_2025-10-30-9-28-27/2025-10-30_08-42-19+1_WYQKBC_temperature_PPcsv'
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
    fig, axs = plt.subplots(2, 3, figsize=(18,12))
    axs = axs.flatten()
    
    window = 5          
    end_point = window * 500
    ts = np.linspace(0, window, len(ecg[:end_point]))

    ecg_filtered = apply_bandpass_filter(ecg)
    axs[0].plot(ts, ecg_filtered[:end_point])
    axs[0].set_title('Filtr Butterwortha')

    ecg_diff = ecg_differentiate(ecg_filtered)
    axs[1].plot(ts, ecg_diff[:end_point])
    axs[1].set_title('Sygnał zróżniczkowany')

    ecg_squared = ecg_diff**2
    axs[2].plot(ts, ecg_squared[:end_point])
    axs[2].set_title('Sygnał skwadracony')

    ecg_integrated = moving_window_integration(ecg_squared)
    axs[3].plot(ts, ecg_integrated[:end_point])
    axs[3].set_title('Sygnał scałkowany')
    
    # ======== EKSTRAKCJA HR ===========
    r_peaks = peak_finding(ecg_integrated)
    t_hr, hr_data = get_hr(r_peaks, time_offset=offset)

    mask = (t_hr >= offset) & (t_hr < offset + window)
    axs[4].plot(t_hr[mask] - offset, hr_data[mask]) 
    axs[4].set_title(f'HR (pierwsze {window}s EKG)')

    # ====== SYNCHRONICAZJA HR Z TEMP ======
    target_time = df_temp.index.to_numpy()
    hr_synchronized = resample_hr(t_hr, hr_data, target_time)

    # ===== WYNIKOWA DATAFRAME =====
    df_final = pd.DataFrame({
        'ts': target_time,
        'temp': df_temp['temperature'].to_numpy(),
        'hr': hr_synchronized
    })

    df_final_plot = df_final.dropna().reset_index(drop=True)
    
    axs[5].plot(df_final_plot['ts'], df_final_plot['hr'], label='HR', color='C1')
    ax2 = axs[5].twinx()
    ax2.plot(df_final_plot['ts'], df_final_plot['temp'], label='temp', color='C2')
    axs[5].legend(loc='upper left')
    ax2.legend(loc='upper right')
    plt.tight_layout()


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