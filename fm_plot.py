import sys
import os
import argparse
import csv
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from scipy.signal import find_peaks

# --- Аргументы командной строки ---
parser = argparse.ArgumentParser(description="Построение спектра RTL-SDR с выделением станций")
parser.add_argument("-f", "--file", type=str, required=True, help="Путь к CSV файлу")
parser.add_argument("-t", "--threshold", type=float, default=1.5,
                    help="Порог детекции пиков: среднее + X * стандартное отклонение (по умолчанию 1.5)")
parser.add_argument("-o", "--output", type=str, default="spectrum_full_marked.png",
                    help="Путь для сохранения графика (PNG)")
args = parser.parse_args()

csv_file = args.file
output_png = args.output
threshold_multiplier = args.threshold

# --- Подавление GTK-WARNING при запуске из консоли невозможно внутри скрипта ---
# Лучше запускать через оболочку с: python3 script.py 2>/dev/null

# --- Считываем данные ---
spectrum = defaultdict(list)

with open(csv_file, "r") as f:
    reader = csv.reader(f)
    for row in reader:
        if len(row) < 7:
            continue
        try:
            start_freq = float(row[2])
            stop_freq = float(row[3])
            bin_size = float(row[4])
            powers = list(map(float, row[6:]))
        except ValueError:
            continue

        bin_count = len(powers)
        freqs = np.linspace(start_freq, stop_freq, bin_count)

        for f_val, p_val in zip(freqs, powers):
            spectrum[f_val].append(p_val)

# --- Усреднение ---
all_freqs = np.array(sorted(spectrum.keys()))
avg_powers = np.array([np.mean(spectrum[f]) for f in all_freqs])

# --- Детекция пиков ---
threshold = np.mean(avg_powers) + threshold_multiplier * np.std(avg_powers)
peaks, _ = find_peaks(avg_powers, height=threshold, distance=5)

# --- Построение графика ---
plt.figure(figsize=(12, 6))
plt.plot(all_freqs / 1e6, avg_powers, color='blue', linewidth=1, label='Спектр')
plt.plot(all_freqs[peaks] / 1e6, avg_powers[peaks], 'ro', label='Станции')
for f, p in zip(all_freqs[peaks], avg_powers[peaks]):
    plt.text(f/1e6, p + 0.5, f"{f/1e6:.2f}", color='red', fontsize=8, rotation=45)

plt.title("Усреднённый спектр RTL-SDR с выделенными станциями")
plt.xlabel("Частота (МГц)")
plt.ylabel("Мощность (дБ)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(output_png, dpi=150)
plt.close()

print(f"График сохранён в {output_png}")
print(f"Найдено станций: {len(peaks)}")
