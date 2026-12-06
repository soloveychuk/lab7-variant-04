import numpy as np
import matplotlib.pyplot as plt
import time
# Глобальні налаштування стилю звіту
plt.rcParams["figure.figsize"] = (12.5, 8.5)
plt.rcParams["font.size"] = 10 
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.linestyle"] = ":"
plt.rcParams["grid.alpha"] = 0.7

# 1. Генерація зашумленого сигналу
N = 256
T = 1.0
dt = T / N

t = np.linspace(0, T, N, endpoint=False)
x0 = 3.0 * np.sign(np.sin(2 * np.pi * 3 * t))
rng = np.random.default_rng(seed=4)
noise = rng.normal(0, 0.20, N)
x = x0 + noise

# Збереження та перевірка даних
np.savez("signal_data.npz", t=t, x=x, x0=x0)
data = np.load("signal_data.npz")
print("Перевірка збереження:", np.array_equal(data["t"], t) and np.array_equal(data["x"], x) and np.array_equal(data["x0"], x0))
data.close()

# 2. Пряме та обернене ДПФ
def dft_matrix(x: np.ndarray) -> np.ndarray:
    """Еталон векторизованого прямого ДПФ без циклів (через Broadcasting)."""
    N = x.size
    n = np.arange(N)
    k = n.reshape((N, 1))
    W = np.exp(-2j * np.pi * k * n / N)
    return W @ x
def idft_approx(X: np.ndarray, M: int) -> np.ndarray:
    """Відновлення дійсного сигналу за першими M гармоніками."""
    #1. Створено нульовий комплексний масив X_trunc такої ж форми, як X
    X_trunc = np.zeros_like(X, dtype=np.complex128)
    #2. Перенесено постійну складову X[0] та симетричні гармоніки [1:M+1] і [-M:]
    X_trunc[0] = X[0]
    X_trunc[1:M+1] = X[1:M+1]
    X_trunc[-M:] = X[-M:]
    #3. Виконано обернене перетворення і повернено дійсну частину (np.real)
    return np.real(np.fft.ifft(X_trunc))
# 3. Реалізація рекурсивного ШПФ
def fft_recursive(x: np.ndarray) -> np.ndarray:
    """Рекурсивний алгоритм ШПФ (Кулі — Тьюкі) для N = 2^p."""
    #Реалізовано базовий випадок (N <= 1) та рекурсивне розбиття на x[::2] і x[1::2]
    N = x.size # Визначення розміру масиву

    # Базовий випадок рекурсії
    if N <= 1:
        return x.astype(np.complex128)
    # Розбиття на парні та непарні індекси
    even = fft_recursive(x[::2])
    odd = fft_recursive(x[1::2])
    # Обчислення поворотних множників
    factor = np.exp(-2j * np.pi * np.arange(N // 2) / N) * odd
    # Об'єднання результатів
    return np.concatenate([even + factor, even - factor])

# Перевірка точності
X_dft = dft_matrix(x)
X_fft = fft_recursive(x)
X_ref = np.fft.fft(x)

print("Перевірка ДПФ:", np.allclose(X_dft, X_ref))
print("Перевірка ШПФ:", np.allclose(X_fft, X_ref))

# Створення тестового сигналу
N_test = 1024
t_test = np.linspace(0, T, N_test, endpoint=False)
x_test = 3.0 * np.sign(np.sin(2 * np.pi * 3 * t_test))

# Вимірювання часу ДПФ
start = time.perf_counter()
dft_matrix(x_test)
time_dft = time.perf_counter() - start

# Вимірювання часу ШПФ
start = time.perf_counter()
fft_recursive(x_test)
time_fft = time.perf_counter() - start

# Розрахунок прискорення
speedup = time_dft / time_fft
print(f"Час ДПФ: {time_dft:.6f} с")
print(f"Час ШПФ: {time_fft:.6f} с")
print(f"Прискорення: {speedup:.2f} разів")

# 4. Дослідження похибки апроксимації
M_values = np.arange(1, N // 2 + 1)
rmse_values = np.zeros(M_values.size)

for i, M in enumerate(M_values):
    x_rec = idft_approx(X_dft, M)
    rmse_values[i] = np.sqrt(np.mean((x - x_rec) ** 2))

# Пошук мінімального M із допустимою похибкою
RMSE_max = 0.45
M_opt = M_values[rmse_values <= RMSE_max][0]

M1 = 3
M2 = 15
# Відновлення сигналів для побудови графіків
x_rec1 = idft_approx(X_dft, M1)
x_rec2 = idft_approx(X_dft, M2)
x_rec_opt = idft_approx(X_dft, M_opt)

print(f"Оптимальна кількість гармонік: {M_opt}")
print(f"RMSE при M1: {rmse_values[M1 - 1]:.6f}")
print(f"RMSE при M2: {rmse_values[M2 - 1]:.6f}")
print(f"RMSE при M_opt: {rmse_values[M_opt - 1]:.6f}")

# 5. Візуалізація
fig, axes = plt.subplot_mosaic(
    [
        ["A", "A"],
        ["B", "C"],
        ["B", "D"]
    ],
    layout="constrained"
)
fig.suptitle(
    "Результати спектрального аналізу ШІМ-сигналу",
    fontsize=16,
    fontweight="bold"
)
# Перший графік
ax = axes["A"]

# Зашумлений сигнал
ax.scatter(t, x, s=10, color="gray", alpha=0.5, label="Зашумлений сигнал")

# Відновлений сигнал при M1
ax.plot(t, x_rec1, color="crimson", linestyle="--", label=f"M1 = {M1} (RMSE = {rmse_values[M1-1]:.2f})")

# Відновлений сигнал при M2
ax.plot(t, x_rec2, color="darkorange", linestyle="-.", label=f"M2 = {M2} (RMSE = {rmse_values[M2-1]:.2f})")

# Відновлений сигнал при M_opt
ax.plot(t, x_rec_opt, color="blue", linestyle="-", linewidth=2, label=f"M_opt = {M_opt} (RMSE = {rmse_values[M_opt-1]:.2f})")


ax.set_title("Часова область: сигнал та його апроксимація")
ax.set_xlabel("Час t, с")
ax.set_ylabel("Напруга U, В")
ax.set_xlim(0, T)
ax.legend(loc="upper right", ncol=2)

# Другий графік
fs= 1 / dt
frequencies = np.arange(N // 2 + 1) / T

amplitudes = 2 / N * np.abs(X_dft[:N // 2 + 1])

# Коригування постійної складової та частоти Найквіста
amplitudes[0] /= 2
amplitudes[-1] /= 2
ax = axes["B"]

ax.bar(frequencies, amplitudes, width=0.8, color="teal", edgecolor="darkslategray")

ax.set_title("Амплітудний спектр")
ax.set_xlabel("Частота, Гц")
ax.set_ylabel("Амплітуда, B")
ax.set_xlim(0, fs / 2)
ax.set_ylim(0, amplitudes.max() * 1.2)

# Позначення основної частоти
ax.annotate(
    "Основна частота: 3 Гц",
    xy=(3, amplitudes[3]),
    xytext=(20, amplitudes[3]),
    arrowprops=dict(arrowstyle="->"))

# Інформаційний блок
ax.text(
    0.98, 0.98,
    f"Верифікація та швидкодія (N = {N_test}):\n"
    f"Перевірка ДПФ: {np.allclose(X_dft, X_ref)}\n"
    f"Перевірка ШПФ: {np.allclose(X_fft, X_ref)}\n"
    f"Час ДПФ: {time_dft * 1000:.1f} мс\n"
    f"Час ШПФ: {time_fft * 1000:.1f} мс\n"
    f"Прискорення: {speedup:.2f}x",
    transform=ax.transAxes,
    ha="right",
    va="top",
    bbox=dict(facecolor="white", alpha=0.9)
)

# Графік 3
ax = axes["C"]

ax.plot(M_values, rmse_values, color="blue", linewidth=2, label="RMSE(M)")

ax.axhline(RMSE_max, color="red", linestyle="--", label=f"Поріг RMSE = {RMSE_max}")

# Позначення оптимальної точки
ax.scatter(M_opt, rmse_values[M_opt - 1], color="red", s=40, zorder=5)
ax.annotate(
    f"M_opt = {M_opt}",
    xy=(M_opt, rmse_values[M_opt - 1]),
    xytext=(M_opt - 25, 0.0001),
    arrowprops=dict(arrowstyle="->")
)

ax.set_yscale("log")
ax.set_title("Похибка апроксимації залежно від M")
ax.set_xlabel("Кількість гармонік M")
ax.set_ylabel("RMSE, В")
ax.set_xlim(1, N // 2)
ax.legend(loc="lower left")

# 4 графік

residuals = x - x_rec_opt

mu = np.mean(residuals)
sigma = np.std(residuals)

# Обчислення теоретичної кривої нормального розподілу
z = np.linspace(residuals.min(), residuals.max(), 300)
normal_distribution = (
    1 / (sigma * np.sqrt(2 * np.pi))* np.exp(-(z - mu)**2 / (2 * sigma**2))
)
ax = axes["D"]
ax.hist(residuals, bins=18, density=True, color="deepskyblue", edgecolor="white", alpha=0.7, label="Залишки")

ax.plot(z, normal_distribution, color="red", linewidth=2, label="Нормальний розподіл")

ax.set_title(f"Розподіл залишків при M_opt = {M_opt}")
ax.set_xlabel("Залишок e, В")
ax.set_ylabel("Густина ймовірності")
ax.legend(loc="upper right")

# Збереження та відображення графічного звіту
fig.savefig(
    "fourier_analysis_report.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()