import numpy as np
import matplotlib.pyplot as plt
import time
# Глобальні налаштування стилю звіту
plt.rcParams["figure.figsize"] = (12.5, 8.5)
plt.rcParams["font.size"] = 10 
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.linestyle"] = ":"
plt.rcParams["grid.alpha"] = 0.7

N = 256
T = 1.0
dt = T / N

t = np.linspace(0, T, N, endpoint=False)
x0 = 3.0 * np.sign(np.sin(2 * np.pi * 3 * t))
rng = np.random.default_rng(seed=4)
noise = rng.normal(0, 0.20, N)
x = x0 + noise
np.savez("signal_data.npz", t=t, x=x, x0=x0)
data = np.load("signal_data.npz")
print("Перевірка збереження:", np.array_equal(data["t"], t) and np.array_equal(data["x"], x) and np.array_equal(data["x0"], x0))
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