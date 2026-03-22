import numpy as np
import matplotlib.pyplot as plt


import numpy as np



def ellipse_points_manual(mx, my, sx, sy, rho, C=4.0, num=400):
    numerator = 2 * rho * sx * sy
    denominator = sx**2 - sy**2
    
    # atan2(y, x) возвращает угол 2*alpha
    alpha = 0.5 * np.arctan2(numerator, denominator)

    # 2. Собственные значения ковариационной матрицы (вручную)
    # Они определяют дисперсию вдоль главных осей
    term = np.sqrt((sx**2 - sy**2)**2 + 4 * (rho * sx * sy)**2)
    lambda1 = 0.5 * (sx**2 + sy**2 + term)
    lambda2 = 0.5 * (sx**2 + sy**2 - term)

    # 3. Полуоси (ИСПРАВЛЕНО: умножение вместо деления)
    # Длина полуоси пропорциональна среднеквадратическому отклонению вдоль оси
    a = np.sqrt(C * lambda1) 
    b = np.sqrt(C * lambda2)

    # 4. Параметрическое задание эллипса
    t = np.linspace(0, 2 * np.pi, num)
    xi = a * np.cos(t)
    eta = b * np.sin(t)

    # 5. Поворот на угол alpha
    u = xi * np.cos(alpha) - eta * np.sin(alpha)
    v = xi * np.sin(alpha) + eta * np.cos(alpha)

    # 6. Сдвиг в центр (математическое ожидание)
    x = mx + u
    y = my + v

    return x, y


def plot_scatter_with_ellipse(data, rho: int = None, C=5, title=""):
    x = data[:, 0]
    y = data[:, 1]

    mx = float(np.mean(x))
    my = float(np.mean(y))
    sx = float(np.std(x, ddof=1))
    sy = float(np.std(y, ddof=1))

    if rho is None:
        rho = float(np.corrcoef(x, y)[0, 1])

    ex, ey = ellipse_points_manual(mx, my, sx, sy, rho, C)

    plt.figure(figsize=(6, 6))
    plt.scatter(x, y, s=15, alpha=0.6, label="Выборка")
    plt.plot(ex, ey, linewidth=2, label="Эллипс")
    plt.scatter(mx, my, marker='x', s=100, label="Центр")
    plt.title(title)
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend()
    plt.grid(True)
    plt.axis('equal')
