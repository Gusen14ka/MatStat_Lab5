import numpy as np

"""Генерация выборки из N(0, 0, 1, 1, rho)."""
def bivariate_normal(n: int, rho: float, rng: np.random.Generator) -> np.ndarray:
    mean = np.array([0.0, 0.0])
    cov = np.array([
        [1.0, rho],
        [rho, 1.0]
    ])
    return rng.multivariate_normal(mean, cov, n)

"""Генерация смеси 0.9 * N(0,0,1,1,0.9) + 0.1 * N(0,0,10,10,-0.9)"""
def bivariate_mix(n: int, rng: np.random.Generator) -> np.ndarray:
    mean = [0.0, 0.0]
    p1 = 0.9
    labels = rng.random(n) < p1 # Массив из bool: true -> случайная величина из первого слагаемого в смеси
    
    # Подготавливаем массив для случайных величин
    x = np.empty((n, 2), dtype=float)

    # Вычисляем число значений относяшимся к соответсвующим слагаемым в смеси
    n1 = int(labels.sum())
    n2 = n - n1

    # Составляем ковариационные матрицы для слагаемых смеси
    cov1 = np.array([
        [1, 0.9],
        [0.9, 1]
    ])
    cov2 = np.array([
        [100, -90],
        [-90, 100]
    ])

    # Заполняем массив значений с.в.
    if n1 > 0:
        x[labels] = rng.multivariate_normal(mean, cov1, n1)
    if n2 > 0:
        x[~labels] = rng.multivariate_normal(mean, cov2, n2)

    return x
