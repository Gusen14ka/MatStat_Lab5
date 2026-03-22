import numpy as np
from scipy.stats import spearmanr

def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Коэффициент корреляции Пирсона."""
    # На всякий случай проверка того, что величины не одинаковые иначе будет деление на ноль
    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    # np.corrcoef возвращет матрицы корреляций: на диагонали 1 (с.в. коррелируют сами себе), а на ij месте - коэф корреляции между i и j с.в.
    return float(np.corrcoef(x, y)[0, 1])


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Коэффициент корреляции Спирмена."""
    res = spearmanr(x, y) # возвращается объект результата, у которого есть поля: res.correlation — коэффициент Спирмена; res.pvalue — p-value (для проверки гипотезы о независимости)
    return float(res.correlation)


def quadrant_corr(x: np.ndarray, y: np.ndarray) -> float:
    """
    Квадрантный коэффициент корреляции.
    Используем медианы как центр разбиения на квадранты.
    """
    mx = np.median(x)
    my = np.median(y)

    sx = np.sign(x - mx)
    sy = np.sign(y - my)

    return float(np.mean(sx * sy))