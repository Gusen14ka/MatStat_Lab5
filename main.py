from distributions import *
from calculation import *
from plotting import plot_scatter_with_ellipse
import matplotlib.pyplot as plt

rho_mix = -0.7514

def main():
    sample_size = [20, 60, 100]
    rhos = [0, 0.5, 0.9]

    n_exp = 1000

    rng = np.random.default_rng(42)

    print("===== Двумерное нормальное =====")
    print()

    for rho in rhos:
        for n in sample_size:
            pearsons = np.empty(n_exp, dtype=float)
            spearmans = np.empty(n_exp, dtype=float)
            quadrants = np.empty(n_exp, dtype=float)
            first_sample =[]

            for i in range(n_exp):
                sample = bivariate_normal(n, rho, rng)
                if i == 0:
                    first_sample = sample.copy()
                x = sample[:, 0]
                y = sample[:, 1]

                pearsons[i] = pearson_corr(x, y)
                spearmans[i] = spearman_corr(x, y)
                quadrants[i] = quadrant_corr(x, y)

            pearson_m = float(np.mean(pearsons))
            pearson_d = float(np.nanvar(pearsons, ddof=1))
            spearman_m = float(np.mean(spearmans))
            spearman_d = float(np.nanvar(spearmans, ddof=1))
            quadrant_m = float(np.mean(quadrants))
            quadrant_d = float(np.nanvar(quadrants, ddof=1))
            print(f"sample size={n}, rho={rho}")
            print(f"pearson_m={pearson_m:.4f}, pearson_d={pearson_d:.4f}, |rho - pear|={abs(pearson_m - rho):.4f}")
            print(f"spearman_m={spearman_m:.4f}, spearman_d={spearman_d:.4f} |rho - spear|={abs(spearman_m - rho):.4f}")
            print(f"quadrant_m={quadrant_m:.4f}, quadrant_d={quadrant_d:.4f} |rho - quad|={abs(quadrant_m - rho):.4f}")
            print()

            plot_scatter_with_ellipse(first_sample, rho=rho, title = f"Дувемерное нормальное, ρ={rho}, n={n}")

    print("===== Двумерная смесь =====")
    print()

    for n in sample_size:
        pearsons = np.empty(n_exp, dtype=float)
        spearmans = np.empty(n_exp, dtype=float)
        quadrants = np.empty(n_exp, dtype=float)
        first_sample =[]

        for i in range(n_exp):
            sample = bivariate_mix(n, rng)
            if i == 0:
                first_sample = sample.copy()
            x = sample[:, 0]
            y = sample[:, 1]

            pearsons[i] = pearson_corr(x, y)
            spearmans[i] = spearman_corr(x, y)
            quadrants[i] = quadrant_corr(x, y)

        pearson_m = float(np.mean(pearsons))
        pearson_d = float(np.nanvar(pearsons, ddof=1))
        spearman_m = float(np.mean(spearmans))
        spearman_d = float(np.nanvar(spearmans, ddof=1))
        quadrant_m = float(np.mean(quadrants))
        quadrant_d = float(np.nanvar(quadrants, ddof=1))
        print(f"sample size={n}")
        print(f"pearson_m={pearson_m:.4f}, pearson_d={pearson_d:.4f}, |rho - pear|={abs(pearson_m - rho_mix):.4f}")
        print(f"spearman_m={spearman_m:.4f}, spearman_d={spearman_d:.4f}, |rho - spear|={abs(spearman_m - rho_mix):.4f}")
        print(f"quadrant_m={quadrant_m:.4f}, quadrant_d={quadrant_d:.4f}, |rho - quad|={abs(quadrant_m - rho_mix):.4f}")
        print()

        plot_scatter_with_ellipse(first_sample, title = f"Дувемерная смесь, n={n}")
    plt.show()
if __name__ == "__main__":
    main()