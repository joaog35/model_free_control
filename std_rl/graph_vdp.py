import numpy as np
import matplotlib.pyplot as plt

# Parâmetros
mu = .15
omega = 1.0

# Malha de pontos
x = np.linspace(-3, 3, 100)
y = np.linspace(-3, 3, 100)

X, Y = np.meshgrid(x, y)

# Função original
F = mu * (1 - X**2) * Y - omega**2 * X

# Plano tangente na origem
T = -omega**2 * X + mu * Y

# Gráfico 3D
fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(111, projection="3d")

# Superfície da função
ax.plot_surface(
    X, Y, F,
    cmap="viridis",
    alpha=0.75,
    edgecolor="none"
)

# Plano tangente
ax.plot_surface(
    X, Y, T,
    color="orange",
    alpha=0.35,
    edgecolor="none"
)

# Ponto de tangência
ax.scatter(0, 0, 0, color="red", s=60, label="Origem")

ax.set_xlabel(r"$x$")
ax.set_ylabel(r"$y$")
ax.set_zlabel(r"$z$")
ax.set_title(r"Superfície $f(x,y)$ e plano tangente na origem")

ax.legend()

plt.tight_layout()
plt.show()