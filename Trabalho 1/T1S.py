import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

C = np.array([1, 2])
A = np.array([[2, 0.5],
              [0.5, 1]])
b = np.array([5])

#    @brief: Retorna a função que define a superfície
def J(x):
    return (np.dot((x-C).T, np.dot(A, (x-C))) + b)

#   @brief: Retorna o gradiente de J(x)
def Grad(x):
    return (2 * np.dot(A, x - C))

#   @brief: Implementação do algoritmo
#     @params:
#        - x0: Ponto inicial
#        - alpha: Taxa de aprendizado
#        - K: Número de iterações
def GradientDescent(xk, yk, alpha, K):
    PointsHist = [[xk, yk, J([xk, yk])]]
    for k in range(K):
      gradiente = Grad([xk, yk])
      xk = xk - (alpha * gradiente[0])
      yk = yk - (alpha * gradiente[1])
      PointsHist.append([xk, yk, J([xk, yk])])
    return (np.array(PointsHist))

#   @brief: Plota a trajetória dos pontos que levaram até o mínimo da função
def PlotGradientDescent(x0, y0, alpha, K, Color, Label, ax, mood):
    PointsHist = GradientDescent(x0, y0, alpha, K)
    xk = PointsHist[:, 0]
    yk = PointsHist[:, 1]
    zk = PointsHist[:, 2]
    if mood == '2D':
      ax.plot(xk, yk, '-o', color=Color, label=Label)
    elif mood == '3D':
      ax.plot(xk, yk, zk, '-o', color=Color, label=Label)
      ax.legend()

def TestGradientDescent(ax, mood):
      PlotGradientDescent(-100, 100, 0.45, 100,
                          'red', 'α = 0.45 | x0 = (-100,100) | k = 100', ax, mood)

      PlotGradientDescent(100, 100, 0.25, 25,
                          'yellow', 'α = 0.25 | x0 = (100,100) | k = 25', ax, mood)

      PlotGradientDescent(-100, -100, 0.1, 25,
                          'green', 'α = 0.1 | x0 = (-100,-100) | k = 25', ax, mood)

      PlotGradientDescent(100, -100, 0.01, 200,
                          'blue', 'α = 0.01 | x0 = (100,-100) | k = 200', ax, mood)

#    @brief:
#    - add_subplot(): Cria uma "subimagem" dentro da figura
#    - plot_surface(): plota uma superfície 3D na figura (cmap=paletaDeCores)
def PlotSurface(fig, X, Y, Z):
    ax = fig.add_subplot(1, 2, 2, projection='3d')
    ax.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8)
    TestGradientDescent(ax, '3D')
    ConfGraph3D(ax, 'x', 'y', 'z', 'Descida de gradiente para J(x)')

def PlotLevelCurve(fig, X, Y, Z):
  ax = fig.add_subplot(1, 2, 1)
  plt.contour(X, Y, Z, levels=50, cmap='viridis')
  TestGradientDescent(ax, '2D')
  ConfGraph2D(ax, 'x', 'y', 'Curva de nível e Descida de gradiente para J(x)')


def PlotFigure():
    XYZ = GetSurface()
    fig = plt.figure(figsize=(8, 6))
    PlotLevelCurve(fig, XYZ[0], XYZ[1], XYZ[2])
    PlotSurface(fig, XYZ[0], XYZ[1], XYZ[2])

def ConfGraph3D(ax, x, y, z, title):
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_zlabel(z)
    ax.set_title(title)
    plt.legend()

def ConfGraph2D(ax, x, y, title):
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(title)
    ax.grid(True)

def GetSurface():
    X, Y = np.meshgrid(np.linspace(-100, 100, 100), np.linspace(-100, 100, 100))
    Z = np.zeros(X.shape)
    for line in range(len(X)):
        for column in range (len(Y)):
            x = np.array([X[line, column], Y[line, column]])
            Z[line, column] = J(x)
    return(np.array([X, Y, Z]))


PlotFigure()