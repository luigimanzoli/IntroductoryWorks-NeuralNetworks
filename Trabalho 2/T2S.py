import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def Himmelblau(x, y):
  return ( ((x**2 - y - 1)**2) + ((y**2 - 1)**2) + np.sin(3 * x) * np.sin(3 * y) )

def Grad(x, y):
    df_dx =  4*x*(x**2 - y - 1) + 3*np.cos(3 * x) * np.sin(3 * y)
    df_dy = -2*(x**2 - y - 1) + 4*y*(y**2 - 1) + 3*np.sin(3 * x) * np.cos(3 * y)
    return np.array([df_dx, df_dy])


def GradientDescent(xk, yk, alpha, K):
    PointsHist = [[xk, yk, Himmelblau(xk, yk)]]
    for k in range(K):
      gradiente = Grad(xk, yk)
      xk = xk - (alpha * gradiente[0])
      yk = yk - (alpha * gradiente[1])
      PointsHist.append([xk, yk, Himmelblau(xk, yk)])
    return (np.array(PointsHist))

def GetSurface():
  X, Y = np.meshgrid(np.linspace(-6, 6, 100), np.linspace(-6, 6, 100))
  Z = Himmelblau(X, Y)
  return(np.array([X, Y, Z]))

def PlotLevelCurve(fig, X, Y, Z):
  ax1 = fig.add_subplot(1, 2, 1)
  plt.contour(X, Y, Z, levels=50, cmap='viridis')
  PlotGradVector(ax1)
  TestGradientDescent(ax1, '2D')
  ConfGraph2D(ax1, 'x', 'y', 'Curva de nível e vetor gradiente')

def ConfGraph2D(ax, x, y, title):
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(title)

def PlotSurface(fig, X, Y, Z):
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    ax2.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8)
    TestGradientDescent(ax2, '3D')
    ConfGraph3D(ax2, 'x', 'y', 'z', 'Superfície e descida de gradiente')


def ConfGraph3D(ax, x, y, z, title):
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_zlabel(z)
    ax.set_title(title)
    plt.legend()

def TestGradientDescent(ax, mood):
      PlotGradientDescent(0, 0, 0.01, 10,
                          'orange', 'α = 0.01 | (x0, y0) = (0,0) | K = 10', ax, mood)
      PlotGradientDescent(-6, 6, 0.005, 1,
                          'red', 'α = 0.005 | (x0, y0) = (-6,6) | K = 1', ax, mood)
      PlotGradientDescent(6, 6, 0.0025, 15,
                          'yellow', 'α = 0.0025 | (x0, y0) = (6,6) | K = 15', ax, mood)
      PlotGradientDescent(6, -6, 0.001, 75,
                          'green', 'α = 0.001 | (x0, y0) = (6, -6) | K = 75', ax, mood)
      PlotGradientDescent(-6, -6, 0.0005, 100,
                          'blue', 'α = 0.0005 | (x0, y0) = (-6,-6) | K = 100 ', ax, mood)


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

def PlotGradVector(ax):
  X, Y = np.meshgrid(np.linspace(-6, 6, 10), np.linspace(-6, 6, 10))
  GradData = Grad(X, Y)
  ax.quiver(X, Y, -GradData[0], -GradData[1])

def PlotFigure():
    XYZ = GetSurface()
    fig = plt.figure(figsize=(12, 5))
    PlotLevelCurve(fig, XYZ[0], XYZ[1], XYZ[2])
    PlotSurface(fig, XYZ[0], XYZ[1], XYZ[2])

PlotFigure()