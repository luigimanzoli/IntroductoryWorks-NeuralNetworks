import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def J(x,y): # Definindo a função para a equação de superfície J(x)
  return ( (x**2 - y - 1)**2 + (y**2 - 1)**2 + np.sin(3 * x) * np.sin(3 * y) )

def GradJ(x,y): # Definindo o gradiente da função da superfície J(x)
  dx =  4*x*(x**2 - y - 1) + 3*np.cos(3 * x) * np.sin(3 * y)
  dy = -2*(x**2 - y - 1) + 4*y*(y**2 - 1) + 3*np.sin(3 * x) * np.cos(3 * y)
  return np.array([dx, dy])

def ObterSuperficie():                                                          # Criando uma malha de pontos para o plot da superfície
  X, Y = np.meshgrid( np.linspace(-6,6,100), np.linspace(-6,6,100) )    # Transforma vetores em uma matrizes de coordenadas
  Z = J(X, Y)                                                                   # Cria uma array com o tamanho de X                                                   # Atribui o valor da função J(x) no ponto x
  return(np.array([X, Y, Z]))                                                 

def ConfigGrafico3D(ax, x, y, z, title):
  ax.set_xlabel(x)
  ax.set_ylabel(y)
  ax.set_zlabel(z)
  ax.set_title(title)
  plt.legend()


def GradienteDescendente(xk, yk, alpha, K): # Aplicando o algoritmo de descida de gradiente

  # xk -> valores de x no momento presente
  # yk -> valores de y no momento presente
  # alpha -> coeficiente de aprendizagem
  # K -> número de iterações

  HistoricoPontos = [[xk, yk, J(xk,yk)]]           # Matriz com histórico de pontos
  for k in range(K):
    gradiente = GradJ(xk, yk)                 # Valor do gradiente para pontos x e y
    xk = xk - (alpha*gradiente[0])
    yk = yk - (alpha*gradiente[1])
    HistoricoPontos.append([xk, yk, J(xk, yk)])    # Juntando os valores na variável HistoricoPontos a cada iteração

  return (np.array(HistoricoPontos))                 # Saída sendo uma array com os valores de HistoricoPontos

def PlotGradienteDescendente(x0, y0, alpha, K, Color, ax, mood):
  # x0 -> ponto inicial eixo x
  # y0 -> ponto inicial eixo y
  # ax -> Subfigura definida
  # mood -> dimensão do gráfico

  HistoricoPontos = GradienteDescendente(x0, y0, alpha, K)
  xk = HistoricoPontos[:, 0]
  yk = HistoricoPontos[:, 1]
  zk = HistoricoPontos[:, 2]

  Label = f'α = {alpha:.2f}, x0 = ({x0},{y0}), k = {K}'

  if mood == '2d':
    ax.plot(xk, yk, '-o', color = Color, label = Label)
  elif mood == '3d':
    ax.plot(xk, yk, zk, '-o', color = Color, label = Label)
    ax.legend()

def TesteGradienteDescendente(ax, mood):
  PlotGradienteDescendente(0,0,0.02,15,'green',ax,mood)

def PlotCurvadeNivel(fig, X,Y,Z):
  ax1 = fig.add_subplot(1, 2, 1)
  plt.contour(X, Y, Z, levels=50, cmap='viridis')
  PlotVetorGradiente(ax1)
  TesteGradienteDescendente(ax1, '2d')
  ConfigGrafico2D(ax1, 'x', 'y', 'Curva de nível e vetor gradiente')

def ConfigGrafico2D(ax, x, y, title):
  ax.set_xlabel(x)
  ax.set_ylabel(y)
  ax.set_title(title)

def PlotSuperficieGrad(fig, X, Y, Z):
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    ax2.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8)
    TesteGradienteDescendente(ax2, '3d')
    ConfigGrafico3D(ax2, 'x', 'y', 'z', 'Superfície e descida de gradiente')

def PlotVetorGradiente(ax):
  X, Y = np.meshgrid(np.linspace(-6, 6, 10), np.linspace(-6, 6, 10))
  DadosGradiente = GradJ(X, Y)
  ax.quiver(X, Y, -DadosGradiente[0], -DadosGradiente[1])

def PlotFiguraGrad():
  XYZ = ObterSuperficie()
  fig = plt.figure(figsize=(12,5))
  PlotSuperficieGrad(fig, XYZ[0], XYZ[1], XYZ[2])
  PlotCurvadeNivel(fig, XYZ[0], XYZ[1], XYZ[2])
  plt.show()

PlotFiguraGrad()