import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Definindo as matrizes escolhidas para o problema

A = np.array([[2, 0.5],
              [0.5, 1]])
b = 5
C = np.array([1, 2])

# Importante ressaltar que, nesse código, para que ficasse mais didático, 
# foi espelhado o eixo x para formar uma superfície de forma a exemplificar melhor
# o conceito de descida de gradiente, mas, a função objetivo é apenas uma curva
# e não possui eixo y ainda que nesse exemplo fosse considerado um.

def J(x): # Definindo a função para a equação de superfície J(x)
  return (np.dot((x-C).T , np.dot(A, (x-C))) + b)

def ObterCurva(x):      # Encontrar valores da função J(x) para cada x, obtendo assim pontos para gerar uma curva
  y = []                # Inicializando y como um vetor vazio (?)
  for item in x:
    y.append(J(item))   # A cada valor de x, junta valores da função J(x) na variável y
  return (y)

def PlotCurva(fig):                                     # Plot do gráfico em 2D
  ax = fig.add_subplot(1,2,1)                           # Adicionando subplot pois este é um de dois gráficos
  x = np.linspace(-10,10,100)                           # Gerando pontos para x
  y = ObterCurva(x)                                     # Obtendo os valores da função J(x) para cada x
  ax.plot(x,y)
  ax.scatter(C[0], C[1], color = 'red', label = 'x*')   # C[0], C[1]???
  ConfigGrafico2D(ax, 'x', 'J(x)', 'Grafico de J(x)')

def ConfigGrafico2D(ax, x, y, title):
  ax.set_xlabel(x)
  ax.set_ylabel(y)
  ax.set_title(title)
  ax.grid(True)

def ObterSuperficie():                                                          # Criando uma malha de pontos para o plot da superfície
  X, Y = np.meshgrid( np.linspace(-100,100,100), np.linspace(-100,100,100) )    # Transforma vetores em uma matrizes de coordenadas
  Z = np.zeros(X.shape)                                                         # Cria uma array com o tamanho de X
  for linha in range(len(X)):
    for coluna in range(len(Y)):
      x = np.array([ X[linha,coluna], Y[linha,coluna] ])                        # Atribui um valor de x e y para formar a coordenada do ponto x
      Z[linha,coluna] = J(x)                                                    # Atribui o valor da função J(x) no ponto x
  return(np.array([X, Y, Z]))                                                   # Retorna uma array com uma matriz com as coordenadas X, Y, Z

def PlotSuperficie(fig):                                                        # Plot do gráfico em 3D/Superfície
  XYZ = ObterSuperficie()                                                       # Armazena os valores da Superfície em XYZ
  ax = fig.add_subplot(1, 2, 2, projection='3d')
  ax.plot_surface(XYZ[0], XYZ[1], XYZ[2], cmap='viridis', alpha=0.8)            # função do matplotlib para plotar superfícies fornecendo valores para as 3 dimensões
  ObterOtimoX(ax)                                                               # Obtendo valor ótimo de otimização
  ConfigGrafico3D(ax, 'x', 'y', 'z', 'Grafico de J(x)')

def ObterOtimoX(ax):
  OtimoX = C                                                                    # Valor ótimo sendo C como obtido analiticamente
  ax.scatter(OtimoX[0], OtimoX[1], J(OtimoX), color='red', s=100, label='x*')

def ConfigGrafico3D(ax, x, y, z, title):
  ax.set_xlabel(x)
  ax.set_ylabel(y)
  ax.set_zlabel(z)
  ax.set_title(title)
  plt.legend()

def PlotFigura():
  fig = plt.figure(figsize = (8, 6))
  PlotCurva(fig)
  PlotSuperficie(fig)
  plt.show()

#PlotFigura()


## Parte 2 - Descida de Gradiente


def GradJ(x): # Definindo o gradiente da função da superfície J(x)
  return(2 * np.dot(A, (x-C)))

def GradienteDescendente(xk, yk, alpha, K): # Aplicando o algoritmo de descida de gradiente

  # xk -> valores de x no momento presente
  # yk -> valores de y no momento presente
  # alpha -> coeficiente de aprendizagem
  # K -> número de iterações

  PointsHist = [[xk, yk, J([xk,yk])]]           # ???
  for k in range(K):
    gradiente = GradJ([xk, yk])                 # Valor do gradiente para pontos x e y
    xk = xk - (alpha*gradiente[0])
    yk = yk - (alpha*gradiente[1])
    PointsHist.append([xk, yk, J([xk, yk])])    # Juntando os valores na variável PointsHist a cada iteração

  return (np.array(PointsHist))                 # Saída sendo uma array com os valores de PointsHist

def PlotGradienteDescendente(x0, y0, alpha, K, Color, ax, mood):
  # x0 -> ponto inicial eixo x
  # y0 -> ponto inicial eixo y
  # ax -> ??
  # mood -> dimensão do gráfico

  PointsHist = GradienteDescendente(x0, y0, alpha, K)
  xk = PointsHist[:, 0]
  yk = PointsHist[:, 1]
  zk = PointsHist[:, 2]

  Label = f'α = {alpha:.2f}, x0 = ({x0},{y0}), k = {K}'

  if mood == '2d':
    ax.plot(xk, yk, '-o', color = Color, label = Label)
  elif mood == '3d':
    ax.plot(xk, yk, zk, '-o', color = Color, label = Label)
  ax.legend()

def TesteGradienteDescendente(ax, mood):
  PlotGradienteDescendente(-100,-100,0.2,5,'green',ax,mood)

def PlotSuperficieGrad(fig, X, Y, Z):
  ax = fig.add_subplot(1,2,2,projection = '3d')
  ax.plot_surface(X,Y,Z, cmap = 'viridis', alpha = 0.8)
  TesteGradienteDescendente(ax, '3d')
  ConfigGrafico3D(ax, 'x', 'y', 'z', 'Descida de Gradiente para J(x)')

def PlotCurvadeNivel(fig, X,Y,Z):
  ax = fig.add_subplot(1,2,1)
  plt.contour(X,Y,Z, levels = 50, cmap = 'viridis')
  TesteGradienteDescendente(ax, '2d')
  ConfigGrafico2D(ax, 'x', 'y', 'Curva de nível e Descida de Gradiente para J(x)')

def PlotFiguraGrad():
  XYZ = ObterSuperficie()
  fig = plt.figure(figsize=(8,6))
  PlotCurvadeNivel(fig, XYZ[0], XYZ[1], XYZ[2])
  PlotSuperficieGrad(fig, XYZ[0], XYZ[1], XYZ[2])
  plt.show()

PlotFiguraGrad()