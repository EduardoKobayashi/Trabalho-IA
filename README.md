# Reconhecimento de Caracteres Chineses Manuscritos com Redes Neurais Convolucionais

Este trabalho desenvolve um protótipo de reconhecimento de caracteres chineses manuscritos usando uma Rede Neural Convolucional (CNN) em PyTorch, treinada para classificar 100 categorias de caracteres. O modelo é avaliado por acurácia e função de perda e alcança cerca de 97% de acurácia no conjunto de teste, resultando em um sistema capaz de identificar a classe de uma imagem de caractere manuscrito.

---

## Objetivo e escopo

- Implementar, treinar e avaliar uma CNN simplificada para classificar imagens de caracteres chineses manuscritos isolados.
- Restringir o problema a **100 classes**, escolhidas de modo a garantir ao menos 500 imagens por caractere.
- Aplicar pré-processamento básico (conversão para escala de cinza, redimensionamento e escala dos pixels), aprendizado supervisionado, otimização e retropropagação do erro (*backpropagation*).
- Entregar um protótipo funcional: dada uma imagem de um caractere, o sistema indica a classe prevista.

O escopo se concentra em **implementação, treinamento e avaliação inicial** do modelo, priorizando a compreensão dos conceitos fundamentais de redes neurais convolucionais.

## Dataset e pré-processamento

**Handwritten Chinese Character (Hanzi) Datasets** (Kaggle, autor Pascal Bliem)
Link: https://www.kaggle.com/datasets/pascalbliem/handwritten-chinese-character-hanzi-datasets

Versão em PNG do CASIA Offline Handwriting Database, criado pelo National Laboratory of Pattern Recognition (NLPR) do Institute of Automation of Chinese Academy of Sciences (CASIA). As amostras foram produzidas por 1.020 escritores. O dataset original já vem organizado em pastas `Train` e `Test`.

Etapas realizadas em notebook:

1. **Exploração da estrutura** do dataset (pastas `Train` e `Test`, uma subpasta por caractere).
2. **Seleção das 100 classes**, garantindo ao menos 500 imagens por caractere.
3. **Mapeamento de classes:** um arquivo `classes.json` associa cada caractere a um índice numérico (0 a 99).
4. **Padronização das imagens:** as imagens variavam em resolução, então foram convertidas de RGB para escala de cinza (1 canal), redimensionadas para **64x64** e divididas por 255, ficando com valores entre 0 e 1 (fundo branco, traços escuros; média de pixel em torno de 0,93).
5. **Organização em arquivos NumPy**, separados em treino, validação e teste.

| Conjunto | Imagens | Por classe (aprox.) |
|---|---|---|
| Treino | 40.000 | 400 |
| Validação | 10.000 | 100 |
| Teste | 14.261 | 143 |

## Modelo

Arquivo: `src/model.py` (`ChineseCharacterCNN`). A rede tem **4 blocos convolucionais** seguidos de um **classificador com 2 camadas lineares**, totalizando 6 camadas com pesos aprendidos e cerca de 2,5 milhões de parâmetros.

Cada bloco convolucional aplica, em sequência:

```
Conv2d (3x3, padding=1) -> BatchNorm2d -> ReLU -> MaxPool2d(2)
```

| Etapa | Formato da saída (por imagem) |
|---|---|
| Entrada | 1 x 64 x 64 |
| Bloco 1 (32 filtros) | 32 x 32 x 32 |
| Bloco 2 (64 filtros) | 64 x 16 x 16 |
| Bloco 3 (128 filtros) | 128 x 8 x 8 |
| Bloco 4 (256 filtros) | 256 x 4 x 4 |
| `Flatten` | 4096 |
| `Dropout(0.3)` e `Linear` + `ReLU` | 512 |
| `Dropout(0.3)` e `Linear` | 100 (uma nota por classe) |

Pontos principais:

- **Convolução:** filtros 3x3, aprendidos no treinamento, percorrem a imagem e detectam padrões locais (traços, curvas, cantos). O mesmo filtro é reutilizado em todas as posições, o que reduz o número de parâmetros.
- **Pooling:** o `MaxPool2d` mantém o maior valor de cada janela 2x2, reduz a dimensão dos mapas à metade e torna a rede menos sensível a pequenos deslocamentos dos traços.
- **BatchNorm:** padroniza as ativações de cada canal (subtrai a média e divide pelo desvio padrão do lote) e foi essencial para o modelo começar a aprender (ver [Resultados](#resultados)).
- **ReLU:** introduz a não linearidade que permite aprender formas complexas.
- **Dropout:** reduz o risco de overfitting no classificador.

## Treinamento

Arquivo: `src/train.py`.

| Configuração | Valor |
|---|---|
| Função de perda | Entropia cruzada (`CrossEntropyLoss`) |
| Otimizador | Adam |
| Taxa de aprendizado | 5e-4 |
| Épocas | 20 |
| Tamanho do lote | definido em `src/dataset.py` (`BATCH_SIZE`) |
| Dispositivo | Escolhido automaticamente (`mps`, `cuda` ou `cpu`) |

A cada época, o script treina com o conjunto de treino, mede a loss e a acurácia no conjunto de validação (sem atualizar pesos) e salva em `src/best_model.pth` os pesos da época com a **melhor acurácia de validação**. O conjunto de teste só é usado na avaliação final (`evaluate.py`).

O arquivo `best_model.pth` guarda apenas os pesos (`state_dict`); para usá-lo, é preciso criar `ChineseCharacterCNN` e carregar os pesos. Rodar o treino novamente sobrescreve o arquivo.

## Resultados

Modelo final: CNN treinada por 20 épocas. As métricas de treino/validação referem-se à época de melhor validação (época 19); o teste foi medido nas 14.261 imagens do conjunto de teste.

| Métrica | Treino | Validação | Teste |
|---|---|---|---|
| Acurácia | 98,33% | 98,30% | 97,14% |
| Loss | 0,0525 | 0,0670 | 0,1230 |

- Curvas de loss e acurácia: `results/curves_loss.png` e `results/curves_accuracy.png`
- Matriz de confusão: `results/confusion_matrix.png` e `results/confusion_matrix_normalized.png`
- Relatório por classe: `results/classification_report.txt`
- Pares de caracteres mais confundidos: `results/confused_pairs.csv`
- Previsões por amostra: `results/predictions.csv`

**Sem overfitting:** treino e validação terminaram com acurácias praticamente iguais. A acurácia de teste é um pouco menor que a de validação, o que é esperado, porque a validação foi usada para escolher a melhor época.

**Classes mais difíceis:** quase todas as classes ficam entre 0,94 e 1,00 de F1. As mais baixas são 列 (precisão 0,76, F1 0,86), 刘 (recall 0,83, F1 0,90) e 咒 (precisão 0,86, F1 0,92). Uma hipótese é que 刘 seja confundido com 列, por compartilharem o mesmo componente; isso deve ser confirmado em `results/confused_pairs.csv`.

### A primeira tentativa de treinamento falhou

A primeira versão (3 blocos convolucionais sem BatchNorm, uma única camada linear, 10 épocas, taxa de aprendizado 1e-3) manteve a acurácia de validação em exatamente **1,00%** e a loss em **4,6052**, que é ln(100), o valor de um modelo que dá a mesma resposta para qualquer imagem.

Um teste em que a rede memorizou um lote de 32 imagens (a loss foi a zero em cerca de 40 passos, em CPU e na GPU) mostrou que o código, a loss e o otimizador estavam corretos. A hipótese mais provável é que a predominância de fundo branco nas imagens, combinada com a ausência de normalização entre as camadas, deixou muitos filtros com saída negativa sobre o fundo; a ReLU zerava esses valores, o gradiente se anulava e os neurônios deixavam de ser atualizados ("neurônios mortos"). Essa explicação é coerente com os sintomas, mas não foi testada diretamente.

A correção combinou várias mudanças: **BatchNorm após cada convolução**, quarto bloco convolucional, camada oculta de 512 neurônios, Dropout e taxa de aprendizado menor. Com elas, a acurácia de validação chegou a 91,49% já na primeira época. Como as mudanças foram feitas juntas, o efeito de cada uma isoladamente não foi medido; o BatchNorm é a explicação mais plausível para a recuperação.

## Como executar

Os scripts devem ser executados de dentro da pasta `src/`.

**1. Instalar dependências**

```bash
pip install -r requirements.txt
```

Dependências principais: `torch`, `torchvision`, `numpy`, `matplotlib`, `scikit-learn`, `seaborn`, `tqdm` e `pillow`.

**2. Colocar os dados**

Coloque os arquivos `.npy` e o `classes.json` em `chinese-character-dataset/`, na raiz do repositório (veja [Dataset e pré-processamento](#dataset-e-pré-processamento)). Eles são gerados pelo notebook de preparação a partir do dataset do Kaggle, ou podem ser obtidos com o grupo.

**3. Treinar**

```bash
cd src
python train.py
```

Gera `src/best_model.pth`.

**4. Avaliar no conjunto de teste**

```bash
python evaluate.py
```

Salva métricas, relatório por classe, matrizes de confusão, previsões e pares confundidos em `results/`.

**5. Gerar as curvas de treino**

```bash
python plot_history.py
```

Lê `results/history.csv` (colunas `epoch,train_loss,train_acc,val_loss,val_acc`) e salva os gráficos em `results/`.

**6. Prever a classe de uma imagem**

```bash
python hand_draw_notebook.py
```

## Limitações

- O dataset é dividido por amostras e não por escritor, então o mesmo escritor pode aparecer em treino e teste, o que pode tornar a acurácia ligeiramente otimista.
- O modelo cobre apenas **100 classes** entre milhares de caracteres existentes, e sempre responde com uma delas, mesmo para caracteres desconhecidos.
- As probabilidades exibidas na demonstração não são medidas confiáveis de certeza: o treino com entropia cruzada tende a deixar o modelo superconfiante.
- A arquitetura e os hiperparâmetros (número de blocos e filtros, Dropout, taxa de aprendizado) seguem práticas comuns e **não foram otimizados nem comparados com alternativas**.
- As mudanças que resolveram a falha inicial foram aplicadas juntas, sem experimento de ablação.
- A semente aleatória não é fixada: execuções repetidas dão resultados ligeiramente diferentes, e o resultado reportado vem de uma única execução.
- A CNN é propositalmente simplificada, dado o prazo do projeto.
- O grupo não possui conhecimento de língua chinesa; a seleção de classes e a análise de erros foram feitas por critérios objetivos (número de imagens e comparação visual).
