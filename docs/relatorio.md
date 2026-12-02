# Relatorio - Reconhecimento de Caracteres Chineses Manuscritos com CNNs

## 1. Introducao

O reconhecimento de caracteres manuscritos e uma tarefa classica de visao computacional,
com aplicacoes em digitalizacao de documentos, educacao e interfaces de escrita. O alfabeto
chines possui milhares de caracteres (hanzi), com grande variabilidade de tracos entre
escritores, o que torna a tarefa desafiadora.

Este trabalho desenvolve um prototipo de reconhecimento de caracteres chineses manuscritos
isolados utilizando uma Rede Neural Convolucional (CNN) implementada em PyTorch. O modelo
classifica imagens em **100 categorias** de caracteres frequentes e e avaliado por acuracia
e funcao de perda.

## 2. Objetivo

- Implementar, treinar e avaliar uma CNN simplificada para classificar imagens de caracteres
  chineses manuscritos.
- Restringir o problema a 100 classes, selecionadas entre os caracteres mais frequentes.
- Aplicar pre-processamento basico, aprendizado supervisionado, otimizacao e retropropagacao.
- Entregar um prototipo funcional: dada uma imagem, indicar a classe prevista.

## 3. Dataset

- **Fonte:** *Handwritten Chinese Character (Hanzi) Datasets* (Kaggle, autor Pascal Bliem),
  versao PNG do CASIA Offline Handwriting Database (NLPR/CASIA).
- **Caracteristicas:** milhares de amostras por caractere, produzidas por mais de mil escritores,
  organizadas por rotulo.
- **Uso neste trabalho:** subconjunto de 100 classes; o dataset completo nao e versionado por
  ocupar varios gigabytes. As imagens sao convertidas para tons de cinza e redimensionadas para
  64x64 antes do treino.
- **Limitacao conhecida:** a divisao e feita por amostras (nao por escritor), portanto o mesmo
  escritor pode aparecer em treino e teste, tornando a acuracia ligeiramente otimista.

## 4. Metodologia

### 4.1 Pre-processamento
- Conversao para escala de cinza e redimensionamento para 64x64.
- Normalizacao/escala dos pixels (conforme a geracao dos `.npy`).
- Divisao treino/validacao/teste (70/15/15).
- Data augmentation leve no treino (rotacao de ate 8 graus).

### 4.2 Arquitetura da CNN
A rede `ChineseCharacterCNN` e composta por blocos convolucionais seguidos de um classificador:

- 4 blocos convolucionais, cada um com `Conv2d(3x3) -> BatchNorm -> ReLU -> MaxPool(2)`.
  Canais: 1 -> 32 -> 64 -> 128 -> 256; a resolucao cai de 64x64 ate 4x4.
- Classificador: `Flatten -> Dropout(0.3) -> Linear(256*4*4 -> 512) -> ReLU -> Dropout(0.3) -> Linear(512 -> 100)`.
- A saida sao *logits* (sem softmax), treinados com `CrossEntropyLoss`.

### 4.3 Treinamento
- Otimizador: Adam (learning rate 5e-4).
- Funcao de perda: entropia cruzada.
- Epocas: 20 (configuravel em `train.py`).
- Selecao do melhor modelo pela acuracia de validacao; pesos salvos em `best_model.pth`.

### 4.4 Avaliacao
- Metricas: acuracia e loss no conjunto de teste.
- Matriz de confusao (contagens e normalizada) e relatorio por classe (precisao/recall/f1).
- Analise dos pares de caracteres mais confundidos.

## 5. Resultados

Modelo final: CNN treinada por 20 epocas. Treino/validacao referem-se a epoca de melhor
validacao (epoca 19); teste avaliado em 14.261 imagens.

| Metrica | Treino | Validacao | Teste |
|---|---|---|---|
| Acuracia | 98,33% | 98,30% | 97,14% |
| Loss     | 0,0525 | 0,0670 | 0,1230 |

Artefatos gerados por `src/evaluate.py` em `results/`: `metrics.json`, `curves_loss.png`,
`curves_accuracy.png`, `confusion_matrix.png`, `confusion_matrix_normalized.png`,
`classification_report.txt`, `confused_pairs.csv` e `predictions.csv`.

Principais confusoes: 为/力, 阁/阅, 抿/挽, 眩/瞎, 列/刘 (caracteres com tracos semelhantes).

- Curvas e matriz de confusao: `results/`
- Relatorio por classe: `results/classification_report.txt`
- Pares mais confundidos: `results/confused_pairs.csv`

## 6. Limitacoes

- Cobertura de apenas 100 classes entre milhares de caracteres existentes.
- CNN propositalmente simplificada, dado o prazo curto do projeto.
- Divisao por amostras e nao por escritor (possivel otimismo na acuracia).
- Dependencia de um pre-processamento consistente entre treino e inferencia.

## 7. Conclusao

O prototipo demonstra o fluxo completo de um pipeline de aprendizado profundo: preparacao dos
dados, definicao de uma CNN, treinamento supervisionado e avaliacao quantitativa. Os resultados
servem como base para trabalhos futuros com mais classes, arquiteturas mais profundas e
augmentation mais agressivo.

## 8. Referencias

- C.-L. Liu, F. Yin, D.-H. Wang, Q.-F. Wang. *CASIA Online and Offline Chinese Handwriting
  Databases*. Proc. ICDAR, Beijing, 2011, pp. 37-41.
- Dataset no Kaggle: https://www.kaggle.com/datasets/pascalbliem/handwritten-chinese-character-hanzi-datasets
- Base original (CASIA): http://www.nlpr.ia.ac.cn/databases/handwriting/Home.html
