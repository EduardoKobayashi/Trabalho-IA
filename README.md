# Reconhecimento de Caracteres Chineses Manuscritos com Redes Neurais Convolucionais

Este trabalho desenvolve um protótipo de reconhecimento de caracteres chineses manuscritos usando uma Rede Neural Convolucional (CNN) em PyTorch, treinada para classificar 100 categorias de caracteres. O modelo é avaliado por acurácia e função de perda, resultando em um sistema capaz de identificar a classe de uma imagem de caractere manuscrito.

---

## Sumário

1. [Objetivo e escopo](#objetivo-e-escopo)
2. [Dataset](#dataset)
3. [Equipe e responsabilidades](#equipe-e-responsabilidades)
4. [Planejamento (2 dias)](#planejamento-2-dias)
5. [Estrutura do repositório](#estrutura-do-repositório)
6. [Como executar](#como-executar)
7. [Resultados](#resultados)
8. [Limitações](#limitações)
9. [Fluxo de trabalho com Git](#fluxo-de-trabalho-com-git)
10. [Referências](#referências)

---

## Objetivo e escopo

- Implementar, treinar e avaliar uma CNN simplificada para classificar imagens de caracteres chineses manuscritos isolados.
- Restringir o problema a **100 classes**, selecionadas entre os caracteres chineses mais frequentes.
- Aplicar pré-processamento básico (redimensionamento e normalização), aprendizado supervisionado, otimização e retropropagação do erro (*backpropagation*).
- Entregar um protótipo funcional: dada uma imagem de um caractere, o sistema indica a classe prevista.

O escopo se concentra em **implementação, treinamento e avaliação inicial**, priorizando a compreensão dos conceitos fundamentais de CNNs.

## Dataset

**Handwritten Chinese Character (Hanzi) Datasets** (Kaggle, autor Pascal Bliem)
Link: https://www.kaggle.com/datasets/pascalbliem/handwritten-chinese-character-hanzi-datasets

Versão em PNG do CASIA Offline Handwriting Database, criado pelo National Laboratory of Pattern Recognition (NLPR) do Institute of Automation of Chinese Academy of Sciences (CASIA). As amostras foram produzidas por 1.020 escritores. As imagens estão organizadas em pastas nomeadas pelo rótulo.

> O dataset **não é versionado** neste repositório (ocupa vários GB). Veja [Como executar](#como-executar) para obtê-lo.

## Equipe e responsabilidades

| Integrante | Papel | Responsabilidades | Arquivos principais |
|---|---|---|---|
| **Integrante 1** — _nome_ | Dados | Obter o dataset, selecionar as 100 classes, limitar amostras por classe, organizar as pastas e gerar o mapeamento índice → caractere. Inspeção visual das amostras. | `src/prepare_data.py`, `notebooks/01_exploracao_dados.ipynb` |
| **Integrante 2** — _nome_ | Pré-processamento | Transformações (redimensionamento, escala de cinza, normalização), divisão treino/validação/teste (70/15/15), `DataLoader`s e data augmentation leve. | `src/dataset.py` |
| **Integrante 3** — _nome_ | Modelo e treino | Arquitetura da CNN, função de perda, otimizador, loop de treinamento, ajuste de hiperparâmetros e salvamento dos pesos. | `src/model.py`, `src/train.py` |
| **Integrante 4** — _nome_ | Avaliação e documentação | Métricas (acurácia, loss), curvas de treino, matriz de confusão, análise de erros, script de inferência (demo), README e relatório. | `src/evaluate.py`, `src/predict.py`, `docs/`, `README.md` |

**Responsabilidades compartilhadas:** revisão dos Pull Requests uns dos outros, testes do pipeline ponta a ponta e preparação da apresentação.

## Planejamento (2 dias)

### Dia 1: dados e pipeline ponta a ponta

| Período | Atividade | Responsável |
|---|---|---|
| Manhã | Criar repositório, configurar ambiente (Kaggle Notebook ou Colab com GPU) e acessar o dataset | Todos |
| Manhã | Selecionar as 100 classes e organizar as pastas; inspecionar amostras | Integrante 1 |
| Manhã | Definir transformações e estrutura dos `DataLoader`s | Integrante 2 |
| Manhã | Esboçar a arquitetura da CNN | Integrante 3 |
| Manhã | Esqueleto de `evaluate.py`, `predict.py` e do README | Integrante 4 |
| Tarde | Integrar dados + modelo e rodar um **treino curto com 10 classes** para validar o pipeline | Integrantes 2 e 3 |
| Tarde | Gerar divisão treino/validação/teste para as 100 classes | Integrantes 1 e 2 |
| Tarde | Testar métricas e gráficos com o treino curto | Integrante 4 |
| Final do dia | **Checkpoint:** pipeline completo funcionando (dados → treino → avaliação) | Todos |

**Meta do dia 1:** um treino rodando de ponta a ponta, mesmo com poucas classes e épocas.

### Dia 2: treino final, avaliação e entrega

| Período | Atividade | Responsável |
|---|---|---|
| Manhã | Treino com as **100 classes**; ajuste de learning rate, batch size e augmentation leve | Integrantes 2 e 3 |
| Manhã | Preparar imagens de teste para a demo | Integrante 1 |
| Manhã | Preparar scripts de avaliação final | Integrante 4 |
| Tarde | Avaliação no conjunto de teste: acurácia, loss, matriz de confusão e análise dos pares mais confundidos | Integrante 4 |
| Tarde | Congelar o melhor modelo e salvar os pesos em `models/` | Integrante 3 |
| Tarde | Demo de inferência (imagem → caractere previsto com probabilidade) | Integrante 4 |
| Tarde | Finalizar README, relatório e apresentação; revisão geral | Todos |

**Meta do dia 2:** modelo final treinado, resultados documentados e demo funcionando.

### Plano de contingência

- **Dataset difícil de acessar:** usar o Kaggle Notebook (sem download) ou a alternativa `UndefinedCpp/casia-char-1` no Hugging Face.
- **Treino lento:** reduzir amostras por classe (300 a 500) e/ou o tamanho da imagem (32x32).
- **Acurácia baixa:** verificar primeiro qualidade e balanceamento dos dados antes de alterar a arquitetura.

## Estrutura do repositório

```
reconhecimento-hanzi-cnn/
├── README.md
├── requirements.txt
├── .gitignore
├── data/                     # não versionado (apenas .gitkeep)
├── notebooks/
│   ├── 01_exploracao_dados.ipynb
│   └── 02_treino_avaliacao.ipynb
├── src/
│   ├── prepare_data.py       # seleção das 100 classes e split
│   ├── dataset.py            # transforms e DataLoaders
│   ├── model.py              # arquitetura da CNN
│   ├── train.py              # loop de treinamento
│   ├── evaluate.py           # acurácia, loss, matriz de confusão
│   └── predict.py            # inferência: imagem -> classe prevista
├── models/                   # pesos treinados (.pt)
├── results/                  # gráficos e métricas
├── docs/                     # relatório e apresentação
└── samples/                  # imagens de exemplo para a demo
```

## Como executar

> Os comandos abaixo serão ajustados conforme os scripts forem finalizados.

**1. Instalar dependências**

```bash
pip install -r requirements.txt
```

**2. Obter o dataset**

Opção recomendada: abrir o dataset diretamente em um **Kaggle Notebook** (ele fica em `/kaggle/input/`). Alternativa, via API do Kaggle:

```bash
kaggle datasets download -d pascalbliem/handwritten-chinese-character-hanzi-datasets
unzip -q handwritten-chinese-character-hanzi-datasets.zip -d data/raw
```

**3. Preparar os dados (100 classes, split treino/validação/teste)**

```bash
python src/prepare_data.py --src data/raw --dst data/processed --n_classes 100
```

**4. Treinar**

```bash
python src/train.py --data data/processed --epochs 20 --batch_size 128
```

**5. Avaliar**

```bash
python src/evaluate.py --data data/processed --weights models/best_model.pt
```

**6. Prever a classe de uma imagem**

```bash
python src/predict.py --image samples/exemplo.png --weights models/best_model.pt
```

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

## Limitações

- O dataset é dividido por amostras e não por escritor, então o mesmo escritor pode aparecer em treino e teste, o que pode tornar a acurácia ligeiramente otimista.
- O modelo cobre apenas **100 classes** entre milhares de caracteres existentes.
- A CNN é propositalmente simplificada, dado o prazo do projeto.
- O grupo não possui conhecimento de língua chinesa; a seleção de classes e a análise de erros foram feitas por critérios objetivos (frequência dos caracteres e comparação visual).

## Fluxo de trabalho com Git

- Um *branch* por pessoa ou tarefa (`feat/dados`, `feat/modelo`, etc.), com Pull Request para a `main`.
- Commits pequenos e frequentes, com mensagens claras.
- Lógica reutilizável em `src/`; notebooks apenas chamam as funções, e dois integrantes não editam o mesmo notebook ao mesmo tempo.
- Seed fixa (`torch.manual_seed(42)`) para reprodutibilidade.
- Nunca versionar o dataset nem o arquivo `kaggle.json`.

## Referências

- C.-L. Liu, F. Yin, D.-H. Wang, Q.-F. Wang. *CASIA Online and Offline Chinese Handwriting Databases*. Proc. 11th International Conference on Document Analysis and Recognition (ICDAR), Beijing, 2011, pp. 37-41.
- Dataset no Kaggle: https://www.kaggle.com/datasets/pascalbliem/handwritten-chinese-character-hanzi-datasets
- Base original (CASIA): http://www.nlpr.ia.ac.cn/databases/handwriting/Home.html
