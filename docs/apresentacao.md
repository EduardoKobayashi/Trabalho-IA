# Roteiro da Apresentacao

Sugestao de 10 a 12 slides (~8 a 10 minutos).

## Slide 1 - Titulo
- Reconhecimento de Caracteres Chineses Manuscritos com Redes Neurais Convolucionais
- Integrantes e disciplina

## Slide 2 - Problema e Motivacao
- Reconhecer caracteres chineses manuscritos (milhares de classes, grande variabilidade).
- Aplicacoes: digitalizacao, educacao, entrada de texto.

## Slide 3 - Objetivo e Escopo
- Prototipo com CNN em PyTorch.
- 100 classes de caracteres frequentes.
- Metas: treinar, avaliar e demonstrar inferencia.

## Slide 4 - Dataset
- Handwritten Chinese Character (Hanzi) - CASIA/Kaggle.
- Imagens em tons de cinza, 64x64, organizadas por rotulo.
- Divisao treino/validacao/teste (70/15/15).

## Slide 5 - Arquitetura da CNN
- 4 blocos convolucionais (Conv3x3 + BatchNorm + ReLU + MaxPool).
- Canais: 1 -> 32 -> 64 -> 128 -> 256; resolucao 64 -> 4.
- Classificador denso com Dropout -> 100 classes (logits).

## Slide 6 - Treinamento
- Otimizador Adam (lr 5e-4), CrossEntropyLoss, 20 epocas.
- Augmentation leve (rotacao de ate 8 graus).
- Melhor modelo pela acuracia de validacao.

## Slide 7 - Avaliacao
- Metricas: acuracia e loss no teste.
- Matriz de confusao e relatorio por classe.
- Analise dos pares mais confundidos.

## Slide 8 - Resultados
- Tabela de acuracia/loss (treino, validacao, teste).
- Grafico de curvas de treino.
- Matriz de confusao.

## Slide 9 - Analise de Erros
- Exemplos de caracteres confundidos e possiveis causas (traços parecidos, ruido, baixa resolucao).

## Slide 10 - Demo
- `python predict.py --image samples/exemplo.png`
- Mostrar imagem de entrada e previsao com confianca (top-k).

## Slide 11 - Limitacoes
- Apenas 100 classes; CNN simplificada; divisao por amostras (nao por escritor).

## Slide 12 - Conclusao e Trabalhos Futuros
- Pipeline completo funcionando.
- Futuro: mais classes, redes mais profundas, mais augmentation, validacao por escritor.

## Dicas
- Ensaiar a demo antes da apresentacao (ter o `best_model.pth` pronto).
- Ter um GIF/print da demo como plano B caso algo falhe ao vivo.
- Dividir a fala entre os integrantes.
