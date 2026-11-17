# Resultados dos testes

Gerado por `python avaliar_testes.py` · rigor (limiar de "sem farda") = 0.5 · combinada = 0.95 × rede + 0.05 × cor (peso escolhido no treino).

"Positivo" = pessoa **sem farda** (é o que o sistema precisa apontar).

## Teste reservado (imagens nunca usadas no treino)

Pessoas: 0 com farda · 314 sem farda · origem: coco = 314

| Métrica | Rede neural (YOLO-cls) | Cor HSV (grupo) | Combinada (usada pelo sistema) |
|---|---|---|---|
| Acerto em quem está com farda | — | — | — |
| Acerto em quem está sem farda | 100,0% | 97,8% | 100,0% |
| Acurácia equilibrada | — | — | — |
| Acurácia | 100,0% | 97,8% | 100,0% |
| Precisão ("sem farda") | 100,0% | 100,0% | 100,0% |
| Revocação ("sem farda") | 100,0% | 97,8% | 100,0% |
| F1 ("sem farda") | 100,0% | 98,9% | 100,0% |
| VP / FN / FP / VN | 314 / 0 / 0 / 0 | 307 / 7 / 0 / 0 | 314 / 0 / 0 / 0 |
| Tempo por pessoa (só o classificador) | 17,0 ms | 14,1 ms | 31,1 ms |

![Matrizes de confusão](matrizes_teste_reservado.png)

![Acerto conforme o rigor](limiar_teste_reservado.png)

Erros — Cor HSV (grupo) (os mais confiantes primeiro):

![Erros cor](erros_cor_teste_reservado.jpg)

Exemplos em que os dois acertaram:

![Acertos](acertos_teste_reservado.jpg)

## Validação (20% separados no treino, usados para escolher a época da rede)

Pessoas: 16 com farda · 49 sem farda · origem: validacao = 65

| Métrica | Rede neural (YOLO-cls) | Cor HSV (grupo) | Combinada (usada pelo sistema) |
|---|---|---|---|
| Acerto em quem está com farda | 100,0% | 100,0% | 100,0% |
| Acerto em quem está sem farda | 100,0% | 100,0% | 100,0% |
| Acurácia equilibrada | 100,0% | 100,0% | 100,0% |
| Acurácia | 100,0% | 100,0% | 100,0% |
| Precisão ("sem farda") | 100,0% | 100,0% | 100,0% |
| Revocação ("sem farda") | 100,0% | 100,0% | 100,0% |
| F1 ("sem farda") | 100,0% | 100,0% | 100,0% |
| VP / FN / FP / VN | 49 / 0 / 0 / 16 | 49 / 0 / 0 / 16 | 49 / 0 / 0 / 16 |
| Tempo por pessoa (só o classificador) | 17,0 ms | 13,5 ms | 30,5 ms |

![Matrizes de confusão](matrizes_validacao.png)

![Acerto conforme o rigor](limiar_validacao.png)

Exemplos em que os dois acertaram:

![Acertos](acertos_validacao.jpg)

## Robustez (validação só com o tronco e com borrão/baixa resolução/compressão)

Pessoas: 32 com farda · 98 sem farda · origem: degradado = 65, tronco = 65

| Métrica | Rede neural (YOLO-cls) | Cor HSV (grupo) | Combinada (usada pelo sistema) |
|---|---|---|---|
| Acerto em quem está com farda | 90,6% | 81,2% | 90,6% |
| Acerto em quem está sem farda | 99,0% | 100,0% | 99,0% |
| Acurácia equilibrada | 94,8% | 90,6% | 94,8% |
| Acurácia | 96,9% | 95,4% | 96,9% |
| Precisão ("sem farda") | 97,0% | 94,2% | 97,0% |
| Revocação ("sem farda") | 99,0% | 100,0% | 99,0% |
| F1 ("sem farda") | 98,0% | 97,0% | 98,0% |
| VP / FN / FP / VN | 97 / 1 / 3 / 29 | 98 / 0 / 6 / 26 | 97 / 1 / 3 / 29 |
| Tempo por pessoa (só o classificador) | 16,0 ms | 11,1 ms | 27,1 ms |

![Matrizes de confusão](matrizes_robustez.png)

![Acerto conforme o rigor](limiar_robustez.png)

Erros — Rede neural (YOLO-cls) (os mais confiantes primeiro):

![Erros rede](erros_rede_robustez.jpg)

Erros — Cor HSV (grupo) (os mais confiantes primeiro):

![Erros cor](erros_cor_robustez.jpg)

Erros — Combinada (usada pelo sistema) (os mais confiantes primeiro):

![Erros comb](erros_comb_robustez.jpg)

Exemplos em que os dois acertaram:

![Acertos](acertos_robustez.jpg)
