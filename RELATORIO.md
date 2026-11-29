# Detector de Uso de Fardamento

**Disciplina:** Algoritmos de Processamento de Imagem · Ciência da Computação
**Professor:** Hériclys Borges
**Grupo:** Eduardo Bandeira dos Santos, Jadson Gregorio e Gustavo Nadson
**Repositório:** https://github.com/eduardbandeir/Detector-de-Fardamento

---

## 1. Problema e objetivos

Em escolas e empresas que exigem farda, a conferência costuma ser manual. O objetivo deste trabalho é um **protótipo didático** que, a partir de uma **imagem** ou do vídeo da **webcam**:

1. encontre cada pessoa na cena;
2. isole a região da roupa, sem o rosto e sem o fundo;
3. decida se a pessoa está **com farda** ou **sem farda**;
4. mostre na interface a **região analisada**, a **decisão** e as **etapas intermediárias**.

A farda usada nos testes tem **camisa branca** (com brasão e uma faixa colorida) e **calça verde**. O sistema não depende dessa farda: o usuário "ensina" qualquer farda enviando fotos.

Para cumprir a exigência de demonstrar operações desenvolvidas pelo grupo, implementamos **duas abordagens** para a decisão:
- **(A) Classificador por cor HSV**, feito pelo grupo sem rede neural: máscaras HSV, histogramas e regressão logística escrita em numpy.
- **(B) Rede neural** YOLO11n-cls, pré-treinada e ajustada (*fine-tuning*) com os nossos exemplos.

O usuário final **não escolhe** entre as duas. O sistema calcula as duas opiniões e as **combina sozinho**, com um peso escolhido automaticamente no treino a partir do que mais acertou (seção 3.4). Assim, quem usa o produto não precisa entender de HSV nem de redes neurais.

## 2. Dados

### 2.1 Exemplos com farda
- **Origem:** fotos tiradas pelo grupo, enviadas pela aba "Ensinar a farda".
- **Condições de captura:** Fotos tiradas com câmeras atuais, em condições de iluminação e local diversificadas.
- Cada foto passa pelo mesmo recorte da detecção (seção 3). Só o **recorte sem rosto** é guardado; a foto original é apagada logo depois.
- **81 recortes** foram aprovados. Outros **21** foram descartados pelo grupo na revisão (pessoa sem farda ou recorte ruim); o próprio sistema ajuda nessa revisão, marcando exemplos suspeitos.

### 2.2 Exemplos sem farda
- **Origem:** COCO 2017 *val* (5000 fotos, licença CC BY 4.0), baixado automaticamente no primeiro treino.
- 2000 fotos sorteadas (semente 42) passam pelo mesmo recorte e geram **748 pessoas**. Em cada treino, usamos no máximo 3 vezes o número de exemplos com farda (243 pessoas).

### 2.3 Separação entre ajuste e teste
| Conjunto | Com farda | Sem farda | Uso |
|---|---|---|---|
| Treino | 65 recortes | 194 recortes | Ajuste dos dois classificadores |
| Validação (20%) | 16 recortes | 49 recortes | Escolha da melhor época da rede e acerto exibido na interface |
| **Teste reservado** | 5 pessoas em 3 fotos novas da escola (`testes/com_farda`), nunca enviadas ao treino | 314 pessoas de 800 fotos do COCO **nunca usadas** no treino (+ `testes/sem_farda`) | Avaliação final |

A divisão fica salva em `divisao.json`. As ~3000 fotos do COCO fora do sorteio de 2000 **nunca** entram no treino, por isso servem de teste independente para a classe "sem farda".

### 2.4 Cuidados com os dados
- Nenhum rosto é armazenado nem publicado: o recorte termina abaixo do queixo, e os arquivos têm nomes neutros.
- As fotos inteiras de teste (`testes/`) ficam fora do Git.
- As pessoas fotografadas autorizaram o uso dos recortes no trabalho e no repositório público.

## 3. Pipeline e métodos

![Etapas na interface](relatorio/figuras/etapas_000000000872.jpg)
*Figura 1 — Entrada, segmentação (máscaras), pontos do corpo com a linha de corte e resultado. A pessoa de trás está de lado e por isso foi marcada como "incerto". As mesmas imagens aparecem na interface, numa faixa sempre visível abaixo de cada resultado e, na webcam, num painel atualizado a cada quadro.*

### 3.1 Localização e recorte da pessoa (`recortar_pessoas.py`)
| Operação | Detalhe | Parâmetro |
|---|---|---|
| Segmentação | YOLO11n-seg (modelo pronto, COCO), só a classe *pessoa* | confiança ≥ 0,4 |
| Pontos do corpo | YOLO11n-pose, 17 pontos; associado à máscara pela maior IoU das caixas | IoU ≥ 0,5; confiança do ponto ≥ 0,5 |
| Filtros | Altura da pessoa; ombros visíveis; no treino, também joelhos visíveis. Na detecção, o padrão exige só os ombros, para funcionar com a pessoa sentada diante da webcam. Pessoas descartadas aparecem em cinza tracejado, com o motivo | altura ≥ 150 px |
| Linha de corte | Maior valor entre (ombro − 15% da largura dos ombros) e (nariz + 65% da distância nariz–ombro): tira o rosto e mantém a gola | margem 0,15 |
| Máscara | `cv2.fillPoly` do contorno + **dilatação** com elemento elíptico, para não cortar a borda da roupa; fundo zerado | elipse 9×9 |
| Normalização | Completa com preto até ficar quadrado (`quadrado`) e redimensiona | 256 px |
| Vista parcial | Distância entre os ombros < 20% da largura da caixa (de lado) ou ombro colado na borda → **incerto** | 0,2 / 0,1 |

**Por que recortar assim:** treino e detecção usam exatamente o mesmo recorte. Sem isso, o classificador aprenderia o fundo, o rosto ou o formato do recorte em vez da roupa.

### 3.2 (A) Classificador por cor HSV — desenvolvido pelo grupo (`classificador_cor.py`)
1. **Conversão BGR → HSV** (`cv2.cvtColor`): separa a cor (H) da saturação (S) e do brilho (V), o que deixa a cor da roupa menos sensível à iluminação.
2. **Divisão do corpo** em camisa (metade de cima) e calça (metade de baixo), medida pelas linhas que têm corpo.
3. **Perfil de cor da farda**, aprendido nos exemplos de treino. Para cada parte, comparamos dois candidatos e fica o que cobre mais pixels:
   - *colorido*: pico do histograma de H (com S ≥ 50 e V ≥ 50), janela de ±12 (±24°);
   - *neutro*: pico do histograma de V nos pixels com S < 50, janela de ±45.

   Resultado nesta farda: **camisa neutra** (S ≤ 24%, V entre 56% e 91%, ou seja, branca) e **calça com H ≈ 154° ± 24°** (verde). Essa comparação foi necessária porque, na primeira versão, a pele dos braços "roubava" a cor da camisa branca.
4. **Máscara HSV** com `cv2.inRange` nessas faixas + **abertura morfológica** 3×3, para tirar o ruído. A fração da camisa e da calça na cor da farda vira característica.
5. **Histograma HSV 3D** (`cv2.calcHist`, 12×4×4 faixas) de cada parte, sem contar o fundo, normalizado e com raiz quadrada. Total: 2×192 + 2 = **386 características**.
6. **Regressão logística** escrita em numpy: padronização (z-score), gradiente descendente (400 iterações, passo 0,5), regularização L2 e pesos para equilibrar as classes.

![Perfil da farda](relatorio/figuras/perfil_farda.jpg)
*Figura 2 — Exemplos com farda (em cima) e a máscara `inRange` (embaixo; branco = na cor da farda). A linha amarela separa camisa e calça.*

![Etapas de cor de uma pessoa](relatorio/figuras/pessoa_000000000785_1.jpg)
*Figura 3 — Pessoa sem farda: recorte, mapa de matiz (só o canal H, com cinza onde o pixel não tem cor) e máscara da farda. Só 20% da camisa e 0% da calça estão na cor da farda.*

### 3.3 (B) Rede neural (`treinar_automatico.py`)
- **YOLO11n-cls** pré-treinado (ImageNet), ajustado com os recortes: 224 px, 40 épocas, *patience* 15, lote 32.
- **Aumento de dados** feito pelo grupo, para imitar quadros de vídeo: borrão de movimento (`cv2.filter2D` com kernel rotacionado), redução de resolução, compressão JPEG (qualidade 25 a 70) e cópias só do **tronco**. Os defeitos entram na mesma proporção nas duas classes, para não virarem pista. Também usamos o aumento HSV padrão (h = 0,005; s = 0,3; v = 0,3) e espelhamento.
- A classe com farda é **repetida** (até 5×) para equilibrar com a classe sem farda.

### 3.4 Combinação automática e decisão
- **Combinação:** p(sem farda) = **w × p_rede + (1 − w) × p_cor**.
- **Escolha de w, sem intervenção do usuário:** no fim de cada treino, testamos w de 0 a 1 (de 0,05 em 0,05) nas imagens de validação: corpo inteiro, só o tronco e cópias com defeitos de câmera, 260 recortes no total. Fica o w com a maior **acurácia equilibrada**, em média nos rigores 0,3, 0,4, 0,5, 0,6 e 0,7, para o peso valer em toda a faixa do controle. O desempate é pela menor log-loss. Fica salvo em `modelo_cor.json`.
- **Resultado nesta farda: w = 0,95** (95% rede, 5% cor). Na calibração, os pesos de 0,75 a 1,0 ficaram praticamente empatados (acurácia equilibrada entre 96,0% e 96,3%), e misturar mais cor piorou: só cor = 89,6%. Com outra farda, por exemplo com uma cor bem característica, ou com mais exemplos, o peso é recalculado e pode mudar.
- **Primeiro critério testado:** só a log-loss. Ele escolhia w = 1,0, porque a cor HSV erra com muita confiança. Trocamos para a acurácia, que é o que importa para o cliente.
- **Decisão:** p ≥ **rigor** (padrão 0,5, ajustável na interface) → **sem farda**. O painel de etapas mostra as duas opiniões, os pesos e a decisão combinada.
- **Webcam:** a probabilidade é **suavizada entre quadros** (50% histórico + 50% quadro novo). Uma pessoa vista pela primeira vez só fica vermelha no quadro seguinte se a certeza for menor que 90%; com certeza alta, aponta no primeiro quadro. Os modelos são **pré-carregados** quando o servidor abre: a primeira análise caiu de cerca de 10,7 s para menos de 1 s. Um painel mostra as etapas intermediárias do último quadro, e um relatório registra as ocorrências (pode ser baixado em CSV).

### 3.5 Bibliotecas e modelos externos
OpenCV 5.0, NumPy 2.5, Ultralytics 8.4 (YOLO11n-seg, -pose, -cls), PyTorch 2.15 (CPU), Matplotlib 3.11 (gráficos). Os modelos prontos fazem a **localização** das pessoas e servem de base da abordagem B. Toda a abordagem A, o recorte, as máscaras, o aumento de dados e as métricas foram **implementados pelo grupo**.

## 4. Implementação

| Arquivo | Responsabilidade |
|---|---|
| `interface.py` | Servidor HTTP local (só 127.0.0.1) e API: detectar, enviar fotos, treinar, status |
| `interface.html` | Interface: abas "Ensinar a farda" e "Detectar" (imagens e webcam), parâmetros e painel de etapas |
| `recortar_pessoas.py` | Seção 3.1 |
| `classificador_cor.py` | Seção 3.2 |
| `treinar_automatico.py` | Treino completo (recorte → base pública → dataset → rede → classificador de cor → métricas) |
| `detectar_farda.py` | Classifica cada pessoa e gera as imagens das etapas |
| `avaliar_testes.py` | Testes reservados, comparação e figuras (seção 5) |
| `gerar_figuras.py` | Figuras deste relatório |

**Execução:** `pip install ultralytics opencv-python numpy matplotlib requests`, depois `python interface.py` (ou `Abrir Interface.bat`). Detalhes no [README](README.md).

## 5. Resultados

Os números abaixo vêm de `python avaliar_testes.py`, com rigor 0,5. A tabela completa e os mosaicos estão em [`resultados_testes/RESULTADOS.md`](resultados_testes/RESULTADOS.md). "Positivo" = **sem farda**.

### 5.1 Teste reservado (imagens nunca usadas no treino)
| | Rede neural | Cor HSV (grupo) | **Combinada (usada)** |
|---|---|---|---|
| Acerto em pessoas sem farda (COCO, 314) | **100,0%** (314/314) | 97,8% (307/314) | **100,0%** (314/314) |
| Acerto em pessoas com farda (fotos novas, 5) | 80,0% (4/5) | 80,0% (4/5) | 80,0% (4/5) |
| Acurácia equilibrada | **90,0%** | 88,9% | **90,0%** |
| Precisão / revocação ("sem farda") | 99,7% / 100,0% | 99,7% / 97,8% | 99,7% / 100,0% |
| Matriz (VP / FN / FP / VN) | 314 / 0 / 1 / 4 | 307 / 7 / 1 / 4 | 314 / 0 / 1 / 4 |
| Tempo por pessoa (só o classificador, CPU) | 10,9 ms | 9,7 ms | 20,6 ms (os dois) |

**Fotos novas com farda.** Três fotos tiradas na escola, fora do treino, com 5 pessoas de farda: uma só da cintura para cima, de braços cruzados e com a versão da camisa de mangas verdes; uma de corpo quase inteiro; uma ao fundo, cortada pela borda; uma apertando a mão de alguém; e uma sentada ao fundo, pequena, com as mãos no rosto. Para essas fotos usamos a mesma regra da interface (região corporal mínima = "nada"), para aceitar quem aparece só da cintura para cima. Os três métodos acertaram 4 das 5. O único erro foi a pessoa sentada ao fundo: o recorte é pequeno, as mãos cobrem boa parte da camisa e a calça verde não aparece, então os três a chamaram de "sem farda" (rede 98%, cor 91%). É o caso difícil já apontado na robustez (só o tronco). **Cuidado:** com só 5 pessoas, cada erro vale 20 pontos; o número serve de indicação, não de medida precisa.

![Matrizes](resultados_testes/matrizes_teste_reservado.png)

### 5.2 Validação e robustez
**Validação** (16 com farda, 49 sem farda): os três acertaram **100%** com rigor 0,5. Como esse conjunto foi usado para escolher a época da rede, ele serve só de referência.

**Robustez:** as mesmas 65 pessoas da validação em condições piores. Primeiro, só o **tronco** (cortado na cintura, como em vídeo de entrevista). Depois, com **defeitos de câmera** (borrão de movimento, baixa resolução e compressão JPEG).

| Condição | Classe | Rede neural | Cor HSV (grupo) | Combinada |
|---|---|---|---|---|
| Só o tronco | com farda (16) | 14 (87,5%) | 10 (62,5%) | 14 (87,5%) |
| Só o tronco | sem farda (49) | 48 (98,0%) | **49 (100%)** | 48 (98,0%) |
| Com defeitos | com farda (16) | 15 (93,8%) | **16 (100%)** | 15 (93,8%) |
| Com defeitos | sem farda (49) | 49 (100%) | 49 (100%) | 49 (100%) |
| **Total** | acurácia equilibrada | **94,8%** | 90,6% | **94,8%** |

Atenção: as versões com defeitos e só do tronco da validação também entraram na escolha do peso w. Por isso, para a combinada, a robustez não é um teste independente. O teste independente é o reservado (5.1).

![Acerto conforme o rigor (robustez)](resultados_testes/limiar_robustez.png)
*Figura 5 — Acerto de cada classe conforme o rigor, no conjunto de robustez (pontilhada = rede; tracejada = cor HSV; cheia = combinada; verde = com farda; vermelho = sem farda). A linha vertical marca o rigor padrão (0,5).*

### 5.3 Exemplos de falha
![Erros da cor HSV](resultados_testes/erros_cor_teste_reservado.jpg)
*Figura 4 — Erros da cor HSV no teste reservado. Os 7 alarmes falsos são pessoas comuns de **roupa verde e/ou branca** (camiseta verde, uniforme de beisebol verde e branco, calça verde-azulada). O mosaico também mostra a pessoa sentada com farda que os três métodos erraram (seção 5.1). Nos 7 alarmes falsos, a rede e a decisão combinada acertaram todas, porque a rede percebe detalhes como o brasão e a faixa colorida da camisa.*

## 6. Discussão

- **Comparação das alternativas.** A cor HSV é simples, explicável (dá para ver a máscara) e cerca de 30% mais rápida. Na validação, ela empatou com a rede (100%). Com borrão e baixa resolução, acertou até mais quem estava com farda (16/16 contra 15/16), porque a cor média resiste bem a esses defeitos. As fraquezas aparecem em dois casos:
  1. **roupas comuns da mesma cor da farda**: os 7 erros do teste reservado (Figura 4);
  2. **pessoa só da cintura para cima**: a calça verde, metade da "assinatura" de cor, some, e o acerto com farda cai para 62,5%.

  A rede teve a melhor acurácia equilibrada na robustez (94,8% contra 90,6%) e não deu nenhum alarme falso no teste reservado, porque também usa forma e textura (brasão, faixa, gola). Em compensação, é uma caixa-preta e depende de um modelo pré-treinado.
- **Por que combinar em vez de escolher.** Num produto, o cliente não deveria precisar saber qual método é melhor para a farda dele. A combinação com peso calibrado resolve isso: o sistema mede os dois na validação e dá mais peso a quem acertou mais. Nesta farda (branca e verde, cores comuns), a medição favoreceu a rede (w = 0,95), e a combinada ficou igual à rede em todos os testes, corrigindo os 7 erros da cor. A cor HSV continua aparecendo no painel de etapas, onde explica visualmente a decisão (máscara e porcentagens), e entra na decisão final com o peso que mereceu.
- **Escolha do rigor.** Nas imagens boas (validação), qualquer rigor entre 0,3 e 0,8 acerta tudo. Nas imagens difíceis (Figura 5), subir o rigor da rede para 0,7–0,8 reduz os falsos alarmes em quem está com farda (de 90,6% para cerca de 96% de acerto) e quase não piora a classe sem farda. Na cor HSV, rigores acima de 0,8 passam a deixar escapar pessoas sem farda. Mantivemos 0,5 como padrão e deixamos o rigor ajustável na interface. O teste com fotos novas não muda essa escolha: o único erro (pessoa sentada) teve certeza acima de 90% nos três métodos, e nenhum rigor razoável o corrigiria.
- **Pessoas parciais.** Pessoas de lado ou cortadas pela borda viram **incerto** em vez de serem acusadas. É uma escolha conservadora, para evitar alarmes falsos.
- **Ajustes feitos durante o projeto.** Em relação à entrega anterior (notebook `Detector_de_Farda.ipynb`, que achava o rosto com Haar e media a porcentagem de pixels na cor da farda com `inRange`): a pessoa passou a ser encontrada pelo YOLO (silhueta e pontos do corpo), em vez do rosto; o recorte agora tira o rosto e o fundo; o limiar fixo de porcentagem virou um classificador HSV treinado (histogramas e regressão logística); entrou a rede neural ajustada e a combinação automática das duas; a interface ganhou webcam e etapas intermediárias; e a avaliação passou a usar um teste reservado. Outras mudanças registradas no código: aumento de dados "com cara de vídeo" e cópias só do tronco (a rede chamava a farda de "sem farda" em vídeo e quando a calça não aparecia); marcação de exemplos suspeitos; perfil de cor que compara o candidato colorido e o neutro.

## 7. Conclusão

### 7.1 Limitações
- Uma farda por vez. O teste reservado **com farda** tem só 5 pessoas (seção 5.1); é pouco para uma medida precisa.
- A base "sem farda" (COCO) tem poucos casos difíceis, como pessoas no mesmo ambiente da escola ou com roupas parecidas com a farda. Os números da classe "sem farda" provavelmente são otimistas.
- Pessoas pequenas, de lado ou cortadas na borda ficam como "incerto" ou "não analisada". Só com o tronco visível, o acerto em quem está com farda é menor (87,5% na robustez), porque a calça não aparece.
- Roda em CPU: na webcam, de 2 a 5 análises por segundo, dependendo do computador.

### 7.2 Melhorias futuras
Mais exemplos com farda, em vários ambientes; exemplos "sem farda" do próprio local; usar textura/forma (brasão, faixa) no classificador do grupo, como HOG ou LBP; rastrear cada pessoa entre quadros da webcam.

### 7.3 Contribuição dos integrantes
| Integrante | Contribuição |
|---|---|
| Eduardo Bandeira | Desenvolvimento do sistema |
| Jadson Gregorio | Planejamento do sistema |
| Gustavo Nadson | Elaboração de documentação |

### 7.4 Referências
- Lin, T.-Y. et al. *Microsoft COCO: Common Objects in Context*. ECCV, 2014. https://cocodataset.org
- Jocher, G.; Qiu, J. *Ultralytics YOLO11*, 2024. https://github.com/ultralytics/ultralytics
- Bradski, G. *The OpenCV Library*. Dr. Dobb's Journal, 2000. https://opencv.org
- Gonzalez, R. C.; Woods, R. E. *Processamento Digital de Imagens*. 3. ed. Pearson, 2010 (espaços de cor, morfologia, histogramas).
- Bishop, C. M. *Pattern Recognition and Machine Learning*. Springer, 2006 (regressão logística).
