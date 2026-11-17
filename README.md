# Detector de Fardamento

Trabalho prático da disciplina **Algoritmos de Processamento de Imagem** (Ciência da Computação). O tema escolhido é o **Detector de uso de uniforme**.

O sistema recebe uma **imagem** ou o vídeo da **webcam**, encontra cada pessoa e mostra se ela está **com farda** ou **sem farda**. Na interface aparecem a região analisada, a decisão e todas as etapas intermediárias do processamento.

> Os resultados são de um protótipo didático. As limitações estão listadas no fim deste arquivo e no [relatório](RELATORIO.md).

---

## 1. Instalação

Requisitos:
- **Python 3.10 ou mais novo** (testado no 3.15, Windows 11).
- Internet **só no primeiro treino**, para baixar a base pública de comparação (cerca de 780 MB).

Instale as bibliotecas:

```bash
pip install ultralytics opencv-python numpy matplotlib requests
```

O `ultralytics` já instala o PyTorch. Opcionalmente, `pip install openvino` deixa a detecção cerca de 2x mais rápida em CPU Intel; o sistema usa o OpenVINO sozinho se ele estiver instalado.

## 2. Como executar

> Se a interface já estava aberta (inclusive pelo depurador do VS Code), **feche e abra de novo** depois de atualizar o código. O servidor carrega o Python na hora em que abre e lê o `interface.html` a cada acesso: com um servidor antigo aberto, a página nova fala com o código velho.

```bash
python interface.py
```

No Windows também dá para dar dois cliques em **`Abrir Interface.bat`**. A interface abre no navegador em `http://127.0.0.1:8765`. Tudo roda no próprio computador: o servidor só aceita conexões da máquina local e nenhuma imagem é enviada para fora.

### Aba "Ensinar a farda"
1. Arraste fotos de pessoas **com a farda**, com o corpo aparecendo pelo menos até os joelhos. O mínimo é 8 pessoas; o ideal é 30 ou mais.
2. O treino começa sozinho. Ele recorta as pessoas, prepara a base de comparação, treina os **dois classificadores**, **escolhe sozinho quanto confiar em cada um** e mede o acerto.
3. Exemplos suspeitos (que parecem estar sem farda) ficam marcados com **CONFIRA**, para o usuário remover ou manter.

O repositório já vem com um modelo treinado (`modelo_farda.pt` e `modelo_cor.json`). Para só detectar, não é preciso treinar.

### Aba "Detectar"
- **Imagens:** arraste uma ou mais imagens (JPG, PNG, WEBP ou BMP), ou clique na área para escolher. Cada resultado mostra, sempre visível, a **faixa de etapas intermediárias** (entrada → segmentação → pontos do corpo e corte → recorte → máscara HSV → decisão). O botão **"Ver todas as etapas com explicação"** abre o detalhamento.
- **Webcam:** análise ao vivo, com as caixas sobre o vídeo e, logo abaixo, o painel **"Etapas do processamento"** do último quadro analisado (segmentação, pontos e corte, recorte, máscara HSV e decisão). Tem também um relatório de ocorrências de pessoas sem farda, que pode ser baixado em CSV. Os modelos são carregados quando o servidor abre, então a primeira análise já sai em menos de 1 s.
- **Parâmetros ajustáveis:**

| Controle | O que faz |
|---|---|
| Rigor para apontar "sem farda" | Limiar de probabilidade (0,30 a 0,95). Valores mais altos só apontam quando há muita certeza. |
| Região corporal mínima para análise | **Tronco superior (ombros visíveis)**, o padrão, que funciona com a pessoa sentada diante da webcam; **Até os joelhos (ombros e joelhos visíveis)**; ou **Corpo inteiro (ombros e tornozelos visíveis)**. Quem não passa no filtro aparece em **cinza tracejado**, com o motivo (ex.: "joelhos fora da imagem"). |
| Prioridade (webcam) | Precisão (entrada de 640 px) ou velocidade (entrada de 416 px). |

## 3. Pipeline

```
imagem ─► 1. YOLO-seg: máscara de cada pessoa ─► 2. YOLO-pose: pontos do corpo
       ─► 3. corte abaixo do queixo + fundo apagado com a máscara (dilatada) ─► recorte sem rosto
       ─► 4a. Rede neural YOLO-cls (treinada pelo grupo)          ┐
       ─► 4b. Classificador por cor HSV (implementado pelo grupo) ┘─► 5. combinação automática ─► decisão + caixa colorida
```

| Etapa | Técnica | Arquivo |
|---|---|---|
| Segmentação da pessoa | YOLO11n-seg (pré-treinado no COCO, só a classe *pessoa*) | `recortar_pessoas.py` |
| Pontos do corpo | YOLO11n-pose (17 pontos do padrão COCO) | `recortar_pessoas.py` |
| Remoção do rosto | Linha de corte entre o nariz e os ombros (65% do caminho, ou margem de 15% da largura dos ombros) | `recortar_pessoas.py` |
| Máscara | `cv2.fillPoly` + **dilatação** com elipse 9×9, depois o fundo é zerado | `recortar_pessoas.py` |
| Filtros de qualidade | Altura mínima de 150 px, joelhos/ombros visíveis, pessoa de lado ou cortada na borda vira "incerto" | `recortar_pessoas.py` |
| **Classificador por cor (grupo)** | Conversão para **HSV**, perfil de cor da farda, **máscara `cv2.inRange`** + **abertura morfológica**, **histograma HSV** 12×4×4 da camisa e da calça, **regressão logística** escrita em numpy | `classificador_cor.py` |
| Rede neural | YOLO11n-cls com *fine-tuning* nos recortes (224 px, 40 épocas, aumento de dados com borrão, baixa resolução e compressão) | `treinar_automatico.py` |
| **Combinação automática** | Decisão = `w × rede + (1 − w) × cor`. O peso `w` é escolhido **no treino**, sem o usuário escolher nada: é o que dá a maior acurácia equilibrada nas imagens de validação (corpo inteiro, só o tronco e com defeitos de câmera), em média nos rigores de 0,3 a 0,7 | `classificador_cor.py`, `treinar_automatico.py` |
| Base de comparação "sem farda" | 2000 fotos do COCO val2017, recortadas do mesmo jeito | `treinar_automatico.py` |
| Exemplos suspeitos | Regressão logística de cor com validação cruzada + opinião da rede | `treinar_automatico.py` |

As etapas que a interface mostra para cada imagem: **1.** entrada · **2.** segmentação (máscara) · **3.** pontos do corpo e linha de corte · **4.** recorte enviado aos classificadores · **5.** mapa de matiz (canal H) · **6.** máscara da cor da farda (`inRange`), com a fração da camisa e da calça na cor · **7.** as duas opiniões, com seus pesos, e a decisão combinada · resultado final.

## 4. Testes e comparação dos métodos

```bash
python avaliar_testes.py
```

Esse comando gera `resultados_testes/RESULTADOS.md` comparando a rede, a cor HSV e a **decisão combinada** (a que o sistema usa): acurácia, precisão, revocação, F1, matrizes de confusão, um gráfico de acerto conforme o rigor e mosaicos de acertos e erros.

- **Teste reservado:** pessoas de ~3000 fotos do COCO que o treino **nunca usa** (sem farda), mais as fotos que o grupo colocar em `testes/com_farda/` e `testes/sem_farda/`. Essas fotos devem ser **diferentes** das usadas no treino. Elas podem ser fotos inteiras ou recortes; a pasta fica fora do Git porque tem rostos.
- **Validação:** os 20% separados no treino (`divisao.json`). Só servem de referência, porque foram usados para escolher a época da rede.

Para treinar só o classificador de cor e recalibrar a combinação, sem refazer a rede: `python classificador_cor.py`.

## 5. Estrutura dos arquivos

| Arquivo / pasta | Conteúdo |
|---|---|
| `interface.py` / `interface.html` | Servidor local e interface web |
| `recortar_pessoas.py` | Segmentação, pontos do corpo e recorte sem rosto (igual no treino e na detecção) |
| `detectar_farda.py` | Classificação de cada pessoa e geração das imagens das etapas |
| `classificador_cor.py` | Classificador por cor HSV feito pelo grupo |
| `treinar_automatico.py` | Treino completo (recorte, base pública, dataset, rede, classificador de cor e métricas) |
| `avaliar_testes.py` | Testes reservados e comparação dos dois métodos |
| `modelo_farda.pt`, `modelo_cor.json`, `modelo_info.json` | Rede treinada; classificador de cor com o peso da combinação; acerto na validação |
| `recortes/com_farda/` | Exemplos com farda (recortes sem rosto) |
| `resultados_testes/` | Saída de `avaliar_testes.py` |
| `RELATORIO.md` | Relatório final |
| `dados_publicos/`, `recortes_publicos/` | Base COCO e seus recortes (baixados no 1º treino, fora do Git) |

## 6. Dados e privacidade

- **Com farda:** fotos tiradas pelo grupo. Só os recortes **sem rosto** ficam guardados; as fotos originais são apagadas logo após o recorte, e os arquivos recebem nomes neutros (`recorte_000001.jpg`).
- **Sem farda:** [COCO 2017 val](https://cocodataset.org), licença **CC BY 4.0** (Lin et al., *Microsoft COCO: Common Objects in Context*, 2014).
- **Modelos pré-treinados:** YOLO11n (Ultralytics, AGPL-3.0).
- Não há senhas, chaves de API ou dados pessoais no repositório.

## 7. Limitações

- O modelo só conhece **uma farda**: a que foi ensinada. Para trocar, use "Apagar tudo e recomeçar".
- Pessoas de lado, de costas, muito pequenas ou cortadas na borda ficam como **incerto**.
- O classificador por cor confunde roupas comuns da mesma cor da farda (por exemplo, camiseta branca com calça verde). Por isso a combinação automática dá mais peso à rede, que também percebe o brasão e a faixa.
- O peso da combinação é escolhido com poucas imagens de validação (16 com farda). Com mais exemplos, a escolha fica mais confiável.
- A base "sem farda" vem do COCO (fotos de rua e de esporte). Pessoas sem farda no **mesmo ambiente** da escola são o caso mais difícil e devem entrar em `testes/sem_farda/`.
