"""
recortar_pessoas.py — Detector de Farda
Funções de recorte usadas no treino (treinar_automatico.py) e na detecção (detectar_farda.py).

Para cada pessoa numa foto:
  1. YOLO-seg (pré-treinado no COCO) acha a pessoa e a máscara (silhueta) dela.
  2. YOLO-pose acha os pontos do corpo (nariz, olhos, orelhas, ombros, joelhos, tornozelos).
  3. A imagem é cortada logo abaixo do queixo (entre a cabeça e a linha dos ombros),
     então a gola da camisa fica e o rosto sai.
  4. O fundo (e qualquer outra pessoa atrás) é apagado usando a máscara.
  5. Só são aproveitadas pessoas com a parte do corpo exigida visível (joelhos ou tornozelos).

Treino e detecção PRECISAM usar este mesmo recorte: se o formato fosse diferente,
o modelo aprenderia o formato em vez de aprender a farda.
"""

import glob
import os

import cv2
import numpy as np

EXTENSOES = ('.jpg', '.jpeg', '.jfif', '.png', '.webp', '.bmp')
TAMANHO = 256

# índices dos pontos do corpo no padrão COCO (o que o YOLO-pose usa)
CABECA = [0, 1, 2, 3, 4]          # nariz, olho esq., olho dir., orelha esq., orelha dir.
OMBROS = [5, 6]
JOELHOS = [13, 14]
TORNOZELOS = [15, 16]


# ---------- leitura/escrita que funciona com acentos no caminho (Windows) ----------
def ler_imagem(caminho):
    dados = np.fromfile(caminho, dtype=np.uint8)
    return cv2.imdecode(dados, cv2.IMREAD_COLOR)


def salvar_imagem(caminho, img, qualidade=95):
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, qualidade])
    if ok:
        buf.tofile(caminho)
    return ok


def quadrado(img, tamanho=TAMANHO):
    """
    Completa com preto até ficar quadrado e redimensiona (usado no treino E na detecção).
    Sem isso o classificador cortaria o centro e perderia a camisa ou os pés de um recorte alto e fino.
    """
    h, w = img.shape[:2]
    lado = max(h, w)
    fundo = np.zeros((lado, lado, 3), np.uint8)
    y0, x0 = (lado - h) // 2, (lado - w) // 2
    fundo[y0:y0 + h, x0:x0 + w] = img
    return cv2.resize(fundo, (tamanho, tamanho), interpolation=cv2.INTER_AREA)


def proximo_numero(pasta):
    """próximo número livre para recorte_NNNNNN.jpg (nomes neutros, sem ligação com a foto original)"""
    nums = []
    for c in glob.glob(os.path.join(pasta, 'recorte_*.jpg')):
        try:
            nums.append(int(os.path.splitext(os.path.basename(c))[0].split('_')[1]))
        except (IndexError, ValueError):
            pass
    return max(nums, default=0) + 1


# ---------- utilidades ----------
def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-6)


def visiveis(kps, idx, conf_min):
    """devolve os pontos (x, y) da lista idx com confiança >= conf_min"""
    return [(kps[i, 0], kps[i, 1]) for i in idx if kps[i, 2] >= conf_min]


def linha_do_corte(kps, conf_min, margem):
    """
    y onde a imagem é cortada (tudo acima sai).
    Fica abaixo de todos os pontos da cabeça e um pouco acima da linha dos ombros,
    para manter a gola. Devolve None se os ombros não estiverem visíveis.
    """
    ombros = visiveis(kps, OMBROS, conf_min)
    if not ombros:
        return None
    y_ombro = min(p[1] for p in ombros)
    larg_ombros = abs(ombros[0][0] - ombros[1][0]) if len(ombros) == 2 else 0.0
    corte = y_ombro - margem * larg_ombros

    cabeca = visiveis(kps, CABECA, conf_min * 0.6)   # cabeça: aceita confiança menor (mais seguro)
    if cabeca:
        y_cabeca = max(p[1] for p in cabeca)           # ponto mais baixo do rosto (geralmente o nariz)
        # o queixo fica mais ou menos a 60% do caminho entre o nariz e os ombros
        corte = max(corte, y_cabeca + 0.65 * (y_ombro - y_cabeca))
    return int(round(corte))


# ---------- processamento ----------
def processar_foto(img, modelo_seg, modelo_pose, args, contagem, etapas=None):
    """
    Se `etapas` for uma lista, cada pessoa encontrada (aproveitada ou não) entra nela com o que foi
    calculado no caminho (contorno da máscara, pontos do corpo, linha do corte e motivo do descarte),
    para a interface mostrar as etapas intermediárias.

    Devolve [(recorte, (x1, y1, x2, y2), {'parcial': motivo ou None}), ...] para cada pessoa aproveitada e soma em `contagem`
    o motivo de cada pessoa descartada. `args` traz: exigir, fundo, conf, conf_pontos, altura_min,
    margem_pescoco, dilatar e, opcionalmente, imgsz/retina (modo rápido da webcam).
    """
    H, W = img.shape[:2]
    imgsz = getattr(args, 'imgsz', 640)
    retina = getattr(args, 'retina', True)
    res_seg = modelo_seg(img, classes=[0], conf=args.conf, retina_masks=retina, imgsz=imgsz, verbose=False)[0]
    res_pose = modelo_pose(img, conf=args.conf, imgsz=imgsz, verbose=False)[0]

    if res_seg.masks is None or len(res_seg.boxes) == 0:
        return []

    caixas_pose = res_pose.boxes.xyxy.cpu().numpy() if len(res_pose.boxes) else np.zeros((0, 4))
    kps_pose = res_pose.keypoints.data.cpu().numpy() if res_pose.keypoints is not None else np.zeros((0, 17, 3))
    caixas_seg = res_seg.boxes.xyxy.cpu().numpy()
    poligonos = res_seg.masks.xy

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (args.dilatar, args.dilatar)) if args.dilatar > 1 else None
    recortes = []

    for caixa, poli in zip(caixas_seg, poligonos):
        contagem['pessoas'] += 1
        x1, y1, x2, y2 = [int(round(v)) for v in caixa]
        x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
        etapa = {'caixa': (x1, y1, x2, y2), 'poligono': poli, 'kps': None, 'corte': None, 'motivo': None}
        if etapas is not None:
            etapas.append(etapa)

        if y2 - y1 < args.altura_min:
            contagem['muito pequena'] += 1
            etapa['motivo'] = 'muito pequena'
            continue

        # junta a pessoa do YOLO-seg com a mesma pessoa do YOLO-pose (maior sobreposição das caixas)
        if len(caixas_pose) == 0:
            contagem['sem pontos do corpo'] += 1
            etapa['motivo'] = 'sem pontos do corpo'
            continue
        ious = [iou(caixa, cp) for cp in caixas_pose]
        j = int(np.argmax(ious))
        if ious[j] < 0.5:
            contagem['sem pontos do corpo'] += 1
            etapa['motivo'] = 'sem pontos do corpo'
            continue
        kps = kps_pose[j]
        etapa['kps'] = kps

        # parte do corpo exigida visível?
        if args.exigir == 'tornozelos' and not visiveis(kps, TORNOZELOS, args.conf_pontos):
            contagem['corpo incompleto'] += 1
            etapa['motivo'] = 'corpo incompleto'
            continue
        if args.exigir == 'joelhos' and not visiveis(kps, JOELHOS, args.conf_pontos):
            contagem['corpo incompleto'] += 1
            etapa['motivo'] = 'corpo incompleto'
            continue

        corte = linha_do_corte(kps, args.conf_pontos, args.margem_pescoco)
        if corte is None:
            contagem['ombros não visíveis'] += 1
            etapa['motivo'] = 'ombros não visíveis'
            continue
        y_ini = min(max(corte, y1), y2)
        etapa['corte'] = y_ini
        if y2 - y_ini < args.altura_min * 0.6:
            contagem['muito pequena'] += 1
            etapa['motivo'] = 'muito pequena'
            continue

        # máscara da pessoa (silhueta) do tamanho da imagem
        mascara = np.zeros((H, W), np.uint8)
        if len(poli) >= 3:
            cv2.fillPoly(mascara, [poli.astype(np.int32)], 255)
        if kernel is not None:
            mascara = cv2.dilate(mascara, kernel)   # folga para não cortar a borda da roupa
        mascara[:y_ini, :] = 0                       # garante que nada acima do pescoço fica

        recorte = img[y_ini:y2, x1:x2].copy()
        m = mascara[y_ini:y2, x1:x2]
        if args.fundo != 'manter':
            recorte[m == 0] = 0 if args.fundo == 'preto' else 255

        recortes.append((recorte, (x1, y_ini, x2, y2), {'parcial': vista_parcial(kps, x2 - x1, W, args.conf_pontos)}))
        etapa['indice'] = len(recortes) - 1
        contagem['salvas'] += 1

    return recortes


def vista_parcial(kps, largura_caixa, W, conf_min):
    """
    Diz se a roupa da pessoa aparece pouco para decidir (devolve o motivo, ou None se está boa).
    Medido num vídeo real: de frente a distância entre os ombros é >= 40% da largura da caixa;
    de lado/de costas/só o braço fica entre 4% e 11%. Cortada pela borda: um ombro colado na borda da tela.
    """
    om = [(kps[i, 0], kps[i, 1]) for i in OMBROS if kps[i, 2] >= conf_min]
    if len(om) < 2:
        return 'de lado'
    d = abs(om[0][0] - om[1][0])
    if d < 0.2 * largura_caixa:
        return 'de lado'
    xs = [x for x, _ in om]
    if min(xs) < 0.1 * d or W - max(xs) < 0.1 * d:
        return 'cortada na borda'
    return None
