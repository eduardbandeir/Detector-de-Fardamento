"""
detectar_farda.py — Detector de Farda
Classifica cada pessoa de uma imagem (usado pela aba "Detectar" da interface):
  1. recorta o corpo sem o rosto (mesmo recorte do treino, recortar_pessoas.py)
  2. o modelo treinado (modelo_farda.pt) diz se está com farda ou sem farda
  3. opcionalmente desenha as caixas: verde = com farda, vermelho = sem farda,
     cinza = incerto (pessoa de lado ou cortada pela borda: a roupa aparece pouco) — não conta nem como com nem como sem
  4. opcionalmente gera as imagens das etapas intermediárias (máscara, pontos do corpo + corte,
     recorte enviado ao classificador e análise de cor em HSV) para a interface mostrar
"""

import base64

import cv2
import numpy as np

from recortar_pessoas import processar_foto, quadrado

VERDE, VERMELHO, CINZA = (0, 200, 0), (0, 0, 230), (150, 150, 150)
AZUL, AMARELO = (234, 91, 47), (0, 215, 255)

# ligações entre os pontos do corpo (padrão COCO) para desenhar o "esqueleto"
ESQUELETO = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
             (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]


def classificar(img, modelos, args, desenhar=True, etapas=False):
    """
    devolve (imagem marcada ou None, resumo); resumo['pessoas'] traz as caixas para desenhar fora daqui.
    Com etapas=True, resumo['etapas'] traz as imagens intermediárias (data URLs JPEG).
    """
    contagem = {k: 0 for k in ['pessoas', 'salvas', 'corpo incompleto', 'ombros não visíveis',
                               'muito pequena', 'sem pontos do corpo']}
    seg, pose, clf = modelos
    saida = img.copy() if desenhar else None
    resumo = {'com_farda': 0, 'sem_farda': 0, 'indefinidos': 0, 'pessoas': []}
    detalhes = [] if etapas else None

    pessoas = processar_foto(img, seg, pose, args, contagem, detalhes)
    decisoes = []
    resultados = clf([quadrado(r) for r, *_ in pessoas], imgsz=224, verbose=False) if pessoas else []
    for (_, (x1, y1, x2, y2), info), res in zip(pessoas, resultados):
        probs = res.probs.data.cpu().numpy()
        p_sem = float(probs[[k for k, v in res.names.items() if v == 'sem_farda'][0]])
        sem = p_sem >= args.limiar
        parcial = info.get('parcial')
        resumo['indefinidos' if parcial else 'sem_farda' if sem else 'com_farda'] += 1
        pessoa = {'caixa': [int(x1), int(y1), int(x2), int(y2)], 'sem': bool(sem),
                  'conf': round(p_sem if sem else 1 - p_sem, 3)}
        if parcial:
            pessoa['parcial'] = parcial
        resumo['pessoas'].append(pessoa)
        decisoes.append((p_sem, sem, parcial))
        if not desenhar:
            continue
        cor = CINZA if parcial else VERMELHO if sem else VERDE
        texto = 'incerto' if parcial else f'{"SEM FARDA" if sem else "farda"} {p_sem if sem else 1 - p_sem:.0%}'
        cv2.rectangle(saida, (x1, y1), (x2, y2), cor, 3)
        (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(saida, (x1, max(y1 - th - 10, 0)), (x1 + tw + 6, max(y1, th + 10)), cor, -1)
        cv2.putText(saida, texto, (x1 + 3, max(y1 - 5, th + 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2)

    if etapas:
        resumo['etapas'] = montar_etapas(img, detalhes, pessoas, decisoes, args)
    return saida, resumo


# ---------------------------------------------------------------- etapas intermediárias
def data_url(img, lado_max=720, qualidade=85):
    h, w = img.shape[:2]
    k = min(1.0, lado_max / max(h, w))
    if k < 1:
        img = cv2.resize(img, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, qualidade])
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.tobytes()).decode()


def espessura(img):
    return max(2, round(max(img.shape[:2]) / 400))


def etapa_mascara(img, detalhes, dilatar):
    """Etapa 2 — segmentação: máscara (silhueta) de cada pessoa, dilatada como no recorte, sobre a foto escurecida"""
    H, W = img.shape[:2]
    saida = (img * 0.35).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilatar, dilatar)) if dilatar > 1 else None
    for d in detalhes:
        m = np.zeros((H, W), np.uint8)
        if len(d['poligono']) >= 3:
            cv2.fillPoly(m, [d['poligono'].astype(np.int32)], 255)
        if kernel is not None:
            m = cv2.dilate(m, kernel)
        aproveitada = d['motivo'] is None
        cor = np.array(AZUL if aproveitada else CINZA, np.float32)
        dentro = m > 0
        saida[dentro] = (img[dentro] * 0.55 + cor * 0.45).astype(np.uint8)
        contornos, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(saida, contornos, -1, AZUL if aproveitada else CINZA, espessura(img))
    return saida


def etapa_pose(img, detalhes, conf_min):
    """Etapa 3 — pontos do corpo (YOLO-pose) e a linha onde a imagem é cortada para tirar o rosto"""
    saida = img.copy()
    t = espessura(img)
    for d in detalhes:
        x1, y1, x2, y2 = d['caixa']
        kps = d['kps']
        if kps is not None:
            for a, b in ESQUELETO:
                if kps[a, 2] >= conf_min and kps[b, 2] >= conf_min:
                    cv2.line(saida, (int(kps[a, 0]), int(kps[a, 1])), (int(kps[b, 0]), int(kps[b, 1])), AMARELO, t)
            for x, y, c in kps:
                if c >= conf_min:
                    cv2.circle(saida, (int(x), int(y)), t + 2, AZUL, -1)
        if d['corte'] is not None:
            y = int(d['corte'])
            for xa in range(x1, x2, 16):    # linha tracejada
                cv2.line(saida, (xa, y), (min(xa + 9, x2), y), VERMELHO, t)
            cv2.putText(saida, 'corte', (x1 + 4, max(y - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t / 2, VERMELHO, max(1, t - 1))
        if d['motivo']:
            cv2.rectangle(saida, (x1, y1), (x2, y2), CINZA, t)
            cv2.putText(saida, d['motivo'], (x1 + 4, y1 + 18 * t // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t / 2, CINZA, max(1, t - 1))
    return saida


def mapa_matiz(recorte):
    """
    Mostra só a MATIZ (canal H do HSV) de cada pixel, com saturação e brilho no máximo.
    Pixels quase sem cor (S baixo: branco, cinza, preto) ficam cinza, porque neles a matiz não significa nada.
    """
    hsv = cv2.cvtColor(recorte, cv2.COLOR_BGR2HSV)
    fundo = recorte.max(axis=2) <= 8
    neutro = (hsv[..., 1] < 50) | (hsv[..., 2] < 40)
    vis = hsv.copy()
    vis[..., 1] = 255
    vis[..., 2] = 255
    saida = cv2.cvtColor(vis, cv2.COLOR_HSV2BGR)
    saida[neutro] = (110, 110, 110)
    saida[fundo] = 0
    return saida


NOMES_MATIZ = [(10, 'vermelho'), (22, 'laranja'), (34, 'amarelo'), (85, 'verde'), (100, 'ciano'),
               (130, 'azul'), (160, 'roxo/rosa'), (180, 'vermelho')]


def nome_cor(h, s, v):
    if v < 50:
        return 'preto'
    if s < 50:
        return 'branco' if v > 190 else 'cinza'
    return next(n for lim, n in NOMES_MATIZ if h < lim)


def cor_predominante(parte):
    """
    Cor mais frequente de uma região (camisa ou calça), ignorando o fundo preto do recorte:
    histograma da matiz H (18 faixas) nos pixels com cor; se a maioria for neutra, histograma do brilho V.
    Devolve (nome, '#rrggbb', fração dos pixels da região que caem nessa faixa).
    """
    pix = parte[parte.max(axis=2) > 8]
    if len(pix) < 30:
        return None
    hsv = cv2.cvtColor(pix.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    colorido = (s >= 50) & (v >= 50)
    if colorido.mean() >= 0.35:
        faixa = np.minimum(h // 10, 17)
        hist = np.bincount(faixa[colorido], minlength=18)
        f = int(hist.argmax())
        sel = colorido & (faixa == f)
    else:
        faixa = np.minimum(v // 32, 7)
        hist = np.bincount(faixa[~colorido], minlength=8)
        f = int(hist.argmax())
        sel = ~colorido & (faixa == f)
    b, g, r = np.median(pix[sel], axis=0).astype(int)
    hh, ss, vv = np.median(hsv[sel], axis=0).astype(int)
    return {'nome': nome_cor(hh, ss, vv), 'hex': f'#{r:02x}{g:02x}{b:02x}', 'fracao': round(float(sel.mean()), 2),
            'hsv': [int(hh) * 2, round(ss / 2.55), round(vv / 2.55)]}   # H em graus, S e V em %


def montar_etapas(img, detalhes, pessoas, decisoes, args):
    pessoas_etapas = []
    for i, ((recorte, _, info), (p_sem, sem, parcial)) in enumerate(zip(pessoas, decisoes)):
        entrada = quadrado(recorte)
        h = recorte.shape[0]
        pessoas_etapas.append({
            'n': i + 1,
            'recorte': data_url(entrada, 256),
            'matiz': data_url(quadrado(mapa_matiz(recorte)), 256),
            'camisa': cor_predominante(recorte[:h // 2]),
            'calca': cor_predominante(recorte[h // 2:]),
            'p_sem': round(p_sem, 3),
            'decisao': 'incerto' if parcial else 'sem farda' if sem else 'com farda',
            'parcial': parcial,
        })
    descartadas = [d['motivo'] for d in detalhes if d['motivo']]
    return {
        'mascara': data_url(etapa_mascara(img, detalhes, args.dilatar)),
        'pose': data_url(etapa_pose(img, detalhes, args.conf_pontos)),
        'pessoas': pessoas_etapas,
        'descartadas': descartadas,
        'parametros': {'conf': args.conf, 'conf_pontos': args.conf_pontos, 'altura_min': args.altura_min,
                       'dilatar': args.dilatar, 'margem_pescoco': args.margem_pescoco,
                       'exigir': args.exigir, 'limiar': args.limiar},
    }
