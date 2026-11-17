"""
classificador_cor.py — Detector de Farda
Classificador "com farda / sem farda" feito pelo grupo, SEM rede neural, só com processamento de imagem clássico:

  1. Espaço de cor HSV (cv2.cvtColor): separa a cor (H = matiz) da intensidade (S = saturação, V = brilho),
     o que deixa a cor da roupa menos sensível à iluminação do que no BGR.
  2. Perfil de cor da farda: a partir dos exemplos com farda, acha a faixa HSV mais frequente da camisa
     (metade de cima do recorte) e da calça (metade de baixo).
  3. Máscara HSV (cv2.inRange): marca os pixels da roupa que estão na cor da farda; a fração marcada
     em cada metade vira uma característica.
  4. Histograma de cor HSV (cv2.calcHist, 12 x 4 x 4 faixas) de cada metade, ignorando o fundo preto.
  5. Regressão logística implementada à mão (numpy, gradiente descendente) sobre essas características.

O recorte da pessoa (sem rosto e sem fundo) vem de recortar_pessoas.py, igual ao da rede neural:
assim as duas abordagens recebem exatamente a mesma entrada e podem ser comparadas.

Uso manual (treina só este classificador com os exemplos atuais):  python classificador_cor.py
"""

import json
import os

import cv2
import numpy as np

PASTA = os.path.dirname(os.path.abspath(__file__))
MODELO_COR = os.path.join(PASTA, 'modelo_cor.json')

BINS = (12, 4, 4)                      # faixas de H, S e V do histograma
FUNDO = 24                             # pixels com max(B,G,R) <= FUNDO são fundo preto do recorte
S_MIN, V_MIN = 50, 50                  # abaixo disso o pixel é "neutro" (branco/cinza/preto): a matiz não vale
TOL_H = 12                             # tolerância da matiz em torno do pico (H do OpenCV vai de 0 a 179)
TOL_V = 45                             # tolerância do brilho em torno do pico, para roupas neutras (V de 0 a 255)
CAMISA, CALCA = 0, 1


# ---------------------------------------------------------------- partes do recorte
def metades(recorte):
    """
    (camisa, calça): metade de cima e metade de baixo do CORPO no recorte.
    Mede pelas linhas que têm corpo, para não contar as faixas pretas de quando o recorte vira quadrado.
    """
    linhas = np.where(recorte.max(axis=(1, 2)) > FUNDO)[0]
    topo, base = (linhas[0], linhas[-1] + 1) if len(linhas) else (0, recorte.shape[0])
    meio = (topo + base) // 2
    return recorte[topo:meio], recorte[meio:base]


def corpo(img):
    """máscara (uint8 0/1) dos pixels que não são o fundo preto do recorte"""
    return (img.max(axis=2) > FUNDO).astype(np.uint8)


# ---------------------------------------------------------------- perfil de cor da farda
def perfil_de_cor(partes):
    """
    Faixa HSV mais típica de uma parte (camisa ou calça) em vários exemplos com farda.
    Compara dois candidatos e fica com o que cobre mais pixels da roupa:
      - colorido: janela de matiz H em torno do pico do histograma de H (pixels com S e V altos);
      - neutro (branco, cinza, preto): janela de brilho V em torno do pico do histograma de V (pixels com S baixo).
    Assim braços (pele) ou uma faixa colorida não "roubam" a cor de uma camisa branca.
    Devolve faixas [(baixo HSV), (alto HSV)] para cv2.inRange (o vermelho dá a volta no 0/180).
    """
    pix = np.concatenate([cv2.cvtColor(p, cv2.COLOR_BGR2HSV)[corpo(p) > 0] for p in partes if p.size])
    if len(pix) < 50:
        return None
    h, s, v = pix[:, 0].astype(int), pix[:, 1].astype(int), pix[:, 2].astype(int)
    colorido = (s >= S_MIN) & (v >= V_MIN)

    hist_h = np.bincount(h[colorido], minlength=180).astype(float)
    hist_h = np.convolve(np.r_[hist_h[-TOL_H:], hist_h, hist_h[:TOL_H]], np.ones(2 * TOL_H + 1), 'valid')  # janela circular
    pico_h = int(hist_h.argmax())
    cobre_cor = hist_h[pico_h] / len(pix)

    hist_v = np.convolve(np.bincount(v[~colorido], minlength=256).astype(float), np.ones(2 * TOL_V + 1), 'same')
    pico_v = int(hist_v.argmax())
    cobre_neutro = hist_v[pico_v] / len(pix)

    if cobre_cor >= cobre_neutro:
        a, b = pico_h - TOL_H, pico_h + TOL_H
        s_baixo = int(max(S_MIN, np.percentile(s[colorido], 10)))
        intervalos = [(a, b)] if 0 <= a and b <= 179 else [(a % 180, 179), (0, b % 180)]
        return {'tipo': 'matiz', 'pico_h': pico_h, 'cobre': round(float(cobre_cor), 2),
                'faixas': [((lo, s_baixo, V_MIN), (hi, 255, 255)) for lo, hi in intervalos]}
    return {'tipo': 'neutro', 'pico_v': pico_v, 'cobre': round(float(cobre_neutro), 2),
            'faixas': [((0, 0, max(0, pico_v - TOL_V)), (179, S_MIN + 10, min(255, pico_v + TOL_V)))]}


def mascara_farda(parte, perfil):
    """Máscara HSV: 255 nos pixels da roupa que estão na faixa de cor da farda (cv2.inRange)"""
    if perfil is None or not parte.size:
        return np.zeros(parte.shape[:2], np.uint8)
    hsv = cv2.cvtColor(parte, cv2.COLOR_BGR2HSV)
    m = np.zeros(parte.shape[:2], np.uint8)
    for lo, hi in perfil['faixas']:
        m |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    m[corpo(parte) == 0] = 0
    # abertura morfológica: tira pontinhos isolados (ruído) da máscara
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def fracao_na_cor(parte, perfil):
    area = int(corpo(parte).sum())
    return float((mascara_farda(parte, perfil) > 0).sum() / area) if area else 0.0


# ---------------------------------------------------------------- características
def histograma(parte):
    hsv = cv2.cvtColor(parte, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], corpo(parte), list(BINS), [0, 180, 0, 256, 0, 256]).flatten()
    return np.sqrt(hist / max(hist.sum(), 1))     # raiz: diminui o peso das faixas muito cheias


def caracteristicas(recorte, perfis):
    camisa, calca = metades(recorte)
    return np.concatenate([histograma(camisa), histograma(calca),
                           [fracao_na_cor(camisa, perfis[CAMISA]), fracao_na_cor(calca, perfis[CALCA])]])


# ---------------------------------------------------------------- regressão logística (feita à mão)
def sigmoide(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def regressao(X, y, l2, voltas=400, passo=0.5):
    """
    Regressão logística com gradiente descendente e regularização L2.
    As classes são equilibradas pelo peso (a classe com farda costuma ter bem menos exemplos).
    """
    w, b = np.zeros(X.shape[1]), 0.0
    peso = np.where(y == 1, (len(y) - y.sum()) / max(y.sum(), 1), 1.0)
    for _ in range(voltas):
        g = (sigmoide(X @ w + b) - y) * peso
        w -= passo * (X.T @ g / len(y) + l2 * w / len(y))
        b -= passo * g.mean()
    return w, b


def treinar_cor(com, sem):
    """
    com, sem: listas de recortes (BGR) com farda e sem farda.
    Devolve o modelo (dicionário que vai para modelo_cor.json). Classe 1 = SEM farda.
    """
    perfis = [perfil_de_cor([metades(r)[i] for r in com]) for i in (CAMISA, CALCA)]
    X = np.array([caracteristicas(r, perfis) for r in list(com) + list(sem)])
    y = np.r_[np.zeros(len(com)), np.ones(len(sem))]
    mu, sd = X.mean(0), X.std(0) + 1e-6
    w, b = regressao((X - mu) / sd, y, l2=len(y) * 0.05)
    return {'perfis': perfis, 'mu': mu.tolist(), 'sd': sd.tolist(), 'w': w.tolist(), 'b': float(b), 'bins': list(BINS)}


def p_sem_farda(recorte, modelo):
    """probabilidade de a pessoa estar SEM farda segundo o classificador de cor"""
    x = (caracteristicas(recorte, modelo['perfis']) - np.array(modelo['mu'])) / np.array(modelo['sd'])
    return float(sigmoide(x @ np.array(modelo['w']) + modelo['b']))


# ---------------------------------------------------------------- combinação automática com a rede neural
PESO_PADRAO = 0.7      # usado só se o treino ainda não calibrou o peso


def combinar(p_rede, p_cor, peso_rede):
    """
    Decisão final do sistema: média ponderada das duas probabilidades de "sem farda".
    O peso é escolhido automaticamente no treino (escolher_peso); se faltar uma das opiniões, usa a outra.
    """
    if p_cor is None:
        return p_rede
    if p_rede is None:
        return p_cor
    return peso_rede * p_rede + (1 - peso_rede) * p_cor


def escolher_peso(p_rede, p_cor, sem):
    """
    Escolhe o peso da rede (0 = só cor, 1 = só rede, de 0,05 em 0,05) que mais acerta nas imagens de validação.
    Critério principal: acurácia EQUILIBRADA (média do acerto com farda e sem farda, para a classe menor
    pesar igual), tirada a média nos rigores de 0,3 a 0,7, para o peso valer em toda a faixa do controle
    de rigor da interface. Desempate: menor log-loss equilibrada (acertar com mais folga).
    Devolve (peso, tabela [(peso, acurácia equilibrada, log-loss), ...]).
    """
    p_rede, p_cor, sem = np.asarray(p_rede, float), np.asarray(p_cor, float), np.asarray(sem, bool)
    tabela = []
    for w in np.round(np.linspace(0, 1, 21), 2):
        p = np.clip(w * p_rede + (1 - w) * p_cor, 1e-4, 1 - 1e-4)
        acc = np.mean([((p[~sem] < l).mean() + (p[sem] >= l).mean()) / 2 for l in (0.3, 0.4, 0.5, 0.6, 0.7)])
        perda = (-np.log(p[sem]).mean() - np.log(1 - p[~sem]).mean()) / 2
        tabela.append((float(w), round(float(acc), 4), round(float(perda), 4)))
    melhor = max(tabela, key=lambda t: (t[1], -t[2]))[0]
    return melhor, tabela


def peso_rede(modelo):
    return modelo.get('peso_rede', PESO_PADRAO) if modelo else 1.0


def salvar(modelo, caminho=MODELO_COR):
    with open(caminho, 'w', encoding='utf-8') as f:
        json.dump(modelo, f)


_cache = {}


def carregar(caminho=MODELO_COR):
    """modelo de cor salvo (ou None se ainda não foi treinado); recarrega se o arquivo mudar"""
    if not os.path.exists(caminho):
        return None
    m = os.path.getmtime(caminho)
    if _cache.get('m') != m:
        with open(caminho, encoding='utf-8') as f:
            _cache.update(m=m, modelo=json.load(f))
    return _cache['modelo']


def descrever_perfil(perfil):
    """texto curto da faixa de cor, para a interface e o relatório"""
    if perfil is None:
        return '—'
    lo, hi = perfil['faixas'][0]
    if perfil['tipo'] == 'neutro':
        return f'neutra: S ≤ {round(hi[1] / 2.55)}%, V {round(lo[2] / 2.55)}–{round(hi[2] / 2.55)}%'
    return f'H {perfil["pico_h"] * 2}° ± {TOL_H * 2}°, S ≥ {round(lo[1] / 2.55)}%, V ≥ {round(lo[2] / 2.55)}%'


if __name__ == '__main__':
    from treinar_automatico import treinar_so_cor
    treinar_so_cor()
