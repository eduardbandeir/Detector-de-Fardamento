"""
treinar_automatico.py — Detector de Farda
Faz o treino inteiro sem nenhuma intervenção (é o que a interface roda quando o usuário envia fotos):

  1. Recorta as pessoas das fotos novas (pasta "fotos_novas") -> exemplos COM farda (recortes/com_farda).
     As fotos originais são apagadas logo após o recorte (os recortes não têm rosto).
  2. Prepara, só na 1ª vez, a base de comparação SEM farda a partir de um dataset público
     (COCO val2017), recortada exatamente do mesmo jeito.
  3. Monta o dataset (equilibrando as classes) e treina o classificador.
  4. Mede o acerto em fotos separadas para teste e salva modelo_farda.pt + modelo_info.json.

Ele imprime linhas que começam com "@@" para a interface mostrar o progresso:
    @@ETAPA <n> <texto>   @@PROG <feito> <total>   @@MSG <texto>   @@ERRO <texto>   @@FIM <json>

Uso manual:  python treinar_automatico.py
"""

import argparse
import glob
import json
import os
import random
import shutil
import sys
import time
import zipfile

import cv2
import numpy as np

PASTA = os.path.dirname(os.path.abspath(__file__))
os.chdir(PASTA)

from recortar_pessoas import (CABECA, EXTENSOES, ler_imagem, processar_foto, proximo_numero,  # noqa: E402
                              quadrado, salvar_imagem)

FOTOS_NOVAS = os.path.join(PASTA, 'fotos_novas')
COM_FARDA = os.path.join(PASTA, 'recortes', 'com_farda')
SEM_FARDA_EMPRESA = os.path.join(PASTA, 'recortes', 'sem_farda')     # opcional (legado)
PUBLICOS = os.path.join(PASTA, 'recortes_publicos')
CONFIG_PUBLICOS = os.path.join(PUBLICOS, '.config.json')
DADOS_PUBLICOS = os.path.join(PASTA, 'dados_publicos')
ZIP = os.path.join(DADOS_PUBLICOS, 'val2017.zip')
FOTOS_PUBLICAS = os.path.join(DADOS_PUBLICOS, 'val2017')
URL = 'http://images.cocodataset.org/zips/val2017.zip'
# pasta de trabalho do treino (dataset montado + saída do YOLO): apagada no fim de um treino bem-sucedido
TRABALHO = os.path.join(PASTA, 'treino_temp')
DATASET = os.path.join(TRABALHO, 'dataset')
MODELO = os.path.join(PASTA, 'modelo_farda.pt')
INFO = os.path.join(PASTA, 'modelo_info.json')
# quais exemplos ficaram para treino e quais para validação (usado pelo classificador de cor e por avaliar_testes.py)
DIVISAO = os.path.join(PASTA, 'divisao.json')

# padrão único para recorte no treino (empresa e base pública precisam ser iguais)
EXIGIR = 'joelhos'
FOTOS_PUBLICAS_USAR = 2000
MIN_EXEMPLOS = 8
EPOCAS = 40


def recorte_args():
    return argparse.Namespace(exigir=EXIGIR, fundo='preto', conf=0.4, conf_pontos=0.5, altura_min=150,
                              margem_pescoco=0.15, dilatar=9)


def avisar(tipo, *partes):
    print(f'\n@@{tipo} ' + ' '.join(str(p) for p in partes), flush=True)


def jpgs(pasta):
    return sorted(glob.glob(os.path.join(pasta, '*.jpg')))


def fotos_em(pasta):
    if not os.path.isdir(pasta):
        return []
    return sorted(p for p in glob.glob(os.path.join(pasta, '**', '*'), recursive=True)
                  if p.lower().endswith(EXTENSOES) and os.path.isfile(p))


_modelos = None


def modelos_recorte():
    global _modelos
    if _modelos is None:
        from ultralytics import YOLO
        _modelos = (YOLO('yolo11n-seg.pt'), YOLO('yolo11n-pose.pt'))
    return _modelos


def contagem_vazia():
    return {k: 0 for k in ['fotos', 'pessoas', 'salvas', 'corpo incompleto', 'ombros não visíveis',
                           'muito pequena', 'sem pontos do corpo', 'fotos ilegíveis']}


# ------------------------------------------------------------------ 1. fotos da empresa
def ja_recortado(img, seg, pose):
    """
    A imagem enviada já é um recorte pronto (corpo sem cabeça, fundo preto)?
    Recortar de novo perderia a pessoa (sem cabeça o detector de pose não acha os ombros)
    ou cortaria a gola. Regras medidas em 355 recortes x 3000 fotos do COCO (0 fotos confundidas):
      - fundo preto: >= 15% da imagem e >= 50% das laterais
      - uma pessoa cobre >= 80% de tudo que não é preto
      - nenhuma cabeça abaixo da faixa de 6% do topo (no recorte o detector às vezes "vê"
        uma cabeça na linha do corte do pescoço; cabeças reais nas fotos ficaram sempre abaixo de 9%)
    """
    h, w = img.shape[:2]
    preto = img.max(axis=2) <= 24
    lados = np.concatenate([preto[:, 0], preto[:, -1]])
    if preto.mean() < 0.15 or lados.mean() < 0.5:
        return False
    r = seg(img, classes=[0], conf=0.25, retina_masks=True, verbose=False)[0]
    if r.masks is None or not len(r.masks):
        return False
    m = np.zeros((h, w), np.uint8)
    for poli in r.masks.xy:
        if len(poli) >= 3:
            cv2.fillPoly(m, [poli.astype(np.int32)], 1)
    m = cv2.dilate(m, np.ones((15, 15), np.uint8)).astype(bool)
    if (m & ~preto).sum() < 0.8 * max((~preto).sum(), 1):
        return False
    p = pose(img, conf=0.25, verbose=False)[0]
    if p.keypoints is not None and len(p.keypoints):
        k = p.keypoints.data.cpu().numpy()[:, CABECA]          # (pessoas, 5, [x, y, conf])
        cabecas = k[k[:, :, 2] >= 0.5]
        if len(cabecas) and (cabecas[:, 1] > 0.06 * h).any():
            return False
    return True


def assinatura(img):
    """impressão digital simples (256 bits) para não guardar o mesmo recorte duas vezes"""
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (16, 16), interpolation=cv2.INTER_AREA)
    return (g > g.mean()).flatten()


class Vistos:
    """
    conjunto de assinaturas com tolerância: regravar o JPEG muda alguns bits.
    Medido: mesma imagem regravada/redimensionada <= 10 bits; pessoas diferentes >= 27 bits.
    """
    def __init__(self, imgs):
        self.a = [assinatura(i) for i in imgs if i is not None]

    def __contains__(self, s):
        return bool(self.a) and int(np.min(np.count_nonzero(np.array(self.a) != s, axis=1))) <= 16

    def add(self, s):
        self.a.append(s)


def recortar_fotos_novas():
    fotos = fotos_em(FOTOS_NOVAS)
    if not fotos:
        avisar('MSG', 'Nenhuma foto nova, usando os exemplos já aprendidos.')
        return
    seg, pose = modelos_recorte()
    args, contagem = recorte_args(), contagem_vazia()
    contagem['recortes prontos'] = contagem['repetidos'] = 0
    os.makedirs(COM_FARDA, exist_ok=True)
    vistos = Vistos(map(ler_imagem, jpgs(COM_FARDA)))
    # assinaturas das fotos já enviadas antes (as fotos em si são apagadas; só fica a assinatura)
    arq_enviadas = os.path.join(COM_FARDA, '.enviadas.npy')
    try:
        vistos.a += list(np.load(arq_enviadas))
    except (OSError, ValueError):
        pass
    enviadas = []
    n = proximo_numero(COM_FARDA)
    for i, caminho in enumerate(fotos, 1):
        img = ler_imagem(caminho)
        if img is None:
            contagem['fotos ilegíveis'] += 1
        elif assinatura(img) in vistos:         # a mesma imagem enviada de novo
            contagem['fotos'] += 1
            contagem['pessoas'] += 1
            contagem['repetidos'] += 1
        elif ja_recortado(img, seg, pose):
            contagem['fotos'] += 1
            contagem['pessoas'] += 1
            a = assinatura(img)
            if a in vistos:
                contagem['repetidos'] += 1
            else:
                vistos.add(a)
                salvar_imagem(os.path.join(COM_FARDA, f'recorte_{n:06d}.jpg'), img)
                n += 1
                contagem['salvas'] += 1
                contagem['recortes prontos'] += 1
        else:
            contagem['fotos'] += 1
            vistos.add(assinatura(img))     # lembra a imagem enviada, não só o recorte gerado
            enviadas.append(assinatura(img))
            for recorte, *_ in processar_foto(img, seg, pose, args, contagem):
                a = assinatura(recorte)
                if a in vistos:
                    contagem['repetidos'] += 1
                    contagem['salvas'] -= 1     # processar_foto já tinha contado
                    continue
                vistos.add(a)
                salvar_imagem(os.path.join(COM_FARDA, f'recorte_{n:06d}.jpg'), recorte)
                n += 1
        try:
            os.remove(caminho)      # privacidade: a foto original (com rosto) não fica guardada
        except OSError:
            pass
        avisar('PROG', i, len(fotos))
        avisar('MSG', f'{contagem["salvas"]} pessoa(s) encontradas em {i} de {len(fotos)} foto(s)')
    if enviadas:
        try:
            antigas = list(np.load(arq_enviadas))
        except (OSError, ValueError):
            antigas = []
        np.save(arq_enviadas, np.array(antigas + enviadas, dtype=bool))
    print(json.dumps(contagem, ensure_ascii=False))
    ignoradas = contagem['pessoas'] - contagem['salvas'] - contagem['repetidos']
    msg = f'{contagem["salvas"]} pessoa(s) aproveitadas de {len(fotos)} imagem(ns)'
    if ignoradas:
        msg += f' · {ignoradas} ignorada(s) (muito pequenas ou corpo cortado)'
    if contagem['repetidos']:
        msg += f' · {contagem["repetidos"]} já estavam aprendidas'
    avisar('MSG', msg)
    avisar('RECORTE', json.dumps({'fotos': len(fotos), 'aproveitadas': contagem['salvas'],
                                  'prontos': contagem['recortes prontos'], 'ignoradas': ignoradas,
                                  'repetidos': contagem['repetidos']}))


# ------------------------------------------------------------------ 2. base pública (sem farda)
def base_publica_pronta():
    try:
        with open(CONFIG_PUBLICOS, encoding='utf-8') as f:
            cfg = json.load(f)
        return cfg.get('exigir') == EXIGIR and len(jpgs(PUBLICOS)) > 0
    except (OSError, ValueError):
        return False


def baixar_zip():
    if os.path.exists(ZIP) and zipfile.is_zipfile(ZIP):
        return
    import requests
    os.makedirs(DADOS_PUBLICOS, exist_ok=True)
    avisar('MSG', 'Baixando fotos de referência (só na primeira vez, ~780 MB)…')
    parcial = ZIP + '.part'
    with requests.get(URL, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get('content-length', 0)) or 815_585_330
        feito, ultimo = 0, 0
        with open(parcial, 'wb') as f:
            for bloco in r.iter_content(1 << 20):
                f.write(bloco)
                feito += len(bloco)
                if time.time() - ultimo > 0.5:
                    ultimo = time.time()
                    avisar('PROG', feito // 1_000_000, total // 1_000_000)
                    avisar('MSG', f'Baixando fotos de referência: {feito / 1e6:.0f} de {total / 1e6:.0f} MB')
    os.replace(parcial, ZIP)


def extrair_zip():
    if os.path.isdir(FOTOS_PUBLICAS) and len(os.listdir(FOTOS_PUBLICAS)) >= 4900:
        return
    avisar('MSG', 'Descompactando fotos de referência…')
    with zipfile.ZipFile(ZIP) as z:
        membros = z.infolist()
        for i, m in enumerate(membros, 1):
            z.extract(m, DADOS_PUBLICOS)
            if i % 100 == 0 or i == len(membros):
                avisar('PROG', i, len(membros))


def preparar_base_publica():
    if base_publica_pronta():
        avisar('MSG', f'Base de comparação pronta ({len(jpgs(PUBLICOS))} pessoas).')
        return
    if len(fotos_em(FOTOS_PUBLICAS)) < 4900:      # já descompactadas: o zip não é necessário
        baixar_zip()
        extrair_zip()
    fotos = fotos_em(FOTOS_PUBLICAS)
    fotos = sorted(random.Random(42).sample(fotos, min(FOTOS_PUBLICAS_USAR, len(fotos))))
    seg, pose = modelos_recorte()
    args, contagem = recorte_args(), contagem_vazia()
    temp = PUBLICOS + '_novo'
    shutil.rmtree(temp, ignore_errors=True)
    os.makedirs(temp)
    n = 1
    for i, caminho in enumerate(fotos, 1):
        img = ler_imagem(caminho)
        if img is not None:
            for recorte, *_ in processar_foto(img, seg, pose, args, contagem):
                salvar_imagem(os.path.join(temp, f'recorte_{n:06d}.jpg'), recorte)
                n += 1
        if i % 5 == 0 or i == len(fotos):
            avisar('PROG', i, len(fotos))
            avisar('MSG', f'Preparando base de comparação: {i} de {len(fotos)} fotos ({n - 1} pessoas)')
    with open(os.path.join(temp, '.config.json'), 'w', encoding='utf-8') as f:
        json.dump({'exigir': EXIGIR, 'fotos': len(fotos), 'recortes': n - 1}, f)
    shutil.rmtree(PUBLICOS, ignore_errors=True)
    os.replace(temp, PUBLICOS)


# ------------------------------------------------------------------ 3. dataset + treino
DEGRADAR = 0.4      # fração das imagens de treino que ganham defeitos típicos de vídeo
TRONCO = 0.6        # chance de cada exemplo de treino ganhar também uma cópia só do tronco
VERSAO = 3          # versão da receita de treino (2 = cópias "com cara de vídeo"; 3 = cópias só do tronco);
                    # modelos de versões antigas pedem atualização na interface (VERSAO_TREINO em interface.py)


def tronco(img, rnd):
    """mantém só a parte de cima do recorte (do queixo até perto da cintura), cortada reto como na borda
    de um vídeo. Sem isso o modelo só conhece a farda de corpo inteiro e decide pela calça: quando a
    pessoa aparece só da cintura para cima, ele chama a farda de 'sem farda'."""
    linhas = np.where(img.max(axis=(1, 2)) > 8)[0]
    if len(linhas) < 20:
        return img
    topo, base = linhas[0], linhas[-1]
    corte = topo + int((base - topo) * rnd.uniform(0.3, 0.6))
    parte = img[:corte + 1]
    colunas = np.where(parte.max(axis=(0, 2)) > 8)[0]      # tira as sobras pretas dos lados
    return parte[:, colunas[0]:colunas[-1] + 1] if len(colunas) else parte


def degradar(img, rnd):
    """imita um quadro de vídeo/câmera: borrão de movimento, pessoa pequena (pouca resolução), compressão.
    As fotos de exemplo costumam ser nítidas; sem isso o modelo estranha o vídeo e chama a farda de 'sem farda'."""
    h, w = img.shape[:2]
    fundo = img.max(axis=2) <= 8                     # o fundo preto do recorte continua preto
    if rnd.random() < 0.7:                           # borrão de movimento, em qualquer direção
        k = rnd.choice([5, 7, 9, 11, 13, 15])
        ker = np.zeros((k, k), np.float32)
        ker[k // 2, :] = 1
        rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rnd.uniform(0, 180), 1)
        ker = cv2.warpAffine(ker, rot, (k, k))
        img = cv2.filter2D(img, -1, ker / max(ker.sum(), 1e-6))
    if rnd.random() < 0.6:                           # pessoa longe da câmera
        alt = rnd.randint(55, 140)
        if alt < h:
            p = cv2.resize(img, (max(1, round(w * alt / h)), alt), interpolation=cv2.INTER_AREA)
            img = cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)
    if rnd.random() < 0.6:                           # compressão do vídeo
        img = cv2.imdecode(cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, rnd.randint(25, 70)])[1], 1)
    img = img.copy()
    img[fundo] = 0
    return img


def montar_dataset():
    rnd = random.Random(42)
    com = jpgs(COM_FARDA)
    sem_empresa = jpgs(SEM_FARDA_EMPRESA)
    publicos = jpgs(PUBLICOS)
    rnd.shuffle(publicos)
    publicos = publicos[:min(len(publicos), max(3 * len(com), 200))]
    shutil.rmtree(DATASET, ignore_errors=True)

    def separar(lista):
        lista = lista[:]
        rnd.shuffle(lista)
        n_val = max(1, int(round(len(lista) * 0.2)))
        return lista[n_val:], lista[:n_val]

    def gravar(lista, parte, classe, repetir=1):
        destino = os.path.join(DATASET, parte, classe)
        os.makedirs(destino, exist_ok=True)
        # cópias "com cara de vídeo" na mesma proporção nas duas classes (senão o borrão vira pista);
        # quando há repetição, a 1ª cópia de cada exemplo fica sempre nítida
        chance = 0 if parte != 'train' else min(1.0, DEGRADAR * repetir / (repetir - 1)) if repetir > 1 else DEGRADAR
        k = 0
        for caminho in lista:
            img = ler_imagem(caminho)
            if img is None:
                continue
            copias = []
            for c in range(repetir):
                q = img
                if (repetir == 1 or c > 0) and rnd.random() < chance:
                    q = degradar(img, rnd)
                copias.append(q)
            # + cópias só do tronco (como em vídeos de entrevista/selfie, em que a calça não aparece)
            if parte == 'train':
                for _ in range(repetir):
                    if rnd.random() < TRONCO:
                        q = tronco(img, rnd)
                        copias.append(degradar(q, rnd) if rnd.random() < DEGRADAR else q)
            else:
                # o teste também tem a versão só do tronco: o "melhor modelo" é escolhido pelo acerto
                # nos dois casos (senão o treino para cedo, quando acerta o corpo inteiro e ainda erra o tronco)
                copias.append(tronco(img, rnd))
            for q in copias:
                cv2.imencode('.jpg', quadrado(q), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(
                    os.path.join(destino, f'{classe}_{k:05d}.jpg'))
                k += 1
        return k

    com_tr, com_val = separar(com)
    sem_tr, sem_val = separar(sem_empresa + publicos)
    rel = lambda lista: sorted(os.path.relpath(c, PASTA).replace(os.sep, '/') for c in lista)
    with open(DIVISAO, 'w', encoding='utf-8') as f:
        json.dump({'com_treino': rel(com_tr), 'com_val': rel(com_val),
                   'sem_treino': rel(sem_tr), 'sem_val': rel(sem_val)}, f, indent=1)
    # a classe com farda costuma ter bem menos exemplos: repete (o aumento de dados varia cada cópia)
    repetir = max(1, min(5, round(len(sem_tr) / max(len(com_tr), 1) / 1.5)))
    gravar(com_tr, 'train', 'com_farda', repetir)
    gravar(com_val, 'val', 'com_farda')
    gravar(sem_tr, 'train', 'sem_farda')
    gravar(sem_val, 'val', 'sem_farda')
    print(f'com_farda: {len(com_tr)}×{repetir} treino / {len(com_val)} teste · '
          f'sem_farda: {len(sem_tr)} treino / {len(sem_val)} teste', flush=True)
    return len(com), len(sem_empresa) + len(publicos)


def treinar():
    from ultralytics import YOLO
    modelo = YOLO('yolo11n-cls.pt')

    def fim_epoca(trainer):
        acc = (trainer.metrics or {}).get('metrics/accuracy_top1')
        n = min(trainer.epoch + 1, trainer.epochs)     # a validação final dispara mais uma vez
        avisar('PROG', n, trainer.epochs)
        avisar('MSG', f'Treinando: rodada {n} de {trainer.epochs}'
               + (f' · acerto nos testes {acc:.0%}' if acc is not None else ''))

    modelo.add_callback('on_fit_epoch_end', fim_epoca)
    modelo.train(data=DATASET, epochs=EPOCAS, imgsz=224, batch=32, patience=15,
                 project=os.path.join(TRABALHO, 'runs'), name='farda', exist_ok=True,
                 hsv_h=0.005, hsv_s=0.3, hsv_v=0.3, fliplr=0.5, workers=0, plots=False)
    return str(modelo.trainer.best)


def treinar_classificador_cor():
    """classificador por cor HSV (classificador_cor.py), com os MESMOS exemplos de treino da rede neural"""
    import classificador_cor as cc
    with open(DIVISAO, encoding='utf-8') as f:
        div = json.load(f)
    ler = lambda lista: [i for i in (ler_imagem(os.path.join(PASTA, c)) for c in lista) if i is not None]
    modelo = cc.treinar_cor(ler(div['com_treino']), ler(div['sem_treino']))
    cc.salvar(modelo)
    return modelo


def avaliar_cor(modelo):
    """acerto do classificador de cor nas mesmas imagens de validação usadas para a rede neural"""
    import classificador_cor as cc
    acerto = {}
    for classe in ('com_farda', 'sem_farda'):
        imgs = [i for i in map(ler_imagem, jpgs(os.path.join(DATASET, 'val', classe))) if i is not None]
        certos = sum((cc.p_sem_farda(i, modelo) >= 0.5) == (classe == 'sem_farda') for i in imgs)
        acerto[classe] = certos / len(imgs) if imgs else None
    return acerto


def calibrar_combinacao(pt, modelo_cor):
    """
    Escolhe sozinho quanto confiar na rede e quanto na cor (classificador_cor.escolher_peso).
    Usa as imagens de validação (corpo inteiro e só o tronco, como já estão no dataset) e também
    cópias com defeitos de câmera, para o peso valer em vídeo e não só em fotos boas.
    O peso fica salvo dentro de modelo_cor.json.
    """
    import classificador_cor as cc
    from ultralytics import YOLO
    clf = YOLO(pt)
    rnd = random.Random(11)
    imgs, sem = [], []
    for classe in ('com_farda', 'sem_farda'):
        for c in jpgs(os.path.join(DATASET, 'val', classe)):
            img = ler_imagem(c)
            if img is None:
                continue
            for versao in (img, degradar(img, rnd)):
                imgs.append(versao)
                sem.append(classe == 'sem_farda')
    p_rede = []
    for i in range(0, len(imgs), 32):
        for r in clf([quadrado(x) for x in imgs[i:i + 32]], imgsz=224, verbose=False):
            p_rede.append(float(r.probs.data[[k for k, v in r.names.items() if v == 'sem_farda'][0]]))
    p_cor = [cc.p_sem_farda(x, modelo_cor) for x in imgs]
    peso, tabela = cc.escolher_peso(p_rede, p_cor, sem)
    modelo_cor.update(peso_rede=peso, calibracao=tabela)
    cc.salvar(modelo_cor)
    p = [cc.combinar(a, b, peso) for a, b in zip(p_rede, p_cor)]
    acerto = {'com_farda': float(np.mean([q < 0.5 for q, s_ in zip(p, sem) if not s_])),
              'sem_farda': float(np.mean([q >= 0.5 for q, s_ in zip(p, sem) if s_]))}
    print(f'Combinação automática: {peso:.2f} x rede + {1 - peso:.2f} x cor · acerto {acerto}', flush=True)
    return peso, acerto


def treinar_so_cor():
    """
    Treina só o classificador de cor (python classificador_cor.py), sem refazer a rede neural.
    A divisão treino/validação é refeita com a mesma semente do treino completo, então coincide com a da rede.
    """
    montar_dataset()
    modelo = treinar_classificador_cor()
    acerto = avaliar_cor(modelo)
    print('Classificador de cor salvo em modelo_cor.json · acerto na validação:', acerto)
    peso, acerto_comb = calibrar_combinacao(MODELO, modelo)
    if os.path.exists(INFO):
        with open(INFO, encoding='utf-8') as f:
            info = json.load(f)
        info.update(acerto_cor_com=acerto['com_farda'], acerto_cor_sem=acerto['sem_farda'], peso_rede=peso,
                    acerto_comb_com=acerto_comb['com_farda'], acerto_comb_sem=acerto_comb['sem_farda'])
        with open(INFO, 'w', encoding='utf-8') as f:
            json.dump(info, f)
    shutil.rmtree(TRABALHO, ignore_errors=True)


def avaliar(melhor):
    from ultralytics import YOLO
    clf = YOLO(melhor)
    acerto = {}
    for classe in ('com_farda', 'sem_farda'):
        imgs = jpgs(os.path.join(DATASET, 'val', classe))
        certos = 0
        for i in range(0, len(imgs), 32):
            for res in clf(imgs[i:i + 32], imgsz=224, verbose=False):
                nome = res.names[int(res.probs.top1)]
                certos += nome == classe
        acerto[classe] = certos / len(imgs) if imgs else None
    return acerto


# ------------------------------------------------------------------ 5. exemplos suspeitos
SUSPEITOS = 'suspeitos.json'        # dentro de COM_FARDA: {nome: pontuação}
CONFIRMADOS = 'confirmados.json'    # dentro de COM_FARDA: nomes que o usuário disse que estão certos


def cores(img):
    """distribuição de cor da metade de cima (camisa) e de baixo (calça), ignorando o fundo preto"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = (img.max(axis=2) > 24).astype(np.uint8)
    h = m.shape[0]
    partes = []
    for a, b in ((0, h // 2), (h // 2, h)):
        hist = cv2.calcHist([hsv[a:b]], [0, 1, 2], m[a:b], [12, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
        partes.append(hist / max(hist.sum(), 1))
    return np.sqrt(np.concatenate(partes))


def _regressao(X, y, l2, voltas=300):
    w, b = np.zeros(X.shape[1]), 0.0
    peso = np.where(y == 1, (len(y) - y.sum()) / max(y.sum(), 1), 1.0)     # equilibra as classes
    for _ in range(voltas):
        g = (1 / (1 + np.exp(-(X @ w + b))) - y) * peso
        w -= 0.5 * (X.T @ g / len(y) + l2 * w / len(y))
        b -= 0.5 * g.mean()
    return w, b


def suspeita_por_cor(com, sem, dobras=5):
    """
    Para cada exemplo com farda: chance de ser 'sem farda' segundo um classificador de cor que
    NÃO viu esse exemplo (validação cruzada). Assim um exemplo errado não "se defende" sozinho.
    """
    Xc = np.array([cores(i) for i in com])
    Xp = np.array([cores(i) for i in sem])
    tudo = np.vstack([Xc, Xp])
    mu, sd = tudo.mean(0), tudo.std(0) + 1e-6
    Zc, Zp = (Xc - mu) / sd, (Xp - mu) / sd
    idx = np.arange(len(Zc))
    np.random.RandomState(0).shuffle(idx)
    out = np.zeros(len(Zc))
    for d in np.array_split(idx, dobras):
        tr = np.setdiff1d(idx, d)
        X = np.vstack([Zc[tr], Zp])
        y = np.r_[np.ones(len(tr)), np.zeros(len(Zp))]
        w, b = _regressao(X, y, l2=len(y) * 0.05)
        out[d] = 1 - 1 / (1 + np.exp(-(Zc[d] @ w + b)))
    return out


def marcar_suspeitos(melhor):
    """
    Marca exemplos 'com farda' que provavelmente estão sem farda (enviados por engano).
    Medido em 102 exemplos reais com 21 errados removidos pelo usuário: juntos, os dois critérios
    acharam os 12 claramente sem farda entre os primeiros marcados.
    """
    nomes = [os.path.basename(p) for p in jpgs(COM_FARDA)]
    destino = os.path.join(COM_FARDA, SUSPEITOS)
    if len(nomes) < 10:
        if os.path.exists(destino):
            os.remove(destino)
        return 0
    try:
        with open(os.path.join(COM_FARDA, CONFIRMADOS), encoding='utf-8') as f:
            confirmados = set(json.load(f))
    except (OSError, ValueError):
        confirmados = set()

    com = [ler_imagem(os.path.join(COM_FARDA, n)) for n in nomes]
    pub = jpgs(PUBLICOS)
    random.Random(0).shuffle(pub)
    sem = [i for i in map(ler_imagem, pub[:400] + jpgs(SEM_FARDA_EMPRESA)) if i is not None]
    s_cor = suspeita_por_cor(com, sem)

    from ultralytics import YOLO
    clf = YOLO(melhor)
    s_mod = []
    for i in range(0, len(com), 32):
        for r in clf([quadrado(x) for x in com[i:i + 32]], imgsz=224, verbose=False):
            s_mod.append(float(r.probs.data[[k for k, v in r.names.items() if v == 'sem_farda'][0]]))

    nota = np.maximum(s_cor, np.array(s_mod))
    cand = sorted(((float(s), n) for s, n in zip(nota, nomes) if s >= 0.5 and n not in confirmados), reverse=True)
    cand = cand[:max(3, len(nomes) // 4)]           # nunca marca mais que 1/4 dos exemplos
    with open(destino, 'w', encoding='utf-8') as f:
        json.dump({n: round(s, 2) for s, n in cand}, f)
    return len(cand)


def main():
    t0 = time.time()
    avisar('ETAPA', 1, 'Encontrando pessoas nas fotos')
    recortar_fotos_novas()
    n_com = len(jpgs(COM_FARDA))
    if n_com < MIN_EXEMPLOS:
        avisar('ERRO', f'Encontrei só {n_com} pessoa(s) com a farda até agora. Envie mais fotos: '
               f'o mínimo é {MIN_EXEMPLOS} pessoas (o ideal é 30 ou mais), mostrando o corpo pelo menos até os joelhos.')
        sys.exit(2)

    avisar('ETAPA', 2, 'Preparando a base de comparação')
    preparar_base_publica()

    avisar('ETAPA', 3, 'Treinando o modelo')
    avisar('MSG', 'Organizando os exemplos…')
    n_com, n_sem = montar_dataset()
    melhor = treinar()

    avisar('ETAPA', 4, 'Conferindo o resultado')
    acerto = avaliar(melhor)
    avisar('MSG', 'Treinando o classificador por cor (HSV)…')
    modelo_cor = treinar_classificador_cor()
    acerto_cor = avaliar_cor(modelo_cor)
    avisar('MSG', 'Calibrando a combinação dos dois classificadores…')
    peso, acerto_comb = calibrar_combinacao(melhor, modelo_cor)
    avisar('MSG', 'Procurando exemplos que parecem estar sem farda…')
    n_suspeitos = marcar_suspeitos(melhor)
    tmp = MODELO + '.tmp'
    shutil.copy(melhor, tmp)
    os.replace(tmp, MODELO)
    info = {'data': time.time(), 'exemplos': n_com, 'comparacao': n_sem,
            'acerto_com': acerto['com_farda'], 'acerto_sem': acerto['sem_farda'],
            'acerto_cor_com': acerto_cor['com_farda'], 'acerto_cor_sem': acerto_cor['sem_farda'],
            'peso_rede': peso, 'acerto_comb_com': acerto_comb['com_farda'], 'acerto_comb_sem': acerto_comb['sem_farda'],
            'suspeitos': n_suspeitos, 'duracao': time.time() - t0, 'versao': VERSAO}
    with open(INFO, 'w', encoding='utf-8') as f:
        json.dump(info, f)
    shutil.rmtree(TRABALHO, ignore_errors=True)     # o modelo já foi copiado; o resto é temporário
    avisar('FIM', json.dumps(info))


if __name__ == '__main__':
    main()
