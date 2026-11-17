"""
gerar_figuras.py — Detector de Farda
Gera as figuras do relatório (pasta relatorio/figuras):
  • etapas_<foto>.jpg   — entrada, segmentação, pontos do corpo + corte, resultado (mesmas imagens da interface)
  • pessoa_<foto>.jpg   — recorte, mapa de matiz HSV e máscara da cor da farda de cada pessoa
  • perfil_farda.jpg    — exemplos com farda e a máscara HSV da cor aprendida (camisa e calça)

Uso:  python gerar_figuras.py [fotos...]     (sem argumentos usa duas fotos do COCO)
"""

import argparse
import base64
import glob
import os
import sys

import cv2
import numpy as np

PASTA = os.path.dirname(os.path.abspath(__file__))
os.chdir(PASTA)

import classificador_cor as cc  # noqa: E402
from detectar_farda import classificar, etapa_mascara_hsv  # noqa: E402
from recortar_pessoas import ler_imagem, quadrado, salvar_imagem  # noqa: E402

SAIDA = os.path.join(PASTA, 'relatorio', 'figuras')
PADRAO = ['dados_publicos/val2017/000000000785.jpg', 'dados_publicos/val2017/000000000872.jpg']


def de_data_url(u):
    return cv2.imdecode(np.frombuffer(base64.b64decode(u.split(',', 1)[1]), np.uint8), cv2.IMREAD_COLOR)


def legenda(img, texto, alt=30):
    faixa = np.full((alt, img.shape[1], 3), 255, np.uint8)
    cv2.putText(faixa, texto, (6, alt - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
    return np.vstack([img, faixa])


def lado_a_lado(imgs, altura):
    return np.hstack([cv2.resize(i, (round(i.shape[1] * altura / i.shape[0]), altura)) for i in imgs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('fotos', nargs='*', default=PADRAO)
    a = ap.parse_args()
    from ultralytics import YOLO
    os.makedirs(SAIDA, exist_ok=True)
    modelos = (YOLO('yolo11n-seg.pt'), YOLO('yolo11n-pose.pt'), YOLO('modelo_farda.pt'))
    args = argparse.Namespace(limiar=0.5, exigir='joelhos', fundo='preto', conf=0.4, conf_pontos=0.5,
                              altura_min=150, margem_pescoco=0.15, dilatar=9, imgsz=640, retina=True)
    for f in a.fotos:
        img = ler_imagem(f)
        if img is None:
            print('não consegui ler', f, file=sys.stderr)
            continue
        nome = os.path.splitext(os.path.basename(f))[0]
        saida, r = classificar(img, modelos, args, desenhar=True, etapas=True)
        e = r['etapas']
        quadros = [legenda(img, '1. entrada'), legenda(de_data_url(e['mascara']), '2. segmentacao'),
                   legenda(de_data_url(e['pose']), '3. pontos do corpo + corte'), legenda(saida, 'resultado final')]
        salvar_imagem(os.path.join(SAIDA, f'etapas_{nome}.jpg'), lado_a_lado(quadros, 300), 90)
        for p in e['pessoas']:
            q = [legenda(de_data_url(p['recorte']), '4. recorte'), legenda(de_data_url(p['matiz']), '5. matiz (H)')]
            if 'mascara_hsv' in p:
                q.append(legenda(de_data_url(p['mascara_hsv']), f'6. inRange: {p["fracao_camisa"]:.0%} / {p["fracao_calca"]:.0%}'))
            salvar_imagem(os.path.join(SAIDA, f'pessoa_{nome}_{p["n"]}.jpg'), lado_a_lado(q, 256), 90)
        print(nome, [(p['decisao'], p['p_rede'], p['p_cor']) for p in e['pessoas']])

    # perfil de cor da farda nos exemplos (recortes sem rosto)
    modelo = cc.carregar()
    exemplos = sorted(glob.glob(os.path.join('recortes', 'com_farda', '*.jpg')))[::10][:6]
    if modelo and exemplos:
        cima, baixo = [], []
        for c in exemplos:
            rec = ler_imagem(c)
            cima.append(quadrado(rec, 180))
            baixo.append(quadrado(etapa_mascara_hsv(rec, modelo['perfis']), 180))
        fig = np.vstack([np.hstack(cima), np.hstack(baixo)])
        texto = f'camisa: {cc.descrever_perfil(modelo["perfis"][0])} | calca: {cc.descrever_perfil(modelo["perfis"][1])}'
        texto = texto.replace('°', ' graus').replace('≥', '>=').replace('≤', '<=').replace('±', '+/-').replace('–', '-')
        salvar_imagem(os.path.join(SAIDA, 'perfil_farda.jpg'), legenda(fig, texto), 90)
    print('figuras em', os.path.relpath(SAIDA, PASTA))


if __name__ == '__main__':
    main()
