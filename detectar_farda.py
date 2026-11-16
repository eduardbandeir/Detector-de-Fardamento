"""
detectar_farda.py — Detector de Farda
Classifica cada pessoa de uma imagem (usado pela aba "Detectar" da interface):
  1. recorta o corpo sem o rosto (mesmo recorte do treino, recortar_pessoas.py)
  2. o modelo treinado (modelo_farda.pt) diz se está com farda ou sem farda
  3. opcionalmente desenha as caixas: verde = com farda, vermelho = sem farda,
     cinza = incerto (pessoa de lado ou cortada pela borda: a roupa aparece pouco) — não conta nem como com nem como sem
"""

import cv2

from recortar_pessoas import processar_foto, quadrado

VERDE, VERMELHO, CINZA = (0, 200, 0), (0, 0, 230), (150, 150, 150)


def classificar(img, modelos, args, desenhar=True):
    """devolve (imagem marcada ou None, resumo); resumo['pessoas'] traz as caixas para desenhar fora daqui"""
    contagem = {k: 0 for k in ['pessoas', 'salvas', 'corpo incompleto', 'ombros não visíveis',
                               'muito pequena', 'sem pontos do corpo']}
    seg, pose, clf = modelos
    saida = img.copy() if desenhar else None
    resumo = {'com_farda': 0, 'sem_farda': 0, 'indefinidos': 0, 'pessoas': []}

    pessoas = processar_foto(img, seg, pose, args, contagem)
    if not pessoas:
        return saida, resumo

    resultados = clf([quadrado(r) for r, *_ in pessoas], imgsz=224, verbose=False)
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
        if not desenhar:
            continue
        cor = CINZA if parcial else VERMELHO if sem else VERDE
        texto = 'incerto' if parcial else f'{"SEM FARDA" if sem else "farda"} {p_sem if sem else 1 - p_sem:.0%}'
        cv2.rectangle(saida, (x1, y1), (x2, y2), cor, 3)
        (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(saida, (x1, max(y1 - th - 10, 0)), (x1 + tw + 6, max(y1, th + 10)), cor, -1)
        cv2.putText(saida, texto, (x1 + 3, max(y1 - 5, th + 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2)
    return saida, resumo
