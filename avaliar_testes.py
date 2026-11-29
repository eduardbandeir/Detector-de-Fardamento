"""
avaliar_testes.py — Detector de Farda
Testa e compara a rede neural, o classificador por cor HSV e a decisão COMBINADA (a que o sistema usa,
com o peso escolhido sozinho no treino) em imagens que NÃO foram usadas no treino,
e gera as tabelas, gráficos e exemplos de acerto/erro para o relatório (pasta resultados_testes/).

Conjuntos avaliados:
  • teste_reservado — imagens nunca vistas em nenhum ajuste:
        sem farda: pessoas do COCO val2017 tiradas das ~3000 fotos que o treino NÃO usa
                   (o treino usa só 2000 das 5000; as outras ficam reservadas para teste);
        + as fotos que o grupo colocar em testes/com_farda e testes/sem_farda (fotos inteiras ou recortes prontos).
  • validacao — os 20% separados no treino (divisao.json). Foram usados para escolher a melhor época
        da rede neural, então NÃO são um teste totalmente independente; aparecem só como referência.
  • robustez — as mesmas imagens da validação com condições piores: só o tronco (pessoa cortada na cintura,
        como em vídeo) e com defeitos de câmera (borrão de movimento, baixa resolução, compressão JPEG).

Uso:
    python avaliar_testes.py                 (padrão: 800 fotos reservadas do COCO)
    python avaliar_testes.py --coco 300      (mais rápido)
    python avaliar_testes.py --limiar 0.6

Coloque as fotos de teste do grupo em:
    testes/com_farda/   pessoas COM a farda (fotos diferentes das enviadas em "Ensinar a farda")
    testes/sem_farda/   pessoas SEM a farda (de preferência no mesmo ambiente: é o caso mais difícil)
A pasta testes/ fica fora do Git (.gitignore), porque as fotos inteiras têm rostos.
"""

import argparse
import csv
import json
import os
import random
import time

import cv2
import numpy as np

PASTA = os.path.dirname(os.path.abspath(__file__))
os.chdir(PASTA)

import classificador_cor as cc  # noqa: E402
from recortar_pessoas import ler_imagem, processar_foto, quadrado, salvar_imagem  # noqa: E402
from treinar_automatico import (DIVISAO, FOTOS_PUBLICAS, FOTOS_PUBLICAS_USAR, MODELO, degradar,  # noqa: E402
                                fotos_em, ja_recortado, modelos_recorte, recorte_args, tronco)

SAIDA = os.path.join(PASTA, 'resultados_testes')
TESTES = os.path.join(PASTA, 'testes')
CLASSES = ('com_farda', 'sem_farda')
NOMES = {'rede': 'Rede neural (YOLO-cls)', 'cor': 'Cor HSV (grupo)', 'comb': 'Combinada (usada pelo sistema)'}
METODOS = ('rede', 'cor', 'comb')


# ---------------------------------------------------------------- montagem dos conjuntos
def coco_reservado(n, rnd):
    """fotos do COCO que o treino NÃO usou (mesmo sorteio de preparar_base_publica)"""
    fotos = fotos_em(FOTOS_PUBLICAS)
    if not fotos:
        return []
    usadas = set(random.Random(42).sample(fotos, min(FOTOS_PUBLICAS_USAR, len(fotos))))
    livres = [f for f in fotos if f not in usadas]
    rnd.shuffle(livres)
    return livres[:n]


def recortes_de(caminhos, classe, origem, seg, pose, args):
    """recorta as pessoas de cada foto (ou usa a imagem direto se já for um recorte pronto)"""
    itens, contagem = [], {k: 0 for k in ['pessoas', 'salvas', 'corpo incompleto', 'ombros não visíveis',
                                          'muito pequena', 'sem pontos do corpo']}
    for i, c in enumerate(caminhos, 1):
        img = ler_imagem(c)
        if img is None:
            continue
        nome = os.path.relpath(c, PASTA).replace(os.sep, '/')
        if origem != 'coco' and ja_recortado(img, seg, pose):
            itens.append({'recorte': img, 'classe': classe, 'origem': origem, 'arquivo': nome})
            continue
        for k, (r, *_rest) in enumerate(processar_foto(img, seg, pose, args, contagem)):
            itens.append({'recorte': r, 'classe': classe, 'origem': origem, 'arquivo': f'{nome}#{k + 1}'})
        if i % 100 == 0:
            print(f'  {origem}: {i}/{len(caminhos)} fotos, {len(itens)} pessoas', flush=True)
    return itens


def conjunto_validacao():
    if not os.path.exists(DIVISAO):
        return []
    with open(DIVISAO, encoding='utf-8') as f:
        div = json.load(f)
    itens = []
    for chave, classe in (('com_val', 'com_farda'), ('sem_val', 'sem_farda')):
        for c in div[chave]:
            img = ler_imagem(os.path.join(PASTA, c))
            if img is not None:
                itens.append({'recorte': img, 'classe': classe, 'origem': 'validacao', 'arquivo': c})
    return itens


def conjunto_robustez(validacao, rnd):
    itens = []
    for x in validacao:
        for origem, f in (('tronco', tronco), ('degradado', degradar)):
            itens.append(dict(x, recorte=f(x['recorte'], rnd), origem=origem))
    return itens


# ---------------------------------------------------------------- classificação
def classificar_todos(itens, clf, modelo_cor):
    tempos = {'rede': 0.0, 'cor': 0.0}
    for i in range(0, len(itens), 32):
        lote = itens[i:i + 32]
        t = time.perf_counter()
        res = clf([quadrado(x['recorte']) for x in lote], imgsz=224, verbose=False)
        tempos['rede'] += time.perf_counter() - t
        for x, r in zip(lote, res):
            x['p_rede'] = float(r.probs.data[[k for k, v in r.names.items() if v == 'sem_farda'][0]])
        t = time.perf_counter()
        for x in lote:
            x['p_cor'] = cc.p_sem_farda(x['recorte'], modelo_cor)
        tempos['cor'] += time.perf_counter() - t
        for x in lote:
            x['p_comb'] = cc.combinar(x['p_rede'], x['p_cor'], cc.peso_rede(modelo_cor))
    return {k: 1000 * v / max(len(itens), 1) for k, v in tempos.items()}   # ms por pessoa


def metricas(itens, metodo, limiar):
    """'positivo' = SEM farda (é o que o sistema precisa apontar)"""
    vp = sum(x['classe'] == 'sem_farda' and x['p_' + metodo] >= limiar for x in itens)
    fn = sum(x['classe'] == 'sem_farda' and x['p_' + metodo] < limiar for x in itens)
    fp = sum(x['classe'] == 'com_farda' and x['p_' + metodo] >= limiar for x in itens)
    vn = sum(x['classe'] == 'com_farda' and x['p_' + metodo] < limiar for x in itens)
    div = lambda a, b: a / b if b else None
    prec, rec = div(vp, vp + fp), div(vp, vp + fn)
    acc_com, acc_sem = div(vn, vn + fp), div(vp, vp + fn)
    return {'vp': vp, 'fn': fn, 'fp': fp, 'vn': vn,
            'acuracia': div(vp + vn, vp + vn + fp + fn),
            'acerto_com': acc_com, 'acerto_sem': acc_sem,
            'acuracia_equilibrada': (acc_com + acc_sem) / 2 if acc_com is not None and acc_sem is not None else None,
            'precisao_sem': prec, 'revocacao_sem': rec,
            'f1_sem': div(2 * prec * rec, prec + rec) if prec and rec else None}


# ---------------------------------------------------------------- figuras
def grade(itens, titulo_de, colunas=8, lado=160, maximo=24):
    """mosaico de recortes com uma legenda embaixo de cada um"""
    itens = itens[:maximo]
    if not itens:
        return None
    linhas = (len(itens) + colunas - 1) // colunas
    alt = lado + 34
    tela = np.full((linhas * alt, colunas * lado, 3), 255, np.uint8)
    for i, x in enumerate(itens):
        y0, x0 = (i // colunas) * alt, (i % colunas) * lado
        tela[y0:y0 + lado, x0:x0 + lado] = quadrado(x['recorte'], lado)
        for j, linha in enumerate(titulo_de(x)):
            cv2.putText(tela, linha, (x0 + 4, y0 + lado + 14 + 14 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (30, 30, 30), 1)
    return tela


def graficos(itens, limiar, nome_conj):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # matrizes de confusão
    fig, eixos = plt.subplots(1, 3, figsize=(13, 3.9))
    for ax, metodo in zip(eixos, METODOS):
        m = metricas(itens, metodo, limiar)
        mat = np.array([[m['vn'], m['fp']], [m['fn'], m['vp']]])
        ax.imshow(mat, cmap='Blues')
        for (i, j), v in np.ndenumerate(mat):
            ax.text(j, i, str(v), ha='center', va='center', fontsize=14,
                    color='white' if v > mat.max() / 2 else 'black')
        ax.set_xticks([0, 1], ['previsto\ncom farda', 'previsto\nsem farda'])
        ax.set_yticks([0, 1], ['real\ncom farda', 'real\nsem farda'])
        ax.set_title(f'{NOMES[metodo]}\nacurácia equilibrada {fmt(m["acuracia_equilibrada"])}')
    fig.tight_layout()
    fig.savefig(os.path.join(SAIDA, f'matrizes_{nome_conj}.png'), dpi=130)
    plt.close(fig)

    # acerto de cada classe conforme o rigor (limiar)
    ls = np.linspace(0.05, 0.95, 19)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for metodo, estilo in (('rede', ':'), ('cor', '--'), ('comb', '-')):
        ax.plot(ls, [metricas(itens, metodo, l)['acerto_com'] or 0 for l in ls], estilo, color='#14935a',
                label=f'{NOMES[metodo]} · acerto com farda')
        ax.plot(ls, [metricas(itens, metodo, l)['acerto_sem'] or 0 for l in ls], estilo, color='#d23b3b',
                label=f'{NOMES[metodo]} · acerto sem farda')
    ax.axvline(limiar, color='gray', lw=1)
    ax.set_xlabel('rigor (limiar de "sem farda")')
    ax.set_ylabel('acerto')
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7.5, loc='lower center')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(SAIDA, f'limiar_{nome_conj}.png'), dpi=130)
    plt.close(fig)


def fmt(v):
    return '—' if v is None else f'{v:.1%}'.replace('.', ',')


# ---------------------------------------------------------------- principal
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--coco', type=int, default=800, help='quantas fotos reservadas do COCO usar (sem farda)')
    ap.add_argument('--limiar', type=float, default=0.5, help='rigor para apontar "sem farda"')
    a = ap.parse_args()

    from ultralytics import YOLO
    if not os.path.exists(MODELO):
        raise SystemExit('Treine o modelo primeiro (interface → "Ensinar a farda").')
    modelo_cor = cc.carregar()
    if modelo_cor is None:
        raise SystemExit('Falta o classificador de cor: rode  python classificador_cor.py')
    clf = YOLO(MODELO)
    seg, pose = modelos_recorte()
    args = recorte_args()
    os.makedirs(SAIDA, exist_ok=True)
    rnd = random.Random(7)

    print('Montando o teste reservado…', flush=True)
    reservado = recortes_de(coco_reservado(a.coco, rnd), 'sem_farda', 'coco', seg, pose, args)
    # fotos do grupo: mesma regra da interface (padrão "nada"), para aceitar quem aparece só da cintura para cima
    args_grupo = argparse.Namespace(**dict(vars(args), exigir='nada'))
    for classe in CLASSES:
        reservado += recortes_de(fotos_em(os.path.join(TESTES, classe)), classe, 'grupo', seg, pose, args_grupo)
    validacao = conjunto_validacao()
    conjuntos = {'teste_reservado': reservado, 'validacao': validacao,
                 'robustez': conjunto_robustez(validacao, random.Random(3))}

    resumo, linhas_csv = {'limiar': a.limiar, 'peso_rede': cc.peso_rede(modelo_cor), 'conjuntos': {}}, []
    for nome, itens in conjuntos.items():
        if not itens:
            continue
        print(f'Classificando {nome}: {len(itens)} pessoas…', flush=True)
        tempos = classificar_todos(itens, clf, modelo_cor)
        resumo['conjuntos'][nome] = {
            'pessoas': {c: sum(x['classe'] == c for x in itens) for c in CLASSES},
            'origens': {o: sum(x['origem'] == o for x in itens) for o in sorted({x['origem'] for x in itens})},
            'ms_por_pessoa': {k: round(v, 2) for k, v in tempos.items()},
            'metodos': {m: metricas(itens, m, a.limiar) for m in METODOS},
        }
        graficos(itens, a.limiar, nome)
        for x in itens:
            linhas_csv.append([nome, x['origem'], x['arquivo'], x['classe']]
                              + [round(x['p_' + m], 4) for m in METODOS]
                              + [int((x['p_' + m] >= a.limiar) == (x['classe'] == 'sem_farda')) for m in METODOS])
        # exemplos de erro e acerto (recortes sem rosto)
        legenda = lambda x: [f'real: {x["classe"].replace("_", " ")}',
                             f'rede {x["p_rede"]:.0%} cor {x["p_cor"]:.0%} comb {x["p_comb"]:.0%}']
        for metodo in METODOS:
            erros = [x for x in itens if (x['p_' + metodo] >= a.limiar) != (x['classe'] == 'sem_farda')]
            erros.sort(key=lambda x: -abs(x['p_' + metodo] - a.limiar))
            g = grade(erros, legenda)
            caminho = os.path.join(SAIDA, f'erros_{metodo}_{nome}.jpg')
            if g is not None:
                salvar_imagem(caminho, g, 90)
            elif os.path.exists(caminho):
                os.remove(caminho)
        acertos = [x for x in itens if all((x['p_' + m] >= a.limiar) == (x['classe'] == 'sem_farda') for m in METODOS)]
        rnd.shuffle(acertos)
        acertos.sort(key=lambda x: x['classe'])
        g = grade(acertos[:8] + [x for x in acertos if x['classe'] == 'sem_farda'][:8], legenda, maximo=16)
        if g is not None:
            salvar_imagem(os.path.join(SAIDA, f'acertos_{nome}.jpg'), g, 90)

    with open(os.path.join(SAIDA, 'resultados.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f, delimiter=';')
        w.writerow(['conjunto', 'origem', 'arquivo', 'classe_real'] + [f'p_sem_{m}' for m in METODOS]
                   + [f'acertou_{m}' for m in METODOS])
        w.writerows(linhas_csv)
    with open(os.path.join(SAIDA, 'resumo.json'), 'w', encoding='utf-8') as f:
        json.dump(resumo, f, indent=1, ensure_ascii=False)
    escrever_md(resumo)
    print(f'Pronto. Veja {os.path.relpath(SAIDA, PASTA)}/RESULTADOS.md')


def escrever_md(resumo):
    L = [f'# Resultados dos testes', '',
         f'Gerado por `python avaliar_testes.py` · rigor (limiar de "sem farda") = {resumo["limiar"]} · '
         f'combinada = {resumo["peso_rede"]:.2f} × rede + {1 - resumo["peso_rede"]:.2f} × cor (peso escolhido no treino).', '',
         '"Positivo" = pessoa **sem farda** (é o que o sistema precisa apontar).', '']
    for nome, r in resumo['conjuntos'].items():
        titulo = {'teste_reservado': 'Teste reservado (imagens nunca usadas no treino)',
                  'validacao': 'Validação (20% separados no treino, usados para escolher a época da rede)',
                  'robustez': 'Robustez (validação só com o tronco e com borrão/baixa resolução/compressão)'}[nome]
        L += [f'## {titulo}', '',
              f'Pessoas: {r["pessoas"]["com_farda"]} com farda · {r["pessoas"]["sem_farda"]} sem farda · origem: '
              + ', '.join(f'{k} = {v}' for k, v in r['origens'].items()), '',
              '| Métrica | ' + ' | '.join(NOMES[m] for m in METODOS) + ' |', '|---|---|---|---|']
        for chave, rotulo in (('acerto_com', 'Acerto em quem está com farda'), ('acerto_sem', 'Acerto em quem está sem farda'),
                              ('acuracia_equilibrada', 'Acurácia equilibrada'), ('acuracia', 'Acurácia'),
                              ('precisao_sem', 'Precisão ("sem farda")'), ('revocacao_sem', 'Revocação ("sem farda")'),
                              ('f1_sem', 'F1 ("sem farda")')):
            L.append(f'| {rotulo} | ' + ' | '.join(fmt(r['metodos'][m][chave]) for m in METODOS) + ' |')
        L.append('| VP / FN / FP / VN | ' + ' | '.join(
            '{vp} / {fn} / {fp} / {vn}'.format(**r['metodos'][m]) for m in METODOS) + ' |')
        tempos = dict(r['ms_por_pessoa'], comb=r['ms_por_pessoa']['rede'] + r['ms_por_pessoa']['cor'])
        L.append('| Tempo por pessoa (só o classificador) | ' + ' | '.join(
            f'{tempos[m]:.1f} ms'.replace('.', ',') for m in METODOS) + ' |')
        L += ['', f'![Matrizes de confusão](matrizes_{nome}.png)', '', f'![Acerto conforme o rigor](limiar_{nome}.png)', '']
        for m in METODOS:
            if os.path.exists(os.path.join(SAIDA, f'erros_{m}_{nome}.jpg')):
                L += [f'Erros — {NOMES[m]} (os mais confiantes primeiro):', '', f'![Erros {m}](erros_{m}_{nome}.jpg)', '']
        if os.path.exists(os.path.join(SAIDA, f'acertos_{nome}.jpg')):
            L += ['Exemplos em que os dois acertaram:', '', f'![Acertos](acertos_{nome}.jpg)', '']
    with open(os.path.join(SAIDA, 'RESULTADOS.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L))


if __name__ == '__main__':
    main()
