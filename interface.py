"""
interface.py — Detector de Farda (interface gráfica no navegador)

Uso:
    python interface.py            (ou dê dois cliques em "Abrir Interface.bat")

Abre http://127.0.0.1:8765 no navegador. Tudo roda no seu computador:
o servidor só aceita conexões da própria máquina e nenhuma imagem é enviada para fora.

Duas telas:
  • Ensinar a farda — o usuário arrasta fotos de pessoas com a farda e o treino roda sozinho
    (treinar_automatico.py: recorte, base de comparação pública, dataset e treino).
  • Detectar — analisa imagens ou a webcam com o modelo treinado.
"""

import argparse
import base64
import codecs
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

PASTA = os.path.dirname(os.path.abspath(__file__))
os.chdir(PASTA)   # os scripts usam caminhos relativos para os modelos YOLO
PORTA = 8765
EXT = ('.jpg', '.jpeg', '.jfif', '.png', '.webp', '.bmp')
FOTOS_NOVAS = 'fotos_novas'
EXEMPLOS = os.path.join('recortes', 'com_farda')
REMOVIDOS = os.path.join('recortes', 'descartados')
MODELO = os.path.join(PASTA, 'modelo_farda.pt')
INFO = os.path.join(PASTA, 'modelo_info.json')
MODELO_COR = os.path.join(PASTA, 'modelo_cor.json')          # classificador por cor HSV (classificador_cor.py)
DIVISAO = os.path.join(PASTA, 'divisao.json')                # exemplos de treino x validação do último treino
VERSAO_TREINO = 3   # igual a VERSAO em treinar_automatico.py


class Erro(Exception):
    pass


# erros de quando o navegador desiste da conexão no meio (WinError 10053/10054, "broken pipe")
DESCONEXAO = (ConnectionAbortedError, ConnectionResetError, BrokenPipeError)


class Servidor(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], DESCONEXAO):
            return      # desconexão do navegador: normal, não polui o terminal
        super().handle_error(request, client_address)


# ---------------------------------------------------------------- utilidades
def imagens(pasta, recursivo=False):
    caminho = os.path.join(PASTA, pasta)
    if not os.path.isdir(caminho):
        return []
    if recursivo:
        return [os.path.join(r, f) for r, _, fs in os.walk(caminho) for f in fs if f.lower().endswith(EXT)]
    return sorted(f for f in os.listdir(caminho) if f.lower().endswith(EXT)
                  and os.path.isfile(os.path.join(caminho, f)))


def seguro(relativo):
    """caminho absoluto dentro da pasta do projeto, ou erro"""
    p = os.path.realpath(os.path.join(PASTA, relativo))
    if not p.startswith(os.path.realpath(PASTA) + os.sep):
        raise Erro('caminho inválido')
    return p


def nome_livre(pasta, nome):
    base, ext = os.path.splitext(nome)
    destino, i = os.path.join(pasta, nome), 1
    while os.path.exists(destino):
        destino = os.path.join(pasta, f'{base}_{i}{ext}')
        i += 1
    return destino


def migrar_legado():
    """versão antiga: recortes soltos em recortes/ eram usados como 'com farda'"""
    pasta = os.path.join(PASTA, EXEMPLOS)
    soltos = imagens('recortes')
    if soltos and not os.path.isdir(pasta):
        os.makedirs(pasta)
        for nome in soltos:
            shutil.move(os.path.join(PASTA, 'recortes', nome), pasta)


def info_modelo():
    if not os.path.exists(MODELO):
        return None
    try:
        with open(INFO, encoding='utf-8') as f:
            info = json.load(f)
    except (OSError, ValueError):
        info = {}
    info.setdefault('data', os.path.getmtime(MODELO))
    return info


# ---------------------------------------------------------------- detecção
ACELERADO = os.path.join(PASTA, 'acelerado')
# tamanho de entrada da rede por modo: imagens = máxima precisão; webcam = mais rápido
MODOS = {'imagem': {'imgsz': 640, 'retina': True},
         'equilibrado': {'imgsz': 640, 'retina': False},
         'rapido': {'imgsz': 416, 'retina': False}}
_det = {}           # (modo, mtime do modelo) -> (seg, pose, clf)
_det_lock = threading.Lock()


_openvino = []


def openvino_disponivel():
    """o OpenVINO é opcional: só é usado se estiver instalado (pip install openvino)"""
    if not _openvino:
        import importlib.util
        _openvino.append(importlib.util.find_spec('openvino') is not None)
    return _openvino[0]


def carregar(pt, imgsz, tarefa):
    """
    Carrega um modelo YOLO. Se o OpenVINO (runtime da Intel, ~2x mais rápido em CPU) estiver instalado,
    converte o modelo uma vez e usa a versão convertida; se algo falhar, volta para o PyTorch normal.
    """
    from ultralytics import YOLO
    if openvino_disponivel():
        try:
            nome = f'{os.path.splitext(os.path.basename(pt))[0]}_{imgsz}'
            destino = os.path.join(ACELERADO, f'{nome}_openvino_model')
            if not os.path.isdir(destino) or os.path.getmtime(destino) < os.path.getmtime(pt):
                os.makedirs(ACELERADO, exist_ok=True)
                shutil.rmtree(destino, ignore_errors=True)
                copia = os.path.join(ACELERADO, nome + '.pt')
                shutil.copy(pt, copia)
                YOLO(copia).export(format='openvino', imgsz=imgsz, half=False, verbose=False)
            return YOLO(destino, task=tarefa)
        except Exception as e:  # noqa: BLE001
            print(f'OpenVINO indisponível para {pt} ({type(e).__name__}: {e}); usando PyTorch.')
    return YOLO(pt, task=tarefa)


def modelos_para(cfg):
    """modelos (seg, pose, classificador) do tamanho de entrada do modo; carrega uma vez e guarda. Chamar com _det_lock."""
    chave = (cfg['imgsz'], os.path.getmtime(MODELO))
    if chave not in _det:
        # remove modelos de farda antigos da memória
        for k in [k for k in _det if k[1] != chave[1]]:
            del _det[k]
        _det[chave] = (carregar('yolo11n-seg.pt', cfg['imgsz'], 'segment'),
                       carregar('yolo11n-pose.pt', cfg['imgsz'], 'pose'),
                       carregar(MODELO, 224, 'classify'))
    return _det[chave]


def aquecer():
    """
    Carrega os modelos e roda uma análise "de mentira" logo que o servidor abre, em segundo plano.
    Sem isso a PRIMEIRA análise demorava ~10 s (carregar 3 modelos), e a webcam parecia lenta para começar.
    """
    if not os.path.exists(MODELO):
        return
    t = time.time()
    falso = np.full((320, 320, 3), 128, np.uint8)
    for modo in ('equilibrado', 'imagem', 'rapido'):
        try:
            with _det_lock:
                seg, pose, clf = modelos_para(MODOS[modo])
                seg(falso, imgsz=MODOS[modo]['imgsz'], verbose=False)
                pose(falso, imgsz=MODOS[modo]['imgsz'], verbose=False)
                clf(falso, imgsz=224, verbose=False)
        except Exception as e:  # noqa: BLE001 — se falhar, a primeira análise carrega normalmente
            print(f'Aquecimento ({modo}) falhou: {type(e).__name__}: {e}')
            return
    print(f'Modelos prontos em {time.time() - t:.1f} s.')


def detectar(dados, limiar, exigir, modo='imagem', etapas=True):
    if not os.path.exists(MODELO):
        raise Erro('Ainda não há um modelo. Ensine a farda primeiro, na aba "Ensinar a farda".')
    if exigir not in ('tornozelos', 'joelhos', 'nada'):
        exigir = 'nada'
    cfg = MODOS.get(modo, MODOS['imagem'])
    img = cv2.imdecode(np.frombuffer(dados, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise Erro('Não consegui ler essa imagem.')

    with _det_lock:
        from detectar_farda import classificar
        modelos = modelos_para(cfg)
        args = argparse.Namespace(limiar=limiar, exigir=exigir, fundo='preto', conf=0.4, conf_pontos=0.5,
                                  altura_min=150, margem_pescoco=0.15, dilatar=9,
                                  lado_etapas=720 if modo == 'imagem' else 480, **cfg)
        webcam = modo in MODOS and modo != 'imagem'     # webcam: as caixas são desenhadas no navegador
        # etapas intermediárias: sempre nas imagens; na webcam, quando o painel de etapas pede (etapas=1)
        saida, resumo = classificar(img, modelos, args, desenhar=not webcam, etapas=etapas or not webcam)

    resumo['largura'], resumo['altura'] = img.shape[1], img.shape[0]
    if webcam:      # a webcam desenha as caixas no navegador, por cima do vídeo ao vivo
        return resumo
    ok, buf = cv2.imencode('.jpg', saida, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return {'imagem': 'data:image/jpeg;base64,' + base64.b64encode(buf.tobytes()).decode(), **resumo}


# ---------------------------------------------------------------- treino automático (processo separado)
class Treino:
    proc = None
    log = ''
    inicio = 0.0
    fim = None
    codigo = None
    etapa = 0
    etapa_texto = ''
    feito = 0
    total = 0
    msg = ''
    erro = ''
    recorte = None      # resumo do recorte das fotos novas
    resultado = None
    pendente = False    # chegaram fotos novas durante o treino: treina de novo no fim
    cancelado = False


treino = Treino()
_lock = threading.Lock()


def rodando():
    return treino.proc is not None and treino.proc.poll() is None


def aprender():
    with _lock:
        if rodando():
            treino.pendente = True
            return {'fila': True}
        env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
        flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
        proc = subprocess.Popen([sys.executable, '-u', 'treinar_automatico.py'], cwd=PASTA, env=env,
                                creationflags=flags, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL)
        t = treino
        t.proc, t.inicio, t.fim, t.codigo, t.log = proc, time.time(), None, None, ''
        t.etapa, t.etapa_texto, t.feito, t.total, t.msg, t.erro = 0, 'Começando…', 0, 0, '', ''
        t.recorte, t.resultado, t.pendente, t.cancelado = None, None, False, False
        threading.Thread(target=_ler_saida, args=(proc,), daemon=True).start()
        return {'fila': False}


def _linha(l):
    l = l.strip()
    if not l.startswith('@@'):
        return
    tipo, _, resto = l[2:].partition(' ')
    try:
        if tipo == 'ETAPA':
            n, _, texto = resto.partition(' ')
            treino.etapa, treino.etapa_texto, treino.feito, treino.total, treino.msg = int(n), texto, 0, 0, ''
        elif tipo == 'PROG':
            a, b = resto.split()
            treino.feito, treino.total = int(a), int(b)
        elif tipo == 'MSG':
            treino.msg = resto
        elif tipo == 'ERRO':
            treino.erro = resto
        elif tipo == 'RECORTE':
            treino.recorte = json.loads(resto)
        elif tipo == 'FIM':
            treino.resultado = json.loads(resto)
    except ValueError:
        pass


def _ler_saida(proc):
    dec = codecs.getincrementaldecoder('utf-8')(errors='replace')
    resto = ''
    while True:
        bloco = proc.stdout.read1(4096)
        if not bloco:
            break
        texto = dec.decode(bloco)
        treino.log = (treino.log + texto)[-200_000:]
        partes = re.split(r'[\r\n]', resto + texto)
        resto = partes.pop()
        for p in partes:
            _linha(p)
    _linha(resto)
    proc.wait()
    if proc is not treino.proc:
        return
    treino.codigo, treino.fim = proc.returncode, time.time()
    if treino.cancelado:
        treino.erro = 'Treino cancelado.'
    elif proc.returncode != 0 and not treino.erro:
        ultimas = [l for l in re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', treino.log).splitlines() if l.strip()]
        treino.erro = 'Algo deu errado durante o treino. ' + (ultimas[-1][:200] if ultimas else '')
    if treino.pendente and not treino.cancelado:
        aprender()


def cancelar():
    if rodando():
        treino.cancelado = True
        treino.pendente = False
        treino.proc.terminate()


# ---------------------------------------------------------------- estado
def status():
    t = treino
    modelo = info_modelo()
    n_ex = len(imagens(EXEMPLOS))
    pendentes = len(imagens(FOTOS_NOVAS, True))
    # pede atualização se mudaram os exemplos, se há fotos esperando (ex.: correções vindas do relatório da webcam)
    # ou se o modelo foi treinado com uma receita antiga (VERSAO em treinar_automatico.py)
    return {
        'modelo': modelo,
        'exemplos': n_ex,
        'suspeitos': len(suspeitos()),
        'pendentes': pendentes,
        'desatualizado': bool(modelo and (modelo.get('exemplos') is not None and modelo['exemplos'] != n_ex
                                          or pendentes > 0 or modelo.get('versao', 1) < VERSAO_TREINO
                                          or not os.path.exists(MODELO_COR))),
        'treino': {'rodando': rodando(), 'codigo': t.codigo, 'inicio': t.inicio, 'fim': t.fim,
                   'etapa': t.etapa, 'etapa_texto': t.etapa_texto, 'feito': t.feito, 'total': t.total,
                   'msg': t.msg, 'erro': t.erro, 'recorte': t.recorte, 'resultado': t.resultado,
                   'pendente': t.pendente, 'log': t.log[-30_000:]},
    }


def recomecar():
    """apaga tudo o que foi aprendido (para ensinar outra farda). A base pública de comparação fica."""
    if rodando():
        raise Erro('Espere o treino atual terminar (ou cancele) antes de recomeçar.')
    n = len(imagens(EXEMPLOS))
    for pasta in (EXEMPLOS, os.path.join('recortes', 'sem_farda'), REMOVIDOS, FOTOS_NOVAS, 'treino_temp'):
        shutil.rmtree(seguro(pasta), ignore_errors=True)
    for arq in (MODELO, INFO, MODELO_COR, DIVISAO):
        if os.path.exists(arq):
            os.remove(arq)
    if os.path.isdir(ACELERADO):    # versões convertidas do modelo de farda antigo
        for nome in os.listdir(ACELERADO):
            if nome.startswith('modelo_farda'):
                caminho = os.path.join(ACELERADO, nome)
                shutil.rmtree(caminho) if os.path.isdir(caminho) else os.remove(caminho)
    with _det_lock:
        _det.clear()
    treino.fim = treino.codigo = treino.resultado = treino.recorte = None
    treino.erro, treino.log = '', ''
    return {'apagados': n}


def enviar_foto(nome, dados):
    nome = os.path.basename(nome or 'foto.jpg')
    if not nome.lower().endswith(EXT):
        raise Erro(f'{nome}: formato não suportado')
    pasta = os.path.join(PASTA, FOTOS_NOVAS)
    os.makedirs(pasta, exist_ok=True)
    with open(nome_livre(pasta, nome), 'wb') as f:
        f.write(dados)


def _json(nome, padrao):
    try:
        with open(os.path.join(PASTA, EXEMPLOS, nome), encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return padrao


def _gravar_json(nome, dados):
    pasta = os.path.join(PASTA, EXEMPLOS)
    os.makedirs(pasta, exist_ok=True)
    with open(os.path.join(pasta, nome), 'w', encoding='utf-8') as f:
        json.dump(dados, f)


def suspeitos():
    """{nome: pontuação} dos exemplos marcados no último treino que ainda existem"""
    existentes = set(imagens(EXEMPLOS))
    return {n: s for n, s in _json('suspeitos.json', {}).items() if n in existentes}


def listar_exemplos():
    sus = suspeitos()
    nomes = imagens(EXEMPLOS)[::-1]                          # mais novos primeiro
    nomes.sort(key=lambda n: -sus.get(n, -1))                # suspeitos (mais suspeitos) antes
    return [{'nome': n, 'suspeito': sus.get(n)} for n in nomes]


def remover_exemplo(nome):
    if rodando():
        raise Erro('Espere o treino atual terminar para remover exemplos.')
    nome = os.path.basename(nome or '')
    origem = seguro(os.path.join(EXEMPLOS, nome))
    if not os.path.isfile(origem):
        raise Erro('exemplo não encontrado')
    destino = seguro(REMOVIDOS)
    os.makedirs(destino, exist_ok=True)
    shutil.move(origem, nome_livre(destino, nome))
    sus = _json('suspeitos.json', {})
    if sus.pop(nome, None) is not None:
        _gravar_json('suspeitos.json', sus)
    return {'ok': True}


def confirmar_exemplo(nome):
    """o usuário disse que o exemplo suspeito está mesmo com farda: não marca mais"""
    nome = os.path.basename(nome or '')
    if nome not in imagens(EXEMPLOS):
        raise Erro('exemplo não encontrado')
    sus = _json('suspeitos.json', {})
    sus.pop(nome, None)
    _gravar_json('suspeitos.json', sus)
    conf = set(_json('confirmados.json', []))
    conf.add(nome)
    _gravar_json('confirmados.json', sorted(conf))
    return {'ok': True}


# ---------------------------------------------------------------- servidor HTTP
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _enviar(self, codigo, corpo, tipo='application/json; charset=utf-8', cache=False):
        if isinstance(corpo, (dict, list)):
            corpo = json.dumps(corpo, ensure_ascii=False).encode()
        try:
            self.send_response(codigo)
            self.send_header('Content-Type', tipo)
            self.send_header('Content-Length', str(len(corpo)))
            self.send_header('Cache-Control', 'max-age=300' if cache else 'no-store')
            self.end_headers()
            self.wfile.write(corpo)
        except DESCONEXAO:
            # o navegador fechou a conexão antes da resposta (página recarregada/fechada no meio de uma análise):
            # não há para quem responder, então só ignora
            self.close_connection = True

    def _corpo(self):
        return self.rfile.read(int(self.headers.get('Content-Length', 0) or 0))

    def _rotear(self, metodo):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if metodo == 'GET':
                if url.path in ('/', '/index.html'):
                    with open(os.path.join(PASTA, 'interface.html'), 'rb') as f:
                        return self._enviar(200, f.read(), 'text/html; charset=utf-8')
                if url.path == '/api/status':
                    return self._enviar(200, status())
                if url.path == '/api/exemplos':
                    return self._enviar(200, listar_exemplos())
                if url.path == '/img':
                    caminho = seguro(os.path.join(EXEMPLOS, os.path.basename(q.get('n', ''))))
                    if not caminho.lower().endswith(EXT) or not os.path.isfile(caminho):
                        return self._enviar(404, {'erro': 'não encontrado'})
                    with open(caminho, 'rb') as f:
                        return self._enviar(200, f.read(), 'image/jpeg', cache=True)
            else:
                if url.path == '/api/detectar':
                    return self._enviar(200, detectar(self._corpo(), float(q.get('limiar', 0.5)),
                                                      q.get('exigir', 'nada'), q.get('modo', 'imagem'),
                                                      q.get('etapas', '0') == '1'))
                if url.path == '/api/recomecar':
                    return self._enviar(200, recomecar())
                if url.path == '/api/fotos':
                    enviar_foto(q.get('nome'), self._corpo())
                    return self._enviar(200, {'ok': True})
                if url.path == '/api/aprender':
                    return self._enviar(200, aprender())
                if url.path == '/api/cancelar':
                    cancelar()
                    return self._enviar(200, {'ok': True})
                if url.path == '/api/remover':
                    return self._enviar(200, remover_exemplo(json.loads(self._corpo() or b'{}').get('nome')))
                if url.path == '/api/confirmar':
                    return self._enviar(200, confirmar_exemplo(json.loads(self._corpo() or b'{}').get('nome')))
            self._enviar(404, {'erro': 'não encontrado'})
        except Erro as e:
            self._enviar(400, {'erro': str(e)})
        except Exception as e:  # mostra o erro na interface em vez de derrubar o servidor
            self._enviar(500, {'erro': f'{type(e).__name__}: {e}'})

    def do_GET(self):
        self._rotear('GET')

    def do_POST(self):
        self._rotear('POST')


def main():
    migrar_legado()
    servidor = Servidor(('127.0.0.1', PORTA), Handler)
    url = f'http://127.0.0.1:{PORTA}'
    print(f'Detector de Farda rodando em {url}  (feche esta janela ou Ctrl+C para parar)')
    threading.Thread(target=aquecer, daemon=True).start()
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        cancelar()


if __name__ == '__main__':
    main()
