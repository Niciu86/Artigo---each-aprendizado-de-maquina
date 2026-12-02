#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Seis encoders SBERT + MESMO classificador TensorFlow/Keras (multirrótulo IPC).

Entrada: lens_limpo_2020_2026(2).csv (Lens, títulos e resumos).
Saídas: métricas por modelo e classe, recuperação semântica, previsões,
        gráficos, pesos Keras, configurações e arquivos de índices.

O encoder usa sentence-transformers (back-end PyTorch, inclusive PatentSBERTa).
O treinamento supervisionado do classificador é FEITO EM TENSORFLOW.
Os encoders são congelados; não há fine-tuning nem tradução automática.

Exemplos:
 python comparar_6_sbert_tensorflow.py --csv 'lens_limpo_2020_2026(2).csv' --validar-dados
 python comparar_6_sbert_tensorflow.py --csv 'lens_limpo_2020_2026(2).csv' --out resultados_6_sbert
 python comparar_6_sbert_tensorflow.py --csv 'lens_limpo_2020_2026(2).csv' --device cuda --batch-size 16
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import time
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, f1_score, hamming_loss,
    multilabel_confusion_matrix, precision_score, recall_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import MultiLabelBinarizer

SEED = 42
SECOES = tuple('ABCDEFGH')
DESCRICOES = {
    'A': 'Necessidades humanas', 'B': 'Operações e transporte',
    'C': 'Química e metalurgia', 'D': 'Têxteis e papel',
    'E': 'Construções fixas', 'F': 'Engenharia mecânica',
    'G': 'Física', 'H': 'Eletricidade',
}
# Conforme a coluna original: classificacoes_ipcr. Uma patente pode ter várias IPCs.
PADRAO_IPC = re.compile(r'\b([A-H]\d{2}[A-Z])', re.IGNORECASE)
MODELOS = {
    '01_MiniLM_multilingue': 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',
    '02_DistilUSE_multilingue': 'sentence-transformers/distiluse-base-multilingual-cased-v2',
    '03_MPNet_multilingue': 'sentence-transformers/paraphrase-multilingual-mpnet-base-v2',
    '04_MiniLM_ingles': 'sentence-transformers/all-MiniLM-L6-v2',
    '05_MPNet_ingles': 'sentence-transformers/all-mpnet-base-v2',
    '06_PatentSBERTa': 'AI-Growth-Lab/PatentSBERTa',
}


def normalizar_texto(x: object) -> str:
    if x is None or pd.isna(x):
        return ''
    return re.sub(r'\s+', ' ', str(x)).strip()


def extrair_subclasses(x: object) -> list[str]:
    return sorted(set(PADRAO_IPC.findall(normalizar_texto(x).upper())))


def carregar_csv(caminho: Path, limite: int = 0) -> pd.DataFrame:
    df = pd.read_csv(caminho, encoding='utf-8-sig', low_memory=False)
    exigidas = {'titulo', 'resumo', 'classificacoes_ipcr'}
    if exigidas - set(df.columns):
        raise ValueError('Faltam colunas: ' + repr(sorted(exigidas - set(df.columns))))
    df['indice_original_csv'] = df.index.to_numpy()
    df['titulo'] = df['titulo'].map(normalizar_texto)
    df['resumo'] = df['resumo'].map(normalizar_texto)
    df['subclasses_ipc'] = df['classificacoes_ipcr'].map(extrair_subclasses)
    df['secoes_ipc'] = df['subclasses_ipc'].map(lambda a: sorted({c[0] for c in a}))
    valida = df['secoes_ipc'].map(bool) & (
        (df['titulo'].str.len() + df['resumo'].str.len()) > 0
    )
    df = df.loc[valida].copy()
    if limite > 0 and limite < len(df):
        # Limite somente para depuração (mantém os 6 encoders).
        df = df.sample(n=limite, random_state=SEED).sort_index()
    df.reset_index(drop=True, inplace=True)
    df['texto_entrada'] = ('Título: ' + df['titulo'] + '. Resumo: ' + df['resumo']).str.strip()
    return df


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.size = [1] * n

    def root(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def join(self, a: int, b: int) -> None:
        a, b = self.root(a), self.root(b)
        if a == b:
            return
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]


def construir_grupos(df: pd.DataFrame) -> np.ndarray:
    """Mesmo título, mesmo pedido ou família simples nunca atravessam conjuntos.

    IDs/famílias só são usados para agrupar; não são atributos do classificador.
    """
    uf = UnionFind(len(df))
    por_titulo, por_pedido, por_membro = {}, {}, {}
    for i, row in enumerate(df.itertuples(index=False)):
        d = row._asdict()
        title = re.sub(r'\s+', ' ', d['titulo'].casefold()).strip()
        if title:
            if title in por_titulo:
                uf.join(i, por_titulo[title])
            else:
                por_titulo[title] = i
        pedido = normalizar_texto(d.get('numero_aplicativo'))
        jurisdicao = normalizar_texto(d.get('jurisdicao'))
        if pedido:
            key = (jurisdicao, pedido)
            if key in por_pedido:
                uf.join(i, por_pedido[key])
            else:
                por_pedido[key] = i
        lens = normalizar_texto(d.get('id_lens'))
        raw_members = normalizar_texto(d.get('membros_familia_simples'))
        members = {p.strip() for p in raw_members.split(';;') if p.strip()}
        if lens:
            members.add(lens)
        for member in members:
            if member in por_membro:
                uf.join(i, por_membro[member])
            else:
                por_membro[member] = i
    return np.array([uf.root(i) for i in range(len(df))], dtype=np.int64)


def dividir_grupos(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    groups = construir_grupos(df)
    ix = np.arange(len(df))
    s1 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    development, test = next(s1.split(ix, groups=groups))
    s2 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED + 1)
    t, v = next(s2.split(development, groups=groups[development]))
    train, valid = development[t], development[v]
    sets = [set(groups[x]) for x in (train, valid, test)]
    assert not(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]), 'vazamento de grupos'
    return train, valid, test, groups


def matriz_rotulos(df: pd.DataFrame) -> np.ndarray:
    return np.asarray([[int(c in ls) for c in SECOES] for ls in df['secoes_ipc']], dtype=np.uint8)


def preparar_dataset(csv: Path, out: Path, limite: int = 0):
    out.mkdir(exist_ok=True, parents=True)
    df = carregar_csv(csv, limite)
    y = matriz_rotulos(df)
    train, valid, test, groups = dividir_grupos(df)
    for name, ids in [('treino', train), ('validacao', valid), ('teste', test)]:
        pos = y[ids].sum(axis=0)
        if (pos == 0).any() or (pos == len(ids)).any():
            raise RuntimeError(f'Classes sem exemplos positivos/negativos em {name}. Ajuste semente ou amostra.')
        df.iloc[ids][['indice_original_csv']].assign(particao=name).to_csv(
            out / f'indices_{name}.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame([{
        'secao': c, 'descricao': DESCRICOES[c],
        'todos': int(y[:, j].sum()),
        'treino': int(y[train, j].sum()),
        'validacao': int(y[valid, j].sum()),
        'teste': int(y[test, j].sum()),
    } for j, c in enumerate(SECOES)]).to_csv(
        out / 'distribuicao_ipc.csv', index=False, encoding='utf-8-sig')
    meta = {
        'arquivo': str(csv), 'total_csv_original': int(pd.read_csv(csv, usecols=['titulo']).shape[0]),
        'registros_validos': len(df),
        'treino': len(train), 'validacao': len(valid), 'teste': len(test),
        'multirrotulo': int((y.sum(axis=1) > 1).sum()),
        'subclasses_ipc_distintas': len(set().union(*df['subclasses_ipc'])),
        'quantidade_grupos': len(np.unique(groups)),
        'secoes': list(SECOES), 'seed': SEED, 'modelos': MODELOS,
        'features': ['titulo', 'resumo'],
        'politica_split': 'GroupShuffleSplit por titulo normalizado, pedido e familia simples',
        'info': 'resultados dos modelos só existem após execução real dos checkpoints',
    }
    (out / 'estatisticas_dataset.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print('DADOS:', json.dumps({k: meta[k] for k in [
        'total_csv_original', 'registros_validos', 'treino', 'validacao', 'teste',
        'multirrotulo', 'subclasses_ipc_distintas', 'quantidade_grupos']}, ensure_ascii=False), flush=True)
    return df, y, train, valid, test, meta


def fingerprint_textos(textos: list[str]) -> str:
    h = hashlib.sha256()
    for texto in textos:
        h.update(texto.encode('utf-8', errors='replace'))
        h.update(b'\x00')
    return h.hexdigest()[:18]


def embeddings_sbert(model_id: str, nome: str, textos: list[str], out: Path,
                     fingerprint: str, tokens: int, batch: int,
                     device: str | None, recomputar: bool) -> tuple[np.ndarray, float]:
    cache_dir = out / 'cache_embeddings'
    cache_dir.mkdir(exist_ok=True, parents=True)
    cache = cache_dir / f'{nome}_{fingerprint}_tokens{tokens}.npy'
    if cache.exists() and not recomputar:
        e = np.load(cache, allow_pickle=False)
        if e.ndim == 2 and e.shape[0] == len(textos) and np.isfinite(e).all():
            print(f'[CACHE] {nome}: {e.shape}', flush=True)
            return e.astype(np.float32, copy=False), 0.0
        raise ValueError(f'Cache inválido: {cache}; utilize --recomputar')

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as ex:
        raise RuntimeError('Instale as dependências: pip install -r requirements.txt') from ex
    print(f'Carregando {model_id} ...', flush=True)
    encoder = SentenceTransformer(model_id, device=device) if device else SentenceTransformer(model_id)
    encoder.max_seq_length = min(int(encoder.max_seq_length or tokens), tokens)
    t0 = time.perf_counter()
    e = encoder.encode(
        textos, batch_size=batch, show_progress_bar=True,
        normalize_embeddings=True, convert_to_numpy=True,
    )
    seconds = time.perf_counter() - t0
    e = np.asarray(e, dtype=np.float32)
    if e.ndim != 2 or e.shape[0] != len(textos) or not np.isfinite(e).all():
        raise ValueError(f'Embeddings inválidos em {nome}')
    np.save(cache, e)
    del encoder
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    print(f'Embeddings {nome}: {e.shape}, {seconds:.1f} s', flush=True)
    return e, seconds


def treinar_tensorflow(xtr: np.ndarray, ytr: np.ndarray, xval: np.ndarray,
                       yval: np.ndarray, diretorio: Path, epochs: int,
                       batch: int, patience: int) -> tuple[object, pd.DataFrame, float]:
    """A mesma arquitetura, hiperparâmetros e orçamento de épocas nos 6 SBERT."""
    try:
        import tensorflow as tf
    except ImportError as ex:
        raise RuntimeError('TensorFlow ausente. Instale: pip install -r requirements.txt') from ex
    tf.keras.utils.set_random_seed(SEED)
    input_ = tf.keras.Input(shape=(xtr.shape[1],), dtype=tf.float32, name='embedding_sbert')
    a = tf.keras.layers.Dense(128, activation='relu', name='camada_128')(input_)
    a = tf.keras.layers.Dropout(0.25)(a)
    a = tf.keras.layers.Dense(64, activation='relu', name='camada_64')(a)
    a = tf.keras.layers.Dropout(0.15)(a)
    out = tf.keras.layers.Dense(8, activation='sigmoid', name='probabilidades_ipc')(a)
    model = tf.keras.Model(input_, out, name='classificador_multirrotulo_ipc')
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[tf.keras.metrics.AUC(curve='PR', multi_label=True, name='pr_auc_macro')],
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=patience,
                                         min_delta=1e-4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                                            patience=max(2, patience // 2), min_lr=1e-5),
    ]
    t0 = time.perf_counter()
    hist = model.fit(xtr, ytr.astype('float32'),
                     validation_data=(xval, yval.astype('float32')),
                     epochs=epochs, batch_size=batch, verbose=2, callbacks=callbacks,
                     shuffle=True)
    elapsed = time.perf_counter() - t0
    diretorio.mkdir(exist_ok=True, parents=True)
    model.save(diretorio / 'classificador_tf.keras')
    h = pd.DataFrame(hist.history)
    h.insert(0, 'epoca', np.arange(1, len(h) + 1))
    h.to_csv(diretorio / 'historico_treinamento.csv', index=False)
    return model, h, elapsed


def determinar_limiar(yval: np.ndarray, pval: np.ndarray) -> tuple[float, float]:
    """Um limiar global por encoder; selecionado SÓ na validação."""
    limiares = np.round(np.linspace(0.10, 0.90, 81), 3)
    scores = [f1_score(yval, pval >= t, average='micro', zero_division=0) for t in limiares]
    melhor = max(scores)
    empates = [i for i, v in enumerate(scores) if abs(v - melhor) < 1e-12]
    idx = min(empates, key=lambda i: abs(limiares[i] - .5))
    return float(limiares[idx]), float(melhor)


def avaliar_multirrotulo(y: np.ndarray, prob: np.ndarray, threshold: float):
    yhat = (prob >= threshold).astype(np.uint8)
    met = {
        'precision_micro': float(precision_score(y, yhat, average='micro', zero_division=0)),
        'recall_micro': float(recall_score(y, yhat, average='micro', zero_division=0)),
        'f1_micro': float(f1_score(y, yhat, average='micro', zero_division=0)),
        'f1_macro': float(f1_score(y, yhat, average='macro', zero_division=0)),
        'f1_weighted': float(f1_score(y, yhat, average='weighted', zero_division=0)),
        'exact_match_accuracy': float(accuracy_score(y, yhat)),
        'hamming_loss': float(hamming_loss(y, yhat)),
        'average_precision_micro': float(average_precision_score(y, prob, average='micro')),
        'average_precision_macro': float(average_precision_score(y, prob, average='macro')),
        'sem_rotulos_previstos_pct': float(100 * (yhat.sum(axis=1) == 0).mean()),
    }
    mc = multilabel_confusion_matrix(y, yhat)
    por_secao = []
    for j, sec in enumerate(SECOES):
        tn, fp, fn, tp = mc[j].ravel()
        por_secao.append({
            'secao': sec, 'descricao': DESCRICOES[sec], 'suporte': int(y[:, j].sum()),
            'precision': float(precision_score(y[:, j], yhat[:, j], zero_division=0)),
            'recall': float(recall_score(y[:, j], yhat[:, j], zero_division=0)),
            'f1': float(f1_score(y[:, j], yhat[:, j], zero_division=0)),
            'average_precision': float(average_precision_score(y[:, j], prob[:, j])),
            'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
        })
    return met, por_secao, yhat


def avaliar_recuperacao(emb: np.ndarray, df: pd.DataFrame,
                        train: np.ndarray, test: np.ndarray, queries: np.ndarray,
                        batch: int = 48):
    """Consulta no TESTE; galeria no TREINO. Recuperação não aprende IPC.

    Relevância fraca: compartilhar ao menos uma subclasse IPC de 4 caracteres.
    Sem relevância humana, essas métricas são proxies (não verdade semântica).
    """
    tags_tr = df.iloc[train]['subclasses_ipc'].tolist()
    tags_q = df.iloc[queries]['subclasses_ipc'].tolist()
    multilb = MultiLabelBinarizer(sparse_output=True)
    multilb.fit(tags_tr + tags_q)
    ytr = multilb.transform(tags_tr).tocsr().astype(np.int16)
    yq = multilb.transform(tags_q).tocsr().astype(np.int16)
    gallery = emb[train]
    questions = emb[queries]
    k = min(10, len(train))
    if k < 10:
        raise ValueError('A galeria deve possuir ao menos 10 patentes.')
    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=float))
    rows = []
    for i in range(0, len(queries), batch):
        j = min(i + batch, len(queries))
        similarities = questions[i:j] @ gallery.T  # embeddings normalizados (cosseno)
        selected = np.argpartition(-similarities, kth=k - 1, axis=1)[:, :k]
        vals = np.take_along_axis(similarities, selected, axis=1)
        selected = np.take_along_axis(selected, np.argsort(-vals, axis=1), axis=1)
        relevant_sparse = (yq[i:j] @ ytr.T).tocsr()
        for a, top in enumerate(selected):
            nnz = int(relevant_sparse.indptr[a + 1] - relevant_sparse.indptr[a])
            if nnz == 0:
                continue
            target = set(tags_q[i + a])
            match = np.array([bool(target.intersection(tags_tr[idx])) for idx in top], dtype=float)
            found = np.flatnonzero(match)
            dcg = np.dot(match, discounts)
            idcg = np.sum(discounts[:min(k, nnz)])
            rows.append({
                'precision_at_5': float(match[:5].mean()),
                'hit_rate_at_5': float(match[:5].max()),
                'mrr_at_10': float(1 / (found[0] + 1)) if found.size else 0.0,
                'ndcg_at_10': float(dcg / idcg),
                'precision_random_esperada': nnz / len(train),
            })
    if not rows:
        raise RuntimeError('Nenhuma consulta possui um item relevante na galeria de treino.')
    results = pd.DataFrame(rows)
    return {
        **{col: float(results[col].mean()) for col in results.columns},
        'consultas_avaliaveis': len(results), 'consultas_sorteadas': len(queries),
        'cobertura_consultas_pct': 100 * len(results) / len(queries),
        'itens_galeria_treino': len(train),
    }


def grafico_resultados(tab: pd.DataFrame, out: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for metric, title, filename in [
        ('f1_micro', 'Comparação de classificação: F1-micro', 'comparacao_f1_micro.png'),
        ('f1_macro', 'Comparação de classificação: F1-macro', 'comparacao_f1_macro.png'),
        ('average_precision_macro', 'Classificação: Average Precision macro', 'comparacao_ap_macro.png'),
        ('ndcg_at_10', 'Recuperação de patentes: nDCG@10', 'comparacao_ndcg_at_10.png'),
        ('precision_at_5', 'Recuperação de patentes: Precision@5', 'comparacao_precision_at_5.png'),
    ]:
        fig, ax = plt.subplots(figsize=(12, 5.4))
        x = np.arange(len(tab))
        v = tab[metric].to_numpy(dtype=float)
        ax.bar(x, v)
        ax.set_xticks(x, tab['modelo'].str.replace(r'^\d+_', '', regex=True), rotation=18, ha='right')
        ax.set_ylim(0, 1.03)
        ax.set_ylabel(metric)
        ax.set_title(title)
        ax.grid(axis='y', alpha=0.25)
        for xi, yi in zip(x, v):
            ax.text(xi, yi + 0.013, f'{yi:.3f}', ha='center', fontsize=9)
        fig.tight_layout()
        fig.savefig(out / filename, dpi=150)
        plt.close(fig)


def parser_args():
    parser = argparse.ArgumentParser(description='6 SBERT (PatentSBERTa incluído) + TensorFlow/Keras')
    parser.add_argument('--csv', type=Path, default=Path('lens_limpo_2020_2026(2).csv'))
    parser.add_argument('--out', type=Path, default=Path('resultados_6_sbert_tensorflow'))
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=32, help='Lote para embeddings (PyTorch)')
    parser.add_argument('--batch-tf', type=int, default=128, help='Lote do classificador TensorFlow')
    parser.add_argument('--patience', type=int, default=6)
    parser.add_argument('--max-tokens', type=int, default=256)
    parser.add_argument('--consultas', type=int, default=750, help='Consultas de recuperação; 0 = todo teste')
    parser.add_argument('--device', default=None, choices=['cpu', 'cuda', 'mps'], help='Dispositivo dos encoders')
    parser.add_argument('--max-registros', type=int, default=0, help='Somente depuração, zero = todos')
    parser.add_argument('--validar-dados', action='store_true', help='Sem baixar checkpoints')
    parser.add_argument('--recomputar', action='store_true', help='Ignora o cache dos embeddings')
    return parser.parse_args()


def main():
    args = parser_args()
    if not args.csv.is_file():
        raise FileNotFoundError(f'Não foi encontrado o dataset: {args.csv}')
    if min(args.epochs, args.batch_size, args.batch_tf, args.patience) < 1 or args.max_tokens < 8:
        raise ValueError('Épocas/lotes/paciência >= 1; max-tokens >= 8.')
    if args.consultas < 0:
        raise ValueError('--consultas deve ser >= 0')
    np.random.seed(SEED)
    df, y, tr, va, te, meta = preparar_dataset(args.csv, args.out, args.max_registros)
    if args.validar_dados:
        print('VALIDAÇÃO OK. Nenhum encoder SBERT foi carregado e nenhuma métrica foi inventada.')
        return
    try:
        import tensorflow as tf
    except ImportError as e:
        raise RuntimeError('TensorFlow é obrigatório para executar o treinamento; ver requirements.txt') from e
    for device in tf.config.list_physical_devices('GPU'):
        try:
            tf.config.experimental.set_memory_growth(device, True)
        except (RuntimeError, ValueError):
            pass
    tf.keras.utils.set_random_seed(SEED)
    rng = np.random.default_rng(SEED + 18)
    num = len(te) if args.consultas == 0 else min(args.consultas, len(te))
    qids = np.sort(rng.choice(te, size=num, replace=False))
    # As mesmas consultas são reutilizadas na comparação dos SEIS encoders.
    df.iloc[qids][['indice_original_csv']].to_csv(args.out / 'consultas_recuperacao.csv', index=False)
    texts = df['texto_entrada'].tolist()
    fingerprint = fingerprint_textos(texts)
    metricas, secao_rows = [], []
    for nome, model_id in MODELOS.items():
        print(f'\n========== {nome} ({model_id}) ==========', flush=True)
        emb, tempo_emb = embeddings_sbert(model_id, nome, texts, args.out,
                                         fingerprint, args.max_tokens,
                                         args.batch_size, args.device, args.recomputar)
        model_dir = args.out / nome
        model_dir.mkdir(exist_ok=True, parents=True)
        semantica = avaliar_recuperacao(emb, df, tr, te, qids)
        modelo, hist, treino_seg = treinar_tensorflow(emb[tr], y[tr], emb[va], y[va],
                                                     model_dir, args.epochs, args.batch_tf, args.patience)
        prob_val = np.asarray(modelo.predict(emb[va], verbose=0), dtype=np.float32)
        threshold, f1_val = determinar_limiar(y[va], prob_val)
        prob_test = np.asarray(modelo.predict(emb[te], verbose=0), dtype=np.float32)
        perf, por_secao, ypred = avaliar_multirrotulo(y[te], prob_test, threshold)
        row = {
            'modelo': nome, 'checkpoint': model_id, 'dim_embedding': int(emb.shape[1]),
            'amostras_teste': len(te), 'epochs_executadas': len(hist),
            'limiar_validacao': threshold, 'f1_micro_validacao': f1_val,
            'segundos_embeddings': round(tempo_emb, 2),
            'segundos_treinamento_tf': round(treino_seg, 2),
            **perf, **semantica,
        }
        metricas.append(row)
        secao_rows.extend([{'modelo': nome, **r} for r in por_secao])
        pd.DataFrame(metricas).to_csv(args.out / 'metricas_comparativas.csv', index=False, encoding='utf-8-sig')
        pd.DataFrame(secao_rows).to_csv(args.out / 'metricas_por_secao.csv', index=False, encoding='utf-8-sig')
        previsoes = pd.DataFrame({
            'indice_original_csv': df.iloc[te]['indice_original_csv'].to_numpy(),
            'titulo': df.iloc[te]['titulo'].to_numpy(),
            'rotulos_verdadeiros': [';'.join(v) for v in df.iloc[te]['secoes_ipc']],
            'rotulos_previstos': [';'.join(SECOES[j] for j in np.flatnonzero(z)) for z in ypred],
        })
        for k, name in enumerate(SECOES):
            previsoes[f'prob_{name}'] = prob_test[:, k]
        previsoes.to_csv(model_dir / 'previsoes_teste.csv', index=False, encoding='utf-8-sig')
        (model_dir / 'configuracao.json').write_text(json.dumps({
            'modelo': nome, 'checkpoint': model_id, 'dim_embedding': int(emb.shape[1]),
            'classes': SECOES, 'limiar': threshold, 'max_tokens': args.max_tokens,
            'texto': 'Título: {titulo}. Resumo: {resumo}', 'l2_normalizado': True,
            'backend_classificador': 'tensorflow', 'tipo': 'classificacao_multirrotulo',
            'encoder_congelado': True,
        }, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'FINAL {nome}: F1_micro={perf["f1_micro"]:.4f} '
              f'F1_macro={perf["f1_macro"]:.4f} nDCG@10={semantica["ndcg_at_10"]:.4f}', flush=True)
        del emb, modelo, hist, prob_val, prob_test, ypred
        tf.keras.backend.clear_session()
        gc.collect()

    results = pd.DataFrame(metricas)
    grafico_resultados(results, args.out)
    print('\nRESULTADOS COMPARATIVOS (TESTE):')
    print(results[['modelo', 'f1_micro', 'f1_macro', 'average_precision_macro',
                   'hamming_loss', 'precision_at_5', 'ndcg_at_10']].to_string(index=False))
    print(f'\nArquivos em: {args.out.resolve()}')


if __name__ == '__main__':
    main()
