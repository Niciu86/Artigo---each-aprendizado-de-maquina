#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Predição de categorias IPC (A-H) para um novo título/resumo.

Exemplo:
 python prever_ipc_6_sbert.py \
   --modelo-dir resultados_6_sbert_tensorflow/06_PatentSBERTa \
   --titulo 'Dispositivo de monitoramento de energia' \
   --resumo 'Sistema de sensores inteligentes para monitoramento de consumo elétrico.'
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--modelo-dir', type=Path, required=True)
    p.add_argument('--titulo', type=str, required=True)
    p.add_argument('--resumo', type=str, default='')
    p.add_argument('--device', default=None, choices=['cpu', 'cuda', 'mps'])
    args = p.parse_args()
    from sentence_transformers import SentenceTransformer
    import tensorflow as tf

    config_path = args.modelo_dir / 'configuracao.json'
    model_path = args.modelo_dir / 'classificador_tf.keras'
    if not config_path.exists() or not model_path.exists():
        raise FileNotFoundError('Arquivos de modelo/configuração não encontrados. Execute o treinamento antes.')
    cfg = json.loads(config_path.read_text(encoding='utf-8'))
    encoder = (SentenceTransformer(cfg['checkpoint'], device=args.device) if args.device
               else SentenceTransformer(cfg['checkpoint']))
    encoder.max_seq_length = min(int(encoder.max_seq_length or cfg['max_tokens']),
                                 int(cfg['max_tokens']))
    texto = f'Título: {args.titulo.strip()}. Resumo: {args.resumo.strip()}'
    x = encoder.encode([texto], normalize_embeddings=True,
                       convert_to_numpy=True).astype('float32')
    classifier = tf.keras.models.load_model(model_path, compile=False)
    pvec = np.asarray(classifier.predict(x, verbose=0), dtype=float)[0]
    classes = cfg['classes']
    limiar = float(cfg['limiar'])
    selecionadas = [classes[i] for i in range(len(classes)) if pvec[i] >= limiar]
    print(json.dumps({
        'checkpoint': cfg['checkpoint'],
        'limiar': limiar,
        'ipc_previstas': selecionadas,
        'scores': {c: round(float(score), 4) for c, score in zip(classes, pvec)},
        'aviso': ('As classes A-H são seções IPC previstas; resultados não substituem '
                  'a classificação patentária oficial.'),
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
