"""Translate a batch of English video queries without contacting a network service."""

import json
import re
import sys
from pathlib import Path

import ctranslate2
import sentencepiece


def main(model):
    queries = json.load(sys.stdin)
    source = sentencepiece.SentencePieceProcessor(model_file=str(model / 'source.spm'))
    target = sentencepiece.SentencePieceProcessor(model_file=str(model / 'target.spm'))
    vocab = json.loads((model / 'vocab.json').read_text(encoding='utf-8'))
    translator = ctranslate2.Translator(str(model), device='cpu', compute_type='int8', intra_threads=2)
    answers = []
    for query in queries:
        sentences = re.split(r'\n+|(?<!\bMr\.)(?<!\bMs\.)(?<!\bDr\.)(?<=[.!?])\s+(?=[A-Z])', query.strip())
        tokens = [['>>cmn_Hans<<', *(piece if piece in vocab else '<unk>'
                   for piece in source.encode(sentence, out_type=str)), '</s>'] for sentence in sentences]
        results = translator.translate_batch(tokens, beam_size=4, max_input_length=512, max_decoding_length=320)
        answers.append(''.join(target.decode([token for token in result.hypotheses[0]
                                               if token not in ('</s>', '<pad>', '<unk>')]) for result in results))
    json.dump(answers, sys.stdout, ensure_ascii=False)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
