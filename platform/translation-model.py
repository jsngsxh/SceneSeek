"""Download the pinned, quantized Helsinki-NLP English to Chinese model."""

from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from sys import argv
from urllib.request import urlopen

BASE = 'https://huggingface.co/Zoowr/opus-mt-en-zh-ct2-int8/resolve/ab1bacf09e2b2666025328d0dbf109503df2cf95/'
FILES = {
    'config.json': '72901fbd8abd89fb5cf4a388f26fc681f5c4c58a1e1a88b30b879f107270e7ee',
    'model.bin': '327584c20bb83c7e89d595bcfa30b6ef3771c10816f707e892c4bbb1f808a8fb',
    'shared_vocabulary.json': '4821251fdc0a6c9e889837b42427a90cb3240f71aef89681a5a6de525182a634',
    'source.spm': '5775ddc9e3ff2fae91554da56468ad35ff56edaba870fea74447bc7234bfdaa8',
    'target.spm': '81dc94efa84e4025ef38d25d5d07429fe41e3eb29d44003f1db6fe98487b0052',
    'vocab.json': 'f1832ca38f7aa158b9a944ff583e4901e6b37d9d4ad9241f03838e636e9cfb03',
    'LICENSE': 'cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30',
}


def sha256(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def main(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        target = directory / name
        if target.is_file() and sha256(target) == digest:
            continue
        partial = directory / (name + '.partial')
        try:
            with urlopen(BASE + name + '?download=true', timeout=45) as source, partial.open('wb') as output:
                copyfileobj(source, output)
            if sha256(partial) != digest:
                raise RuntimeError('Model checksum differs for ' + name)
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)


if __name__ == '__main__':
    main(Path(argv[1]))
