import json, hashlib
from pathlib import Path

def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def sha(path, algorithm='sha256'):
    digest = hashlib.new(algorithm)
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_checkpoint(training_directory, stage, checkpoint):
    """Reject missing, reordered or changed stage graphs before deserialization."""
    costs=read(Path(training_directory)/'cost.json')
    if stage<0 or stage>=len(costs) or costs[stage]['stage']!=stage or sha(checkpoint)!=costs[stage]['checkpoint_sha256']:
        raise ValueError('retained checkpoint differs from training-time binding')
