from pathlib import Path
import sys, os, json, hashlib, pickle
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.deps'))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.mplconfig'))
SOURCES = ROOT / 'sources'
RESULTS = ROOT / 'results'

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1048576), b''): h.update(b)
    return h.hexdigest()

ALLOWED = {'pandas.core.frame.DataFrame', 'pandas.core.internals.managers.BlockManager',
 'pandas._libs.internals._unpickle_block', 'numpy.core.multiarray._reconstruct',
 'numpy.ndarray', 'numpy.dtype', 'builtins.slice', 'pandas.core.indexes.base._new_Index',
 'pandas.core.indexes.base.Index', 'pandas.core.indexes.range.RangeIndex',
 'numpy.core.multiarray.scalar', 'pandas.core.series.Series',
 'pandas.core.internals.managers.SingleBlockManager'}

class RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module + '.' + name not in ALLOWED:
            raise ValueError('Unapproved pickle global: ' + module + '.' + name)
        return super().find_class(module, name)

def author_data():
    with (SOURCES/'mahajan/data_manuscript/data_to_reproduce_manuscript_figures.pickle').open('rb') as f:
        return RestrictedUnpickler(f).load()

def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
