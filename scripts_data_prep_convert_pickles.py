import sys
import numpy.core
sys.modules['numpy._core'] = numpy.core
for sub in ['multiarray', 'umath', 'numeric', '_multiarray_umath', '_dtype_ctypes']:
    try:
        mod = __import__(f'numpy.core.{sub}', fromlist=[sub])
        sys.modules[f'numpy._core.{sub}'] = mod
    except ImportError:
        pass

import pandas as pd

P = '/media/HlabShare/Schneider_McGregor_enriched_prey_capture_paper'
JOBS = [
    (f'{P}/Figure2/polygon.pkl', 'polygon.parquet'),
    (f'{P}/Figure1/UMAP_testing/enriched_mice_roach_yolo_obj_lagged_orientation.pkl',
     'enriched_features.parquet'),
]

for src, dst in JOBS:
    print(f'reading {src}', flush=True)
    df = pd.read_pickle(src)
    print(f'  shape {df.shape}, MultiIndex columns: {isinstance(df.columns, pd.MultiIndex)}',
          flush=True)

    wrote = None
    for comp in ['zstd', 'snappy']:
        try:
            df.to_parquet(dst, compression=comp)
            wrote = comp
            break
        except ValueError as e:
            if 'string column names' in str(e):
                print('  MultiIndex columns not writable directly, flattening to strings',
                      flush=True)
                df.columns = [str(tuple(c)) if isinstance(c, tuple) else str(c)
                              for c in df.columns]
                df.to_parquet(dst, compression=comp)
                wrote = comp + ' (columns flattened)'
                break
            raise
        except Exception as e:
            print(f'  {comp} failed: {e}', flush=True)

    print(f'  wrote {dst} [{wrote}]\n', flush=True)
