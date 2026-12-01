"""Read-only schema inspection of real torch/npz observation artifacts."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import torch
p=argparse.ArgumentParser();p.add_argument('path');a=p.parse_args();path=Path(a.path)
if not path.is_file():raise FileNotFoundError(path)
def desc(v,depth=0):
    if isinstance(v,(np.ndarray,torch.Tensor)):
        return {'shape':list(v.shape),'dtype':str(v.dtype)}
    if isinstance(v,dict) and depth<3:return {str(k):desc(x,depth+1) for k,x in v.items()}
    if isinstance(v,(list,tuple)) and depth<2:return {'length':len(v),'sample':desc(v[0],depth+1) if len(v) else None}
    return {'type':type(v).__name__}
if path.suffix=='.npz':
    with np.load(path,allow_pickle=False) as z:out={k:desc(z[k]) for k in z.files}
elif path.suffix in ('.pt','.pth'):
    # PyTorch weights_only restricts untrusted pickle loading.
    import numpy as np
    
    # Allow NumPy array serialization while retaining restricted loading.
    safe_types = [
        np.core.multiarray._reconstruct,
        np.ndarray,
        np.dtype,
        type(np.dtype("float32")),
        type(np.dtype("float64")),
        type(np.dtype("int64")),
        type(np.dtype("uint8")),
    type(np.dtype("str")),
    ]
    
    with torch.serialization.safe_globals(safe_types):
        obj = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        );out=desc(obj)
else:raise ValueError('Only .npz/.pt/.pth supported')
print(json.dumps({'file':str(path),'schema':out},indent=2))
