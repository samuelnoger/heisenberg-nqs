from dataclasses import dataclass
from typing import Optional


@dataclass
class XXZConfig:
    n_sites: int = 10
    J: float = 1.0
    delta: float = 1.0
    pbc: bool = True
    sz_sector: Optional[int] = None
    n_eigenvalues: int = 4
    marshall_sign: bool = False 