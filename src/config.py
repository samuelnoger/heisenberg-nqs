from dataclasses import dataclass
from typing import Optional


@dataclass
class J1J2Config:
    lx: int = 4
    ly: int = 4
    J1: float = 1.0
    J2: float = 0.0
    delta: float = 1.0
    pbc: bool = True
    sz_sector: Optional[int] = None
    n_eigenvalues: int = 4
    marshall_sign: bool = False  # True: checkerboard rotation flipping +2*J1 -> -2*J1 (J2 stays +2*J2)

    @property
    def n_sites(self) -> int:
        return self.lx * self.ly