"""mintmatter (prototype) — publication-grade materials & chemistry figures built on mintfig.

Zero extra dependencies beyond mintfig (numpy, matplotlib, pillow).
Every panel is style-agnostic and transforms cleanly across Nature, Science, JACS,
Advanced Materials, RSC, PRB, and dark presentation styles via ``mm.render(..., journal=...)``.
"""

from __future__ import annotations

from .advanced import arrhenius, ashby, chem_space, operando_contour
from .audit import check_chem, check_matter
from .catalysis import reaction_profile, volcano
from .diffraction import xrd
from .electrochem import cv, nyquist
from .electronic import band_dos
from .journals import JOURNAL_ALIASES, MATTER_JOURNALS, JournalProfile, get_journal, render
from .microscopy import micrograph
from .mlip import parity
from .periodic import periodic_table
from .spectroscopy import spectrum, xps
from .structures import (
    build_aspirin_esp_2d_data,
    build_c60_fullerene,
    build_caffeine_3d,
    build_dual_atom_ni_fe_n6_data,
    build_gc_basepair_3d,
    build_layered_licoo2,
    build_mof5_cage,
    build_oseltamivir_2d_data,
    build_perovskite_supercell,
    build_rubpy3_3d,
    build_twisted_bilayer_graphene,
    crystal,
    from_ase,
    from_pymatgen,
    molecule,
    molecule3d,
    octahedron_faces,
    validate_molecule_2d,
)
from .thermo import convex_hull, isotherm, ternary

__all__ = [
    "JOURNAL_ALIASES",
    "MATTER_JOURNALS",
    "JournalProfile",
    "arrhenius",
    "ashby",
    "band_dos",
    "build_aspirin_esp_2d_data",
    "build_c60_fullerene",
    "build_caffeine_3d",
    "build_dual_atom_ni_fe_n6_data",
    "build_gc_basepair_3d",
    "build_layered_licoo2",
    "build_mof5_cage",
    "build_oseltamivir_2d_data",
    "build_perovskite_supercell",
    "build_rubpy3_3d",
    "build_twisted_bilayer_graphene",
    "check_chem",
    "check_matter",
    "chem_space",
    "convex_hull",
    "crystal",
    "cv",
    "from_ase",
    "from_pymatgen",
    "get_journal",
    "isotherm",
    "micrograph",
    "molecule",
    "molecule3d",
    "nyquist",
    "octahedron_faces",
    "operando_contour",
    "parity",
    "periodic_table",
    "reaction_profile",
    "render",
    "spectrum",
    "ternary",
    "validate_molecule_2d",
    "volcano",
    "xps",
    "xrd",
]
