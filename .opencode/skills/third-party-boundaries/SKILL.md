---
name: Third-party boundaries
description: Rules for the non-authored Fortran/CUDA sources and compiled extensions in Codes/Bridge. What may be documented, cited and versioned, and what must stay out of the repository
---

# Third-party boundaries

## What is third-party

- `Codes/Bridge/Accretion.f90`
- `Codes/Bridge/Kick_new_improved.f90`
- `Codes/Bridge/kick_gpu.cu`
- Everything compiled from them: `Accretion_f*.so`, `kick_f*.so`,
  `kick_gpu.so`, object and module files.

These are not authored by the thesis student and permission has not been
granted. They are excluded from the repository by `Codes/Bridge/.gitignore`.

## What may be documented

- The Python interface that calls them: `Bridge.kick_gpu`, `Bridge.pot_en_gpu`,
  `Bridge.get_kick_gpu`, `Bridge.get_pot_en_gpu`, and the `Accretion` wrapper.
  Document signatures, array shapes, units and return values as they appear in
  the Python code.
- Their role in the coupling: a GPU implementation of the gravity kick and
  potential energy evaluation.
- Their status as an external dependency, in `docs/references.md`.

## What must not be done

- Do not add the sources to git, not even in a branch.
- Do not quote, transcribe or summarise their algorithms in documentation.
- Do not read them in order to describe their internals; treat them as a black
  box behind the Python interface.
- Do not attribute their authorship to the thesis author.

## Wording for module docstrings

    """GPU gravity kernel exposed to Python through ctypes.

    The compiled kernel and its Fortran/CUDA source are third-party code, not
    part of this repository, and are used with permission pending. This module
    documents only the Python interface.
    """

## If permission is granted later

1. Remove the two lines from `Codes/Bridge/.gitignore`.
2. Update the third-party section in `AGENTS.md`.
3. Add the licence and citation to `docs/references.md`.
4. Commit the sources separately, with an explicit message.
