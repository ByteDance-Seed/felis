# ejm_31 regression fixture

Copied from main bd6b1b0131bcf348bb2109235e93034fe0fd8148:

- `ejm_31.sdf`: `pl_bfe_dataset/Schrodinger/jacs/tyk2/ligands/ejm_31.sdf`
- `ejm_31.itp`: `pl_bfe_dataset/Schrodinger/jacs/tyk2/ligands_itps_joint-25/ejm_31.itp`

The tests supply GROMACS defaults (combination rule 2, fudgeLJ 0.5, fudgeQQ 5/6). These small committed fixtures let CI exercise the real ligand without checking out the full dataset.

The SDF property-header trailing whitespace is normalized for git diff --check; molecular data are unchanged. The ITP is byte-identical to main.
