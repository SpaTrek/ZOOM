.. _modular_inputs:

Spatial null models and AHBA processing
========================================

ZOOM accepts a spatial expression matrix, one phenotype vector and a matrix of
surrogate phenotypes. Rows identify the same parcels, vertices or registered
voxels. The statistical model does not require a particular atlas or AHBA
processing recipe. ``ZOOM`` aligns DataFrame rows by identifier and rejects
missing values or duplicate identifiers.

The published PLS permutation-scoring definition is unchanged. Selecting a
different null model changes the null distribution, so its P values need not
equal those from spin tests. Geometric registration and a scientifically
appropriate null model remain necessary for each application.

Install optional spatial models
--------------------------------

From the repository root:

.. code-block:: bash

    python -m pip install -e '.[spatial,eigenstrapping]'

Spin tests use the existing neuromaps dependency. BrainSMASH and Moran spectral
randomization use the ``spatial`` extra. Eigenstrapping is a separate extra;
precomputed eigenmodes avoid recomputing the surface eigendecomposition. The
Eigenstrapping extra constrains NumPy, SciPy, LaPy and netneurotools to compatible
versions, including the older SciPy helper imported by netneurotools 0.2.
Install it in a dedicated environment if other software needs newer versions. The
published archived null matrices remain the appropriate inputs for exact paper
reproduction.

Parcellated, vertex-level and voxel-level inputs
------------------------------------------------

``generate_nulls`` returns **spatial locations × permutations**, matching
``ZOOM(..., SBP_perm=...)``. Arrays are positional; DataFrames additionally
allow identifiers to be checked. A labeled square distance or weight matrix
is reordered to match the phenotype on both axes.

.. code-block:: python

    import pandas as pd
    from zoom import ZOOM, generate_nulls

    expression = pd.read_csv("expression.csv", index_col=0)
    phenotype = pd.read_csv("phenotype.csv", index_col=0)
    distances = pd.read_csv("parcel_distances.csv", index_col=0)
    nulls = generate_nulls(
        phenotype, method="brainsmash", n_perm=1000, seed=123, n_jobs=-1,
        null_kwargs={"D": distances},
    )
    model = ZOOM(expression, phenotype, nulls, best_comp=14, n_jobs=-1)

The value 14 is the fixed component count of the full published FG2 model;
select an appropriate count for a different phenotype. Identifiers in all three
inputs must use the same type, for example integers throughout or strings
throughout. A voxel- or vertex-level expression matrix can replace the regional
matrix if its rows share the phenotype's registered spatial locations. ZOOM does
not infer registration or perform expression imputation.

For ``ZOOM_SC``, supply the matching gene-level differential stability through
``DS=`` or existing ``adata.uns['GENE_STATS']``. A new spatial-expression resource
must provide a defensible stability estimate; the interface does not fabricate
one from single-cell data or substitute a constant.

Model-specific geometry
------------------------

.. list-table:: Spatial-null options
   :header-rows: 1
   :widths: 20 40 40

   * - Method
     - Required ``null_kwargs``
     - Backend
   * - ``spin``
     - ``coords`` on a sphere; optional ``hemis`` with 0/1 codes
     - neuromaps Alexander-Bloch rotations
   * - ``brainsmash``
     - ``D``; additionally ``index`` for sorted dense-surface distances
     - BrainSMASH Base or Sampled
   * - ``msr``
     - Symmetric spatial weight matrix ``w``
     - BrainSpace MoranRandomization
   * - ``eigenstrapping``
     - Matching ``emodes`` and ``evals``, or a surface filename
     - SurfaceEigenstrapping
   * - ``precomputed``
     - ``surrogates`` and their ``permutation_axis``
     - Validated user-supplied maps
   * - callable
     - Additional arguments of the user-defined generator
     - User-defined spatial null

For BrainSMASH Sampled, each row of ``D`` contains distances in ascending order
and the corresponding row of ``index`` contains zero-based indices into the
phenotype. Both arrays must already use the same mask and row order as the
phenotype. ``.npy`` files are memory-mapped when supplied as paths. Optional
backend parameters, such as ``ns`` and ``knn``, can be included in ``null_kwargs``.
Use Base for parcel-level matrices rather than unnecessarily expanding them to
the surface.

For MSR, weights describe spatial proximity rather than distances: for example,
inverse positive geodesic distances with a zero diagonal. The eigendecomposition
can be costly on a dense vertex graph. Its BLAS thread limit follows ``n_jobs``;
the randomization algorithm itself is serial.

For Eigenstrapping, rows of the eigenmode matrix must match the phenotype and
columns must match the ascending positive eigenvalues. Exclude the constant
zero-eigenvalue mode. Supply modes for the intended
surface/domain; concatenating independent hemispheres does not create a valid
single-domain eigenbasis. ``num_modes``, ``resample`` and other backend settings
remain explicit. Zero phenotype values are retained as observations; missing
vertices must be excluded before calling ``generate_nulls``.

.. code-block:: python

    moran_nulls = generate_nulls(
        phenotype, "msr", n_perm=1000, seed=123,
        null_kwargs={"w": spatial_weights, "procedure": "singleton"},
    )
    eigen_nulls = generate_nulls(
        phenotype, "eigenstrapping", n_perm=1000, seed=123,
        null_kwargs={"emodes": modes, "evals": eigenvalues,
                     "num_modes": 200, "resample": True},
    )

Seeds are passed to the backend generators. The tested Eigenstrapping release
omits the random-state argument when rotating eigenmodes. ZOOM supplies the
per-surrogate state to that same upstream rotation function through a local
subclass, preserving the fitting and resampling algorithms while making serial
and parallel results agree. It does not patch the installed library. Automatic
nearest-neighbor eigen permutations are not enabled by this adapter; supply fixed
``eigen_perms`` or a custom generator for that variant. Repeated calls with the same inputs,
settings and software versions are reproducible; changing libraries or the
spatial mask may change the generated maps. Worker counts are capped by process
affinity and the scheduler allocation. Provenance is available in
``nulls.attrs['spatial_null']``; save it separately when exporting CSV files.

Surface preparation
--------------------

The original ``process_SBP`` call still uses the published spin workflow.
``null_method`` and ``null_kwargs`` now select the other adapters through the
same interface:

.. code-block:: python

    from zoom.prepare import process_SBP

    phenotype, nulls = process_SBP(
        "lh.FG2.fsLR.32k.func.gii", "lh.HCPMMP1.fsLR.32k.label.gii",
        "fsLR", "32k", "L", n_perm=1000, seed=123,
        medial_wall_dir="medial_wall", null_method="brainsmash",
        null_kwargs={"D": "D_sorted.npy", "index": "index.npy"},
    )

Geometry must follow the ascending valid-vertex order after medial-wall removal.
Full-surface eigenmodes are subset automatically; distances and spatial weights
must already describe valid vertices. Use explicit medial-wall indices with
``medial_wall=`` when a cache mask is unavailable. The fsLR 4k/8k and fsaverage
3k densities are also recognized. No spherical coordinates are required for
non-spin methods.

Imported and custom nulls
-------------------------

.. code-block:: python

    saved = pd.read_csv("external_nulls.csv", index_col=0)
    nulls = generate_nulls(
        phenotype, "precomputed", n_perm=saved.shape[0],
        null_kwargs={"surrogates": saved, "permutation_axis": 0},
    )

Here the imported rows are permutations and columns are spatial locations.
Use ``permutation_axis=1`` for the native ZOOM orientation. Orientation is never
guessed, including when the matrix is square.

A custom generator receives ``values, n_perm, seed, n_jobs`` and returns
locations × permutations. It may implement another surrogate-map method or
wrap a pre-fitted generator. SPICE and subject-level DualPerm analyses answer
different inference questions and are not advertised as single-map null
generators; returning a test statistic alone does not satisfy this interface.

AHBA processing alternatives
----------------------------

``abagen_ctx`` retains its historical defaults while exposing the preprocessing
choices used in revision. Donor exclusions are applied **before probe selection**,
so leave-one-donor-out analyses rerun the complete abagen pipeline.
For donor-specific native atlases, construct the donor-ID-to-image mapping once
for all donors and retain those keys when excluding a donor. Do not renumber
native atlas files according to the shortened donor list.

.. code-block:: python

    from zoom.prepare import abagen_ctx

    expression, ds, details = abagen_ctx(
        atlas, atlas_info, microarray_dir,
        exclude_donors=["9861"], donors_threshold=2,
        lr_mirror=None, gene_stability_threshold=0.5,
        return_details=True,
    )
    expression_other, ds_other = abagen_ctx(
        atlas, atlas_info, microarray_dir,
        hemisphere=None, structures=None, lr_mirror=None,
        probe_selection="average", sample_norm="zscore", gene_norm="srs",
        gene_stability_threshold=0.1, stability_percentile=False,
    )

The first example retains the top half of genes by differential stability.
The second uses an **absolute DS cutoff of 0.1**. These are different filters.
``gene_stability_threshold=None`` disables gene filtering; stability is still
estimated when at least two donors are available. A single donor cannot supply
a differential-stability estimate.

Any abagen-compatible atlas may be used, including Schaefer or a custom atlas.
Normalization, probe selection, intensity filtering, interpolation, matching
tolerance and other donor-preserving abagen options are forwarded. The wrapper
requires donor-level aggregation to estimate stability; outputs from another
AHBA workflow, including sample-level aggregation, may instead be passed directly
to ``ZOOM``. ``details`` records donor matrices, counts, settings and the abagen
report. ZOOM's additional anatomical and stability filters are recorded in the
settings, not retroactively inserted into abagen's report.

Backend documentation
----------------------

* `abagen processing options <https://abagen.readthedocs.io/en/stable/generated/abagen.get_expression_data.html>`_
* `BrainSMASH generators <https://brainsmash.readthedocs.io/en/latest/source/brainsmash.mapgen.html>`_
* `BrainSpace MSR <https://brainspace.readthedocs.io/en/latest/generated/brainspace.null_models.moran.MoranRandomization.html>`_
* `Eigenstrapping <https://eigenstrapping.readthedocs.io/en/latest/generated/eigenstrapping.SurfaceEigenstrapping.html>`_
